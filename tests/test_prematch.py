"""The bookmakers' pre-match line as the Upcoming headline, and in the forecast ledger.

Main's odds pipeline (fixtures.csv -> analytics store -> `FixtureForecast.market`) is tested
in test_market.py and test_dashboard_data.py. This covers what is layered on top: the line
leads the Upcoming list with the model kept beside it, every market it implies stays
consistent with its prices, the ledger records and grades it, and the assistant says so.
"""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime, timedelta

import pytest

from soccer.domain.ledger import ForecastLedger, LedgerDB, grade, verdict
from soccer.domain.match_state import MatchStatus
from soccer.market.implied import implied_probabilities
from soccer.sources.football_data_co_uk import UpcomingOdds
from soccer.storage.analytics_db import AnalyticsDB
from soccer.storage.live_db import LiveDB
from tests.test_dashboard_data import add_match, seed_results
from tests.test_ledger import KICKOFF as LEDGER_KICKOFF
from tests.test_ledger import _fc, _result

PRICES = (1.83, 3.75, 4.40)
OVER_UNDER = (1.72, 2.12)


def _line(
    day: date,
    home: str = "Arsenal",
    away: str = "Chelsea",
    *,
    prices: tuple[float, float, float] = PRICES,
    over_under: tuple[float, float] | None = OVER_UNDER,
) -> UpcomingOdds:
    from soccer.domain.names import normalize_name

    return UpcomingOdds(
        division="E0",
        match_date=day,
        kickoff="15:00",
        home=home,
        away=away,
        home_norm=normalize_name(home),
        away_norm=normalize_name(away),
        book="Avg",
        home_odds=prices[0],
        draw_odds=prices[1],
        away_odds=prices[2],
        over25_odds=over_under[0] if over_under else None,
        under25_odds=over_under[1] if over_under else None,
    )


def _seed(tmp_path, *, away: str = "Chelsea FC"):
    """E0 history and one upcoming Arsenal fixture tomorrow."""
    analytics, live = tmp_path / "analytics.duckdb", tmp_path / "live.sqlite"
    teams = ["Arsenal", "Chelsea", "Fulham", "Brentford", "Everton", "Wolves", "Burnley", "Leeds"]
    seed_results(analytics, division="E0", teams=teams)
    kickoff = datetime.now(UTC) + timedelta(days=1)
    with LiveDB(live) as db:
        add_match(
            db,
            match_id="fx1",
            home="Arsenal FC",
            away=away,
            competition="Premier League",
            status=MatchStatus.NOT_STARTED,
            observed_at=kickoff,
        )
    return analytics, live, kickoff


def _price(analytics, *lines: UpcomingOdds) -> None:
    with AnalyticsDB(analytics) as adb:
        adb.load_upcoming_odds(list(lines), datetime.now(UTC).replace(tzinfo=None))


class TestHeadline:
    def test_without_a_line_the_model_leads(self, tmp_path) -> None:
        from soccer.dashboard.data import fixture_forecasts

        analytics, live, _ = _seed(tmp_path)
        (f,) = fixture_forecasts(live, analytics)
        assert f.market is None and f.market_slate is None
        assert not f.from_odds
        assert f.headline is f.slate is not None

    def test_with_a_line_it_leads_and_the_model_is_kept(self, tmp_path) -> None:
        from soccer.dashboard.data import fixture_forecasts

        analytics, live, kickoff = _seed(tmp_path)
        (before,) = fixture_forecasts(live, analytics)
        _price(analytics, _line(kickoff.date()))
        (f,) = fixture_forecasts(live, analytics)
        assert f.from_odds and f.headline is f.market_slate
        assert f.market_slate is not None and f.slate is not None and before.slate is not None
        # 1X2 is the vig-free price exactly, not a fit to it
        assert [m.probability for m in f.market_slate.result] == pytest.approx(
            implied_probabilities(*PRICES)
        )
        assert [m.name for m in f.market_slate.result] == [f.home, "Draw", f.away]
        # the model's own forecast is untouched by the line
        assert [m.probability for m in f.slate.result] == pytest.approx(
            [m.probability for m in before.slate.result]
        )

    def test_the_implied_markets_agree_with_the_prices(self, tmp_path) -> None:
        from soccer.dashboard.data import fixture_forecasts

        analytics, live, kickoff = _seed(tmp_path)
        _price(analytics, _line(kickoff.date()))
        (f,) = fixture_forecasts(live, analytics)
        assert f.market is not None and f.market.over25 is not None
        s = f.market_slate
        assert s is not None
        over = next(o for o in s.over_under if o.line == 2.5).over
        assert over == pytest.approx(f.market.over25, abs=0.02)
        assert s.home_expected > s.away_expected  # the favourite scores more
        assert sum(m.probability for m in s.double_chance) == pytest.approx(2.0)

    def test_a_line_without_a_total_still_implies_a_slate(self, tmp_path) -> None:
        from soccer.dashboard.data import fixture_forecasts

        analytics, live, kickoff = _seed(tmp_path)
        _price(analytics, _line(kickoff.date(), over_under=None))
        (f,) = fixture_forecasts(live, analytics)
        assert f.market_slate is not None
        assert [m.probability for m in f.market_slate.result] == pytest.approx(
            implied_probabilities(*PRICES)
        )

    def test_the_reversed_fixtures_line_does_not_attach(self, tmp_path) -> None:
        from soccer.dashboard.data import fixture_forecasts

        analytics, live, kickoff = _seed(tmp_path)
        _price(analytics, _line(kickoff.date(), "Chelsea", "Arsenal"))
        (f,) = fixture_forecasts(live, analytics)
        assert f.market is None and f.headline is f.slate

    def test_the_switch_puts_the_model_back_in_the_lead(self, tmp_path, monkeypatch) -> None:
        from soccer.dashboard import data

        analytics, live, kickoff = _seed(tmp_path)
        _price(analytics, _line(kickoff.date()))
        (f,) = data.fixture_forecasts(live, analytics)
        monkeypatch.setattr(data, "PREMATCH_ODDS_HEADLINE", False)
        assert not f.from_odds and f.headline is f.slate

    def test_the_switch_is_not_part_of_the_model_version(self, monkeypatch) -> None:
        from soccer.dashboard import data

        version = data.forecast_model_version()
        monkeypatch.setattr(data, "PREMATCH_ODDS_HEADLINE", False)
        assert data.forecast_model_version() == version


class TestLedger:
    def _record(self, path, forecast, *, hours_before: float = 48):
        with LedgerDB(path) as db:
            ledger = ForecastLedger(db)
            outcome = ledger.record([forecast], now=LEDGER_KICKOFF - timedelta(hours=hours_before))
            return outcome, ledger.entries()

    def test_records_the_line_beside_the_model(self, tmp_path) -> None:
        f = replace(_fc(), prematch=(0.52, 0.26, 0.22), prematch_book="market average")
        _, (entry,) = self._record(tmp_path / "ledger.sqlite", f)
        assert entry.prematch == pytest.approx((0.52, 0.26, 0.22))
        assert entry.prematch_book == "market average"
        assert entry.last.probs == pytest.approx((0.5, 0.3, 0.2))  # the model's, unchanged

    def test_a_moving_line_updates_but_is_not_a_model_revision(self, tmp_path) -> None:
        path = tmp_path / "ledger.sqlite"
        self._record(path, replace(_fc(), prematch=(0.52, 0.26, 0.22)))
        outcome, (entry,) = self._record(
            path, replace(_fc(), prematch=(0.55, 0.25, 0.20)), hours_before=24
        )
        assert outcome.updated == 1
        assert entry.prematch == pytest.approx((0.55, 0.25, 0.20))
        assert entry.revisions == 1

    def test_a_recomputation_without_a_line_keeps_it(self, tmp_path) -> None:
        path = tmp_path / "ledger.sqlite"
        self._record(path, replace(_fc(), prematch=(0.52, 0.26, 0.22)))
        outcome, (entry,) = self._record(path, _fc(), hours_before=24)
        assert outcome.unchanged == 1
        assert entry.prematch == pytest.approx((0.52, 0.26, 0.22))

    def test_nothing_is_written_after_kickoff(self, tmp_path) -> None:
        path = tmp_path / "ledger.sqlite"
        self._record(path, replace(_fc(), prematch=(0.52, 0.26, 0.22)))
        _, (entry,) = self._record(
            path, replace(_fc(), prematch=(0.9, 0.05, 0.05)), hours_before=-1
        )
        assert entry.prematch == pytest.approx((0.52, 0.26, 0.22))

    def test_a_ledger_from_before_the_columns_upgrades_in_place(self, tmp_path) -> None:
        import sqlite3

        from soccer.domain.ledger import _ADDED_COLUMNS

        path = tmp_path / "ledger.sqlite"
        self._record(path, _fc())
        con = sqlite3.connect(path)
        for column, _ddl in _ADDED_COLUMNS:
            con.execute(f"ALTER TABLE forecast DROP COLUMN {column}")
        con.commit()
        con.close()
        with LedgerDB(path) as db:
            (entry,) = ForecastLedger(db).entries()
        assert entry.prematch is None and entry.last.probs == pytest.approx((0.5, 0.3, 0.2))

    def test_grading_scores_the_line_on_the_matches_that_had_one(self, tmp_path) -> None:
        with LedgerDB(tmp_path / "ledger.sqlite") as db:
            ledger = ForecastLedger(db)
            ledger.record(
                [
                    replace(_fc(), prematch=(0.6, 0.25, 0.15), prematch_book="market average"),
                    _fc(match_id="m2", home="Fulham", away="Brentford"),
                ],
                now=LEDGER_KICKOFF - timedelta(days=1),
            )
            entries = ledger.entries()
        record = grade(
            entries,
            {"E0": [_result(), _result("Fulham", "Brentford")]},
            now=LEDGER_KICKOFF + timedelta(days=3),
        )
        s = record.summary
        assert s is not None and s.n == 2 and s.n_with_prematch == 1
        assert s.prematch is not None and s.model_on_prematch is not None
        # the home side won: the line (60%) beat the model (50%) on that one match
        assert s.prematch.log_loss < s.model_on_prematch.log_loss
        assert "pre-match odds" in verdict(record)

    def test_fixture_forecasts_reach_the_ledger_with_their_line(self, tmp_path) -> None:
        from soccer.dashboard.data import fixture_forecasts, record_fixture_forecasts

        analytics, live, kickoff = _seed(tmp_path)
        _price(analytics, _line(kickoff.date()))
        ledger_db = tmp_path / "ledger.sqlite"
        record_fixture_forecasts(ledger_db, fixture_forecasts(live, analytics))
        with LedgerDB(ledger_db) as db:
            (entry,) = ForecastLedger(db).entries()
        assert entry.prematch == pytest.approx(implied_probabilities(*PRICES), abs=1e-6)
        assert entry.prematch_book == "market average"
        assert entry.last.probs != pytest.approx(entry.prematch)  # the model's own forecast


class TestAssistantNote:
    def test_says_when_the_numbers_are_the_line(self, tmp_path) -> None:
        from soccer.dashboard.assistant import answer

        analytics, live, kickoff = _seed(tmp_path)
        plain = answer("upcoming fixtures", analytics, live_db=live).text
        assert "pre-match line" not in plain
        _price(analytics, _line(kickoff.date()))
        priced = answer("upcoming fixtures", analytics, live_db=live).text
        assert "pre-match line" in priced
