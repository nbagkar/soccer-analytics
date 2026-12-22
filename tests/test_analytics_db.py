"""DuckDB analytics store tests -- load idempotence and the computed league table."""

from __future__ import annotations

from datetime import date

import pytest

from soccer.sources.football_data_co_uk import MatchResult
from soccer.storage.analytics_db import AnalyticsDB


def result(
    home: str, away: str, hg: int, ag: int, *, season="2526", division="E0", day=1
) -> MatchResult:
    from soccer.domain.names import normalize_name

    return MatchResult(
        season=season,
        division=division,
        match_date=date(2026, 1, day),
        home=home,
        away=away,
        home_norm=normalize_name(home),
        away_norm=normalize_name(away),
        fthg=hg,
        ftag=ag,
        ftr="H" if hg > ag else "A" if ag > hg else "D",
        hthg=None,
        htag=None,
        home_shots=None,
        away_shots=None,
        home_shots_target=None,
        away_shots_target=None,
        home_corners=None,
        away_corners=None,
        home_yellows=None,
        away_yellows=None,
        home_reds=None,
        away_reds=None,
        referee=None,
    )


@pytest.fixture
def adb(tmp_path) -> AnalyticsDB:
    return AnalyticsDB(tmp_path / "analytics.duckdb")


class TestLoad:
    def test_load_counts(self, adb: AnalyticsDB) -> None:
        assert adb.load_results([result("A", "B", 1, 0), result("C", "D", 2, 2)]) == 2
        assert adb.result_count() == 2

    def test_reload_replaces_unit_not_duplicates(self, adb: AnalyticsDB) -> None:
        adb.load_results([result("A", "B", 1, 0)])
        adb.load_results([result("A", "B", 1, 0), result("C", "D", 0, 1)])
        # Same (season, division) unit replaced, not appended.
        assert adb.result_count("2526", "E0") == 2

    def test_different_units_coexist(self, adb: AnalyticsDB) -> None:
        adb.load_results([result("A", "B", 1, 0, division="E0")])
        adb.load_results([result("X", "Y", 1, 0, division="E1")])
        assert adb.result_count() == 2
        assert adb.result_count(division="E0") == 1

    def test_empty_load_is_noop(self, adb: AnalyticsDB) -> None:
        assert adb.load_results([]) == 0


class TestSeasonOrdering:
    """Season codes must order chronologically, not lexically ("9900" is 1999/2000).

    Regression for the bug the deep-history backfill exposed: once pre-2000 seasons are
    present, lexical MAX(season) picks "9900" as "latest", so the live forecast silently
    trained on 1990s matches.
    """

    def test_latest_season_is_chronological(self, adb: AnalyticsDB) -> None:
        adb.load_results([result("A", "B", 1, 0, season=s) for s in ("9900", "0001", "2526")])
        assert adb.latest_season("E0") == "2526"  # lexical MAX would wrongly be "9900"

    def test_recent_window_takes_newest_seasons_not_lexical(self, adb: AnalyticsDB) -> None:
        for s in ("9900", "0001", "2526"):
            adb.load_results([result("A", "B", 1, 0, season=s), result("C", "D", 2, 1, season=s)])
        outs = adb.recent_outcomes_through("E0", "2526", n_seasons=2)
        # Two most-recent seasons are 2025/26 and 2000/01 (4 matches); 1999/2000 excluded.
        assert len(outs) == 4

    def test_seasons_loaded_newest_first(self, adb: AnalyticsDB) -> None:
        adb.load_results([result("A", "B", 1, 0, season=s) for s in ("9900", "2526", "0001")])
        assert [s for s, _d, _n in adb.seasons_loaded()] == ["2526", "0001", "9900"]


class TestLeagueTable:
    def test_table_computation(self, adb: AnalyticsDB) -> None:
        # A 3-team round: A beats B, A beats C, B draws C.
        adb.load_results(
            [
                result("A", "B", 2, 0, day=1),
                result("A", "C", 1, 0, day=2),
                result("B", "C", 1, 1, day=3),
            ]
        )
        table = adb.league_table("2526", "E0")
        top = table[0]
        assert top.team == "A"
        assert (top.played, top.won, top.drawn, top.lost) == (2, 2, 0, 0)
        assert top.points == 6
        assert top.goals_for == 3 and top.goals_against == 0

    def test_table_ordering_by_points_then_gd(self, adb: AnalyticsDB) -> None:
        adb.load_results(
            [
                result("A", "B", 5, 0, day=1),  # A: +5, 3pts
                result("C", "D", 1, 0, day=2),  # C: +1, 3pts
            ]
        )
        table = adb.league_table("2526", "E0")
        # A and C both on 3 points; A ahead on goal difference.
        assert table[0].team == "A"
        assert table[1].team == "C"

    def test_points_are_internally_consistent(self, adb: AnalyticsDB) -> None:
        adb.load_results(
            [
                result("A", "B", 2, 0),
                result("B", "C", 1, 1),
                result("C", "A", 0, 3),
            ]
        )
        for row in adb.league_table("2526", "E0"):
            assert row.won * 3 + row.drawn == row.points

    def test_missing_season_returns_empty(self, adb: AnalyticsDB) -> None:
        assert adb.league_table("9999", "ZZ") == []


def _double_round_robin(teams: list[str]) -> list[MatchResult]:
    rows, day = [], 1
    for i, h in enumerate(teams):
        for a in teams[i + 1 :]:
            rows += [result(h, a, 1, 0, day=day), result(a, h, 0, 0, day=day + 1)]
            day += 2
    return rows


class TestPlayoffSides:
    """A promotion/relegation play-off against a lower-division side is a real result but
    not a league game (FIN 2026: PK-35 v Jaro; 67 such seasons across 11 leagues)."""

    def test_a_late_two_game_side_is_left_out_of_the_table(self, adb: AnalyticsDB) -> None:
        league = _double_round_robin(["A", "B", "C", "D"])  # 6 games each, days 1-24
        playoff = [result("Lower", "D", 2, 0, day=28), result("D", "Lower", 0, 1, day=30)]
        adb.load_results(league + playoff)
        assert adb.playoff_sides("2526", "E0") == {"lower"}
        table = adb.league_table("2526", "E0")
        assert [r.team for r in table if r.team == "Lower"] == []
        assert {r.team: r.played for r in table}["D"] == 6  # the play-off legs don't count

    def test_a_split_spelling_playing_all_season_stays_visible(self, adb: AnalyticsDB) -> None:
        league = _double_round_robin(["A", "B", "C", "D"])
        league[0] = result("Ay", "B", 1, 0, day=1)  # two early games under another spelling
        league[2] = result("Ay", "C", 1, 0, day=3)
        adb.load_results(league)
        assert adb.thin_teams("2526", "E0") == {"ay"}
        assert adb.playoff_sides("2526", "E0") == set()
        assert "Ay" in [r.team for r in adb.league_table("2526", "E0")]

    def test_form_streaks_and_league_rows_agree_with_the_table(self, adb: AnalyticsDB) -> None:
        league = _double_round_robin(["A", "B", "C", "D"])
        playoff = [result("Lower", "D", 2, 0, day=28), result("D", "Lower", 0, 1, day=30)]
        adb.load_results(league + playoff)
        played = {r.team: r.played for r in adb.league_table("2526", "E0")}
        assert {f.team: f.played for f in adb.team_form("2526", "E0")} == played
        assert {s.team for s in adb.team_streaks("2526", "E0")} == set(played)
        assert len(adb.outcomes_for("2526", "E0", league_only=True)) == 12
        assert len(adb.outcomes_for("2526", "E0")) == 14  # the ratings still see every match

    def test_a_finished_season_projects_its_actual_champion(self, tmp_path) -> None:
        # FIN 2026: PK-35 counted as a 13th club left 22 imaginary fixtures, so the club that
        # had already won the title showed 68%, and PK-35 "88% relegated".
        from soccer.dashboard.data import analytics_snapshot

        path = tmp_path / "analytics.duckdb"
        playoff = [result("Lower", "D", 2, 0, day=28), result("D", "Lower", 0, 1, day=30)]
        with AnalyticsDB(path) as adb:
            adb.load_results(_double_round_robin(["A", "B", "C", "D"]) + playoff)
            champion = adb.league_table("2526", "E0")[0].team
        snap = analytics_snapshot(path, "2526", "E0", sims=200)
        assert snap is not None
        assert (snap.played, snap.total) == (12, 12)
        assert snap.names[snap.title_odds[0].team] == champion
        assert snap.title_odds[0].title_pct == 1.0
        assert {p.team for p in snap.title_odds} == {"a", "b", "c", "d"}
        assert {p.team for p in snap.power} == {"a", "b", "c", "d"}

    def test_nothing_is_thin_early_in_a_season(self, adb: AnalyticsDB) -> None:
        adb.load_results([result("A", "B", 1, 0, day=1), result("C", "D", 1, 0, day=2)])
        assert adb.thin_teams("2526", "E0") == set()


class TestInventory:
    def test_seasons_loaded(self, adb: AnalyticsDB) -> None:
        adb.load_results([result("A", "B", 1, 0, season="2526", division="E0")])
        adb.load_results([result("X", "Y", 1, 0, season="2425", division="E0")])
        loaded = adb.seasons_loaded()
        assert ("2526", "E0", 1) in loaded
        assert loaded[0][0] == "2526"  # newest season first


def _member(team: str, player: str, position: str | None, *, competition="PL", dob=None):
    from soccer.domain.names import normalize_name
    from soccer.storage.analytics_db import SquadMember

    return SquadMember(
        competition=competition,
        team=team,
        team_norm=normalize_name(team),
        team_id=1,
        player=player,
        player_norm=normalize_name(player),
        position=position,
        nationality=None,
        date_of_birth=dob,
        fetched_at="2026-08-01",
    )


class TestSquads:
    def test_squad_for_orders_keepers_then_out_by_line(self, adb: AnalyticsDB) -> None:
        adb.load_squads(
            [
                _member("Arsenal", "Saka", "Right Winger"),
                _member("Arsenal", "Raya", "Goalkeeper"),
                _member("Arsenal", "Saliba", "Centre-Back"),
                _member("Arsenal", "Rice", "Defensive Midfield"),
            ]
        )
        squad = adb.squad_for("arsenal")
        assert [m.player for m in squad] == ["Raya", "Saliba", "Rice", "Saka"]

    def test_reload_replaces_competition_wholesale(self, adb: AnalyticsDB) -> None:
        adb.load_squads([_member("Arsenal", "Old Player", "Goalkeeper")])
        adb.load_squads([_member("Arsenal", "New Player", "Goalkeeper")])
        # The competition is the reload unit, so the stale roster is gone, not appended.
        assert [m.player for m in adb.squad_for("arsenal")] == ["New Player"]

    def test_squad_deduplicates_across_competitions(self, adb: AnalyticsDB) -> None:
        # A club in both its league and a cup keeps a row per competition, but reads back once.
        adb.load_squads([_member("Arsenal", "Saka", "Right Winger", competition="PL")])
        adb.load_squads([_member("Arsenal", "Saka", "Right Winger", competition="CL")])
        assert len(adb.squad_for("arsenal")) == 1

    def test_age_from_date_of_birth(self, adb: AnalyticsDB) -> None:
        adb.load_squads([_member("Arsenal", "Saka", "Right Winger", dob="2001-09-05")])
        (row,) = adb.squad_for("arsenal")
        assert row.age is not None and row.age >= 23  # born 2001, well into their twenties

    def test_counts(self, adb: AnalyticsDB) -> None:
        adb.load_squads(
            [_member("Arsenal", "Raya", "Goalkeeper"), _member("Chelsea", "Sánchez", "Goalkeeper")]
        )
        assert adb.squad_count() == 2
        assert adb.teams_with_squads() == 2


def test_check_warns_on_a_split_spelling_but_not_on_a_playoff_side(adb: AnalyticsDB) -> None:
    from soccer.storage.integrity import run_checks

    league = _double_round_robin(["A", "B", "C", "D"])
    playoff = [result("Lower", "D", 2, 0, day=28), result("D", "Lower", 0, 1, day=30)]
    adb.load_results(league + playoff)
    today = date(2026, 2, 1)
    assert [f.check for f in run_checks(adb, today=today)] == []

    league[0] = result("Ay", "B", 1, 0, day=1)
    league[2] = result("Ay", "C", 1, 0, day=3)
    adb.load_results(league + playoff)
    thin = [f for f in run_checks(adb, today=today) if f.check == "thin team"]
    assert len(thin) == 1 and "ay" in thin[0].detail and "lower" not in thin[0].detail
