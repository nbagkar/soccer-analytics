"""Data self-checks: each catches the defect it exists for, and clean data passes."""

from __future__ import annotations

from dataclasses import replace
from datetime import date

from typer.testing import CliRunner

from soccer.sources.football_data_co_uk import MatchResult
from soccer.storage import integrity
from soccer.storage.analytics_db import AnalyticsDB
from soccer.storage.integrity import ERROR, WARNING, run_checks
from tests.test_dashboard_data import seed_results

TODAY = date(2026, 10, 5)
TEAMS = ["Arsenal", "Chelsea", "Fulham", "Brentford"]


def _row(season: str, division: str, d: date, home: str, away: str) -> MatchResult:
    from soccer.domain.names import normalize_name

    return MatchResult(
        season=season,
        division=division,
        match_date=d,
        home=home,
        away=away,
        home_norm=normalize_name(home),
        away_norm=normalize_name(away),
        fthg=1,
        ftag=0,
        ftr="H",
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


def _checks(path):
    with AnalyticsDB(path) as adb:
        return run_checks(adb, today=TODAY)


def test_clean_data_passes(tmp_path) -> None:
    path = tmp_path / "a.duckdb"
    seed_results(path, division="E0", teams=TEAMS, season="2425")
    seed_results(path, division="E0", teams=TEAMS, season="2526")
    assert _checks(path) == []


def test_catches_the_season_ordering_bug(tmp_path, monkeypatch) -> None:
    # Replay the real defect: "2026/2027" codes all scored 0 under the old sort key.
    path = tmp_path / "a.duckdb"
    with AnalyticsDB(path) as adb:
        adb.load_results(
            [
                _row("2012/2013", "AUT", date(2013, 5, 1), "Rapid", "Austria Vienna"),
                _row("2026/2027", "AUT", date(2026, 9, 20), "Rapid", "Sturm"),
            ]
        )
    assert _checks(path) == []  # fixed key: fine
    # The old key scored every "YYYY/YYYY" season 0, so "latest" was whichever row the
    # database returned first -- arbitrary, so replaying it literally made this test flaky
    # (3 failures in 10 runs). Force a definitely-wrong order instead: oldest sorts as latest.
    monkeypatch.setattr(integrity, "season_sort_key", lambda s: -int(s.split("/")[0]))
    found = _checks(path)
    assert [(f.level, f.check) for f in found] == [(ERROR, "season order")]


def test_duplicates_future_results_and_self_matches_are_errors(tmp_path) -> None:
    path = tmp_path / "a.duckdb"
    dup = _row("2526", "E0", date(2026, 1, 3), "Arsenal", "Chelsea")
    with AnalyticsDB(path) as adb:
        adb.load_results(
            [
                dup,
                dup,
                _row("2526", "E0", date(2026, 12, 1), "Fulham", "Brentford"),
                replace(_row("2526", "E0", date(2026, 1, 4), "Fulham", "Fulham")),
            ]
        )
    checks = {f.check for f in _checks(path) if f.level == ERROR}
    assert {"duplicate", "future result", "self match"} <= checks


def test_a_split_club_name_warns(tmp_path) -> None:
    path = tmp_path / "a.duckdb"
    seed_results(path, division="E0", teams=TEAMS, season="2425")
    seed_results(path, division="E0", teams=TEAMS, season="2526")
    # The same club arriving under three new spellings -> more teams than last season.
    with AnalyticsDB(path) as adb:
        rows = [
            _row("2526", "E0", date(2026, 2, d), alias, "Chelsea")
            for d, alias in enumerate(["Arsenal FC London", "The Arsenal", "Arsenal Gunners"], 1)
        ]
        adb.load_results([*rows, *_existing(adb, "2526")])
    found = _checks(path)
    assert any(f.level == WARNING and f.check == "team count" for f in found)


def _existing(adb: AnalyticsDB, season: str) -> list[MatchResult]:
    return [
        _row(season, "E0", r.match_date, r.home, r.away) for r in adb.outcomes_for(season, "E0")
    ]


def test_check_command_exits_nonzero_on_errors(tmp_path, monkeypatch) -> None:
    import soccer.config as config
    from soccer.cli.main import app

    dup = _row("2526", "E0", date(2026, 1, 3), "Arsenal", "Chelsea")
    with AnalyticsDB(tmp_path / "analytics.duckdb") as adb:
        adb.load_results([dup, dup])
    monkeypatch.setenv("SOCCER_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(config, "_settings", None)
    result = CliRunner().invoke(app, ["check"])
    monkeypatch.setattr(config, "_settings", None)
    assert result.exit_code == 1
    assert "duplicate" in result.output


def test_a_club_renamed_mid_season_is_flagged_even_in_a_past_season(tmp_path) -> None:
    from datetime import timedelta

    teams = ["A", "B", "C", "D", "E", "F", "G", "Old Name"]
    rows, day = [], date(2023, 1, 1)
    for i, h in enumerate(teams):
        for a in teams[i + 1 :]:
            rows += [_row("2023", "NOR", day, h, a), _row("2023", "NOR", day, a, h)]
    # Spread the matches out, then rename the club for the second half of its games.
    rows = [replace(r, match_date=day + timedelta(days=3 * i)) for i, r in enumerate(rows)]
    own = [i for i, r in enumerate(rows) if "Old Name" in (r.home, r.away)]
    renamed = list(rows)
    for i in own[len(own) // 2 :]:
        r = rows[i]
        side = "home" if r.home == "Old Name" else "away"
        renamed[i] = replace(r, **{side: "New Name", f"{side}_norm": "new name"})
    later = [_row("2024", "NOR", date(2024, 1, 5), "A", "B")]

    for name, data, expected in (("clean", rows, 0), ("renamed", renamed, 1)):
        with AnalyticsDB(tmp_path / f"{name}.duckdb") as adb:
            adb.load_results(data + later)
            found = [f for f in run_checks(adb, today=TODAY) if f.check == "renamed club"]
        assert len(found) == expected, name
    assert "Old Name" in found[0].detail and "New Name" in found[0].detail
