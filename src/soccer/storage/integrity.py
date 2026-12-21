"""Data self-checks over the analytics store -- quality built in, not inspected in later.

The "2026/2027" season-ordering bug passed 595 tests because the fixtures only used one
season format; it surfaced only when someone noticed Austria's table showed 2012/13. These
checks run against the REAL loaded data (`soccer check`, `soccer doctor`, the weekly
review), so that class of defect announces itself instead of waiting to be spotted.

Errors are states that are wrong by definition. Warnings are patterns that are usually a
data problem (a club split across two spellings) but can be legitimate (play-off sides with
only a few end-of-season games) -- worth a look, not a stop.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

from soccer.sources.football_data_co_uk import division_name, season_sort_key
from soccer.storage.analytics_db import AnalyticsDB
from soccer.storage.live_db import LiveDB

ERROR = "error"
WARNING = "warning"


@dataclass(frozen=True)
class Finding:
    level: str
    check: str
    division: str
    detail: str


def run_checks(adb: AnalyticsDB, *, today: date | None = None) -> list[Finding]:
    """Every finding across all loaded divisions, errors first."""
    con = adb._con  # same storage layer; read-only queries
    today = today or date.today()
    findings: list[Finding] = []

    divisions = [r[0] for r in con.execute("SELECT DISTINCT division FROM results").fetchall()]
    for division in sorted(divisions):
        name = division_name(division)
        seasons = con.execute(
            "SELECT season, MAX(match_date), COUNT(*) FROM results WHERE division = ? "
            "GROUP BY season",
            [division],
        ).fetchall()
        ordered = sorted(seasons, key=lambda r: season_sort_key(r[0]))
        latest, latest_last_match = ordered[-1][0], ordered[-1][1]
        newest = max(seasons, key=lambda r: r[1])
        if latest_last_match < newest[1]:  # by date, so a tie isn't flagged
            findings.append(
                Finding(
                    ERROR,
                    "season order",
                    division,
                    f"{name}: latest season sorts as {latest!r}, but the newest match is in "
                    f"{newest[0]!r} -- season codes are being ordered wrongly",
                )
            )

        teams = _team_games(adb, division, latest)
        if len(ordered) > 1:
            previous = _team_games(adb, division, ordered[-2][0])
            if len(teams) > len(previous) + 2:
                findings.append(
                    Finding(
                        WARNING,
                        "team count",
                        division,
                        f"{name} {latest}: {len(teams)} teams vs {len(previous)} the season "
                        "before -- a club may be split across two spellings",
                    )
                )
        counts = sorted(teams.values())
        median = counts[len(counts) // 2] if counts else 0
        if median >= 6:  # too early in a season to judge otherwise
            thin = sorted(t for t, n in teams.items() if n < 0.5 * median)
            if thin:
                findings.append(
                    Finding(
                        WARNING,
                        "thin team",
                        division,
                        f"{name} {latest}: {', '.join(thin)} played under half the median "
                        f"({median}) -- a split name, or play-off sides",
                    )
                )

    for division, season, d, home, away, n in con.execute(
        "SELECT division, season, match_date, home, away, COUNT(*) FROM results "
        "GROUP BY division, season, match_date, home_norm, away_norm, home, away "
        "HAVING COUNT(*) > 1"
    ).fetchall():
        findings.append(
            Finding(ERROR, "duplicate", division, f"{home} v {away} on {d} ({season}) x{n}")
        )
    for division, d, home, away in con.execute(
        "SELECT division, match_date, home, away FROM results WHERE match_date > ?", [today]
    ).fetchall():
        findings.append(
            Finding(ERROR, "future result", division, f"{home} v {away} dated {d}, after today")
        )
    for division, d, home in con.execute(
        "SELECT division, match_date, home FROM results WHERE home_norm = away_norm"
    ).fetchall():
        findings.append(Finding(ERROR, "self match", division, f"{home} v {home} on {d}"))

    return sorted(findings, key=lambda f: (f.level != ERROR, f.division, f.check))


# football-data.co.uk usually publishes a round within a day or two; give it this long before
# calling a division behind.
BEHIND_GRACE = timedelta(days=3)


def behind_fixtures(
    adb: AnalyticsDB,
    live_db: LiveDB,
    competitions: Mapping[str, str],
    *,
    now: datetime | None = None,
) -> list[Finding]:
    """Divisions whose results are missing matches the fixture list says were played.

    `competitions` maps a live-store competition name to its results division. A division
    is behind when fixtures of its competition kicked off after its newest stored result and
    more than BEHIND_GRACE ago -- the fixture list, not a day count, so an international
    break is not a false alarm. Caught the Champions League frozen at 10 Sep for five weeks
    while every other check passed.
    """
    from soccer.domain.freshness import played_since
    from soccer.domain.names import normalize_name

    now = now or datetime.now(UTC)
    findings: list[Finding] = []
    seen: set[tuple[str, str]] = set()
    for competition, division in sorted(competitions.items(), key=lambda kv: kv[1]):
        # Spelling variants of one competition ("Série A" / "Serie A") normalize to the same
        # name and count the same fixtures: report them once, not once per spelling.
        key = (division, normalize_name(competition))
        if key in seen:
            continue
        seen.add(key)
        latest = adb.latest_result_date(division)
        if latest is None:
            continue  # not loaded: nothing to be behind
        missing = played_since(live_db, competition, latest, now - BEHIND_GRACE)
        if missing:
            findings.append(
                Finding(
                    WARNING,
                    "behind",
                    division,
                    f"{division_name(division)}: {missing} {competition} match(es) played since "
                    f"its newest stored result ({latest}) are not in the results",
                )
            )
    return findings


# Twice-daily scheduled refreshes (scripts/launchd_serve.sh) leave at most ~12 h between
# successful runs; 36 h tolerates a missed slot or two (Mac asleep, offline) but not a dead job.
REFRESH_OVERDUE_AFTER = timedelta(hours=36)


def stale_refresh(live_db: LiveDB, *, now: datetime | None = None) -> list[Finding]:
    """A results refresh that has stopped succeeding.

    A crash before the job starts (on 2026-12-21 the venv's x86_64 wheels stopped loading on
    an arm64 Mac) writes nothing to refresh_log, so the last row still says ok=1 and every
    data check passes. The age of that last success is the only trace such a crash leaves.
    """
    from soccer.domain.freshness import RESULTS, RefreshLog

    now = now or datetime.now(UTC)
    run = RefreshLog(live_db).last(RESULTS)
    if run is None:
        return []  # never refreshed through the log (a fresh install): nothing to compare
    if not run.ok:
        return [
            Finding(
                WARNING,
                "refresh failed",
                "",
                f"The latest results refresh ({run.ran_at:%Y-%m-%d %H:%M} UTC) failed: "
                f"{run.message or 'no message'}",
            )
        ]
    age = now - run.ran_at
    if age > REFRESH_OVERDUE_AFTER:
        return [
            Finding(
                WARNING,
                "refresh overdue",
                "",
                f"No results refresh has succeeded for {age.total_seconds() / 3600:.0f} h "
                f"(last {run.ran_at:%Y-%m-%d %H:%M} UTC) -- is the scheduled job running? "
                "See data/logs/serve.log",
            )
        ]
    return []


def _team_games(adb: AnalyticsDB, division: str, season: str) -> dict[str, int]:
    rows = adb._con.execute(
        "SELECT team, COUNT(*) FROM ("
        "  SELECT home_norm AS team FROM results WHERE division = ? AND season = ?"
        "  UNION ALL"
        "  SELECT away_norm FROM results WHERE division = ? AND season = ?"
        ") GROUP BY team",
        [division, season, division, season],
    ).fetchall()
    return {team: n for team, n in rows}
