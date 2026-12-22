"""DuckDB analytics store -- historical results and the queries over them.

Separate engine from the live SQLite by design (the plan's split): SQLite holds small,
mutable current state; DuckDB holds the large, append-mostly history that analytics and
forecasting read. Columnar and bulk-loaded, so a full results archive (tens of seasons,
~250k matches) queries fast.

Results are keyed by normalized team name, produced by the same `normalize_name` the
live crosswalk uses -- so a later join to canonical live entities is a plain
normalized-name join, not a second identity system.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any

import duckdb
import polars as pl

from soccer.sources.football_data_co_uk import (
    CLUB_RENAMES,
    MatchResult,
    UpcomingOdds,
    season_sort_key,
)
from soccer.sources.statsbomb import Action, PlayerMatchStats, Shot

_SCHEMA = """
CREATE TABLE IF NOT EXISTS results (
    season             VARCHAR NOT NULL,
    division           VARCHAR NOT NULL,
    match_date         DATE    NOT NULL,
    home               VARCHAR NOT NULL,
    away               VARCHAR NOT NULL,
    home_norm          VARCHAR NOT NULL,
    away_norm          VARCHAR NOT NULL,
    fthg               INTEGER NOT NULL,
    ftag               INTEGER NOT NULL,
    ftr                VARCHAR NOT NULL,
    hthg               INTEGER,
    htag               INTEGER,
    home_shots         INTEGER,
    away_shots         INTEGER,
    home_shots_target  INTEGER,
    away_shots_target  INTEGER,
    home_corners       INTEGER,
    away_corners       INTEGER,
    home_yellows       INTEGER,
    away_yellows       INTEGER,
    home_reds          INTEGER,
    away_reds          INTEGER,
    referee            VARCHAR,
    close_home_odds    DOUBLE,
    close_draw_odds    DOUBLE,
    close_away_odds    DOUBLE,
    close_over25_odds  DOUBLE,
    close_under25_odds DOUBLE,
    close_odds_book    VARCHAR,
    early_home_odds    DOUBLE,
    early_draw_odds    DOUBLE,
    early_away_odds    DOUBLE
);

-- Team expected goals per match from API-Football's fixture statistics (`expected_goals`).
-- Keyed on the provider's fixture id; home_norm/away_norm are the results-table names the
-- provider's club names were bridged to (NULL when the bridge failed), for joining by
-- (division, date, home_norm, away_norm). xG may be NULL when the provider had none.
CREATE TABLE IF NOT EXISTS team_match_xg (
    provider      VARCHAR   NOT NULL,
    fixture_id    BIGINT    NOT NULL,
    league_id     INTEGER   NOT NULL,
    season        VARCHAR   NOT NULL,
    division      VARCHAR   NOT NULL,
    match_date    DATE      NOT NULL,
    home          VARCHAR   NOT NULL,
    away          VARCHAR   NOT NULL,
    home_norm     VARCHAR,
    away_norm     VARCHAR,
    home_xg       DOUBLE,
    away_xg       DOUBLE,
    fetched_at    TIMESTAMP NOT NULL,
    PRIMARY KEY (provider, fixture_id)
);

-- Pre-match lines for matches not yet played (football-data.co.uk fixtures files). One row
-- per observed line: a re-fetch only adds a row when the price changed, so the table is the
-- line's history. Keyed on normalized names like `results`, joined to fixtures by them.
CREATE TABLE IF NOT EXISTS odds_observation (
    division      VARCHAR   NOT NULL,
    match_date    DATE      NOT NULL,
    kickoff       VARCHAR,
    home          VARCHAR   NOT NULL,
    away          VARCHAR   NOT NULL,
    home_norm     VARCHAR   NOT NULL,
    away_norm     VARCHAR   NOT NULL,
    book          VARCHAR   NOT NULL,
    home_odds     DOUBLE    NOT NULL,
    draw_odds     DOUBLE    NOT NULL,
    away_odds     DOUBLE    NOT NULL,
    over25_odds   DOUBLE,
    under25_odds  DOUBLE,
    observed_at   TIMESTAMP NOT NULL
);

CREATE TABLE IF NOT EXISTS shots (
    match_id    INTEGER NOT NULL,
    team        VARCHAR NOT NULL,
    player      VARCHAR NOT NULL,
    minute      INTEGER NOT NULL,
    period      INTEGER NOT NULL,
    x           DOUBLE,
    y           DOUBLE,
    xg          DOUBLE NOT NULL,
    outcome     VARCHAR NOT NULL,
    is_goal     BOOLEAN NOT NULL,
    is_penalty  BOOLEAN NOT NULL,
    body_part   VARCHAR
);

CREATE TABLE IF NOT EXISTS player_match_stats (
    match_id            INTEGER NOT NULL,
    player              VARCHAR NOT NULL,
    team                VARCHAR NOT NULL,
    position            VARCHAR,
    minutes             INTEGER NOT NULL,
    passes              INTEGER NOT NULL,
    passes_completed    INTEGER NOT NULL,
    key_passes          INTEGER NOT NULL,
    assists             INTEGER NOT NULL,
    xa                  DOUBLE  NOT NULL,
    progressive_passes  INTEGER NOT NULL,
    carries             INTEGER NOT NULL,
    progressive_carries INTEGER NOT NULL,
    dribbles            INTEGER NOT NULL,
    dribbles_completed  INTEGER NOT NULL,
    tackles             INTEGER NOT NULL,
    tackles_won         INTEGER NOT NULL,
    interceptions       INTEGER NOT NULL,
    blocks              INTEGER NOT NULL,
    clearances          INTEGER NOT NULL,
    ball_recoveries     INTEGER NOT NULL,
    pressures           INTEGER NOT NULL,
    fouls               INTEGER NOT NULL,
    fouled              INTEGER NOT NULL,
    yellow_cards        INTEGER NOT NULL,
    red_cards           INTEGER NOT NULL,
    touches             INTEGER NOT NULL
);

-- Ball-moving actions (passes, carries, shots) for expected threat; see models/xthreat.py.
CREATE TABLE IF NOT EXISTS actions (
    match_id   INTEGER NOT NULL,
    team       VARCHAR NOT NULL,
    player     VARCHAR NOT NULL,
    kind       VARCHAR NOT NULL,
    x0         DOUBLE  NOT NULL,
    y0         DOUBLE  NOT NULL,
    x1         DOUBLE  NOT NULL,
    y1         DOUBLE  NOT NULL,
    ok         BOOLEAN NOT NULL,
    set_piece  BOOLEAN NOT NULL
);

-- The fitted xT grid and each player's open-play xT per match, rebuilt by refresh_xt().
CREATE TABLE IF NOT EXISTS xt_grid (cell INTEGER PRIMARY KEY, xt DOUBLE NOT NULL);
CREATE TABLE IF NOT EXISTS player_match_xt (
    match_id INTEGER NOT NULL,
    player   VARCHAR NOT NULL,
    xt       DOUBLE  NOT NULL
);

CREATE TABLE IF NOT EXISTS match_meta (
    match_id       INTEGER PRIMARY KEY,
    competition    VARCHAR,
    season         VARCHAR,
    competition_id INTEGER,
    season_id      INTEGER,
    match_date     VARCHAR,
    home_team      VARCHAR,
    away_team      VARCHAR
);

CREATE TABLE IF NOT EXISTS squads (
    competition   VARCHAR NOT NULL,
    team          VARCHAR NOT NULL,
    team_norm     VARCHAR NOT NULL,
    team_id       INTEGER,
    player        VARCHAR NOT NULL,
    player_norm   VARCHAR NOT NULL,
    position      VARCHAR,
    nationality   VARCHAR,
    date_of_birth VARCHAR,
    fetched_at    VARCHAR NOT NULL
);
"""

# Sortable expressions for the player-profile leaderboard, allowlisted so `order` can
# never reach the SQL string directly. Keys are what the CLI/dashboard pass.
_PROFILE_ORDER = {
    "goals": "COALESCE(sh.goals,0)",
    "xg": "COALESCE(sh.xg,0)",
    "npxg": "COALESCE(sh.npxg,0)",
    "assists": "p.assists",
    "xa": "p.xa",
    "contributions": "COALESCE(sh.goals,0)+p.assists",
    "xgxa": "COALESCE(sh.xg,0)+p.xa",
    "key_passes": "p.key_passes",
    "passes": "p.passes",
    "progressive": "p.progressive_passes+p.progressive_carries",
    "tackles": "p.tackles",
    "interceptions": "p.interceptions",
    "pressures": "p.pressures",
    "defensive": "p.tackles+p.interceptions+p.blocks+p.clearances+p.ball_recoveries",
    "minutes": "p.minutes",
    "touches": "p.touches",
    "xt": "COALESCE(x.xt,0)",
}


# Full profile per player: event stats (pstat) LEFT JOINed onto shot aggregates (sh), so
# a non-shooting defender still gets a row. Column order matches PlayerProfile's fields.
# Optional competition/season filters restrict BOTH sides to matching matches, so
# percentiles compare like with like (one league season, not a mix of eras).
def _profile_select(competition: str | None, season: str | None = None) -> tuple[str, list[str]]:
    conditions: list[str] = []
    meta_params: list[str] = []
    if competition:
        conditions.append("competition = ?")
        meta_params.append(competition)
    if season:
        conditions.append("season = ?")
        meta_params.append(season)
    if conditions:
        filt = (
            f"WHERE match_id IN (SELECT match_id FROM match_meta WHERE {' AND '.join(conditions)})"
        )
        params = meta_params * 3  # the filter appears in all three CTEs below
    else:
        filt, params = "", []
    sql = f"""
        WITH pstat AS (
            SELECT player, mode(team) AS team, mode(position) AS position,
                   COUNT(DISTINCT match_id) AS matches, SUM(minutes) AS minutes,
                   SUM(assists) AS assists, SUM(xa) AS xa, SUM(key_passes) AS key_passes,
                   SUM(passes) AS passes, SUM(passes_completed) AS passes_completed,
                   SUM(progressive_passes) AS progressive_passes, SUM(carries) AS carries,
                   SUM(progressive_carries) AS progressive_carries, SUM(dribbles) AS dribbles,
                   SUM(dribbles_completed) AS dribbles_completed, SUM(tackles) AS tackles,
                   SUM(tackles_won) AS tackles_won, SUM(interceptions) AS interceptions,
                   SUM(blocks) AS blocks, SUM(clearances) AS clearances,
                   SUM(ball_recoveries) AS ball_recoveries, SUM(pressures) AS pressures,
                   SUM(fouls) AS fouls, SUM(fouled) AS fouled, SUM(yellow_cards) AS yellow_cards,
                   SUM(red_cards) AS red_cards, SUM(touches) AS touches
            FROM player_match_stats {filt} GROUP BY player
        ),
        sh AS (
            SELECT player, SUM(xg) AS xg,
                   COALESCE(SUM(xg) FILTER (WHERE NOT is_penalty), 0) AS npxg,
                   SUM(is_goal::INT) AS goals, COUNT(*) AS shots
            FROM shots {filt} GROUP BY player
        ),
        x AS (
            SELECT player, SUM(xt) AS xt FROM player_match_xt {filt} GROUP BY player
        )
        SELECT p.player, p.team, p.position, p.matches, p.minutes,
               COALESCE(sh.goals, 0), COALESCE(sh.xg, 0.0), COALESCE(sh.npxg, 0.0),
               COALESCE(sh.shots, 0), p.assists, p.xa, p.key_passes, p.passes,
               p.passes_completed, p.progressive_passes, p.carries, p.progressive_carries,
               p.dribbles, p.dribbles_completed, p.tackles, p.tackles_won, p.interceptions,
               p.blocks, p.clearances, p.ball_recoveries, p.pressures, p.fouls, p.fouled,
               p.yellow_cards, p.red_cards, p.touches, COALESCE(x.xt, 0.0)
        FROM pstat p LEFT JOIN sh ON sh.player = p.player LEFT JOIN x ON x.player = p.player
    """
    return sql, params


# Bump when `normalize_name` changes how a name reduces, so stored keys get recomputed on
# the next open. 2: transliterate letters Unicode cannot decompose (ø, ß, ł, ...).
# 3: join clubs the source renamed mid-season (CLUB_RENAMES) -- bump when adding a pair.
NAMES_VERSION = 3

# A team needs this many games at the season's median before "thin" (under half) means
# anything; earlier in a season every count is small.
THIN_MIN_MEDIAN = 6
# A thin team whose first match comes after this share of the season's matches is a play-off
# side, not a split name. Measured on every play-off in the data: 0.86-0.99 (IRL 2015/20/21/26,
# FIN 2026).
PLAYOFF_LATE_SHARE = 0.85


@dataclass(frozen=True)
class TableRow:
    position: int
    team: str
    played: int
    won: int
    drawn: int
    lost: int
    goals_for: int
    goals_against: int
    goal_difference: int
    points: int


def _pts(gf: int, ga: int) -> int:
    return 3 if gf > ga else 1 if gf == ga else 0


# football-data.org squad positions are specific ("Centre-Back", "Right Winger", "Defensive
# Midfield"), so rank a roster by keyword rather than an exact lookup: keepers, then back,
# midfield, attack, with anything unrecognised last.
def _position_rank(position: str | None) -> int:
    p = (position or "").casefold()
    if "keeper" in p:
        return 0
    # Midfield before defence: football-data.org's "Defensive Midfield" is a midfielder, and
    # would otherwise be caught by the "defen" test below and mis-ranked as a defender.
    if "midfield" in p:
        return 2
    if "back" in p or "defen" in p:
        return 1
    if any(w in p for w in ("forward", "wing", "striker", "offence", "attack")):
        return 3
    return 4


def _res(gf: int, ga: int) -> str:
    return "W" if gf > ga else "D" if gf == ga else "L"


@dataclass(frozen=True)
class TeamForm:
    """A team's season-to-date form plus a recent-window snapshot, for the trends view."""

    team: str
    played: int
    points: int
    goals_for: int
    goals_against: int
    over25_rate: float
    btts_rate: float
    recent_form: str  # e.g. "WWDLW", oldest -> newest across the last N matches
    recent_points: int
    recent_played: int

    @property
    def ppg(self) -> float:
        return self.points / self.played if self.played else 0.0

    @property
    def recent_ppg(self) -> float:
        return self.recent_points / self.recent_played if self.recent_played else 0.0

    @property
    def trend(self) -> float:
        """Recent points-per-game minus season PPG: >0 improving, <0 sliding."""
        return self.recent_ppg - self.ppg


@dataclass(frozen=True)
class TeamStreak:
    """Active runs for a team (counted back from its most recent match) plus a season best."""

    team: str
    unbeaten: int
    winning: int
    winless: int
    scoring: int
    longest_unbeaten: int


@dataclass(frozen=True)
class MatchRecord:
    """A single notable result, for the records view."""

    match_date: object
    home: str
    away: str
    home_goals: int
    away_goals: int

    @property
    def score(self) -> str:
        return f"{self.home_goals}-{self.away_goals}"

    @property
    def total(self) -> int:
        return self.home_goals + self.away_goals

    @property
    def margin(self) -> int:
        return abs(self.home_goals - self.away_goals)


@dataclass(frozen=True)
class XgRow:
    name: str  # team or player
    team: str | None
    xg: float
    goals: int
    shots: int


@dataclass(frozen=True)
class PlayerRow:
    player: str
    team: str
    xg: float
    npxg: float  # non-penalty xG
    goals: int
    shots: int

    @property
    def xg_diff(self) -> float:
        """Goals minus xG -- finishing over/under-performance."""
        return self.goals - self.xg


@dataclass(frozen=True)
class PlayerProfile:
    """A player's full contribution across all loaded matches, shooting + everything else.

    Shooting (goals/xg/npxg/shots) comes from the shots table; the rest from aggregated
    per-match event stats. Rate stats are exposed via `per90` so a substitute and an
    ever-present are comparable.
    """

    player: str
    team: str
    position: str | None
    matches: int
    minutes: int
    goals: int
    xg: float
    npxg: float
    shots: int
    assists: int
    xa: float
    key_passes: int
    passes: int
    passes_completed: int
    progressive_passes: int
    carries: int
    progressive_carries: int
    dribbles: int
    dribbles_completed: int
    tackles: int
    tackles_won: int
    interceptions: int
    blocks: int
    clearances: int
    ball_recoveries: int
    pressures: int
    fouls: int
    fouled: int
    yellow_cards: int
    red_cards: int
    touches: int
    xt: float = 0.0
    """Open-play expected threat added by the player's passes and carries (models/xthreat)."""

    @property
    def goal_contributions(self) -> int:
        return self.goals + self.assists

    @property
    def xg_plus_xa(self) -> float:
        return self.xg + self.xa

    @property
    def xg_diff(self) -> float:
        return self.goals - self.xg

    @property
    def pass_pct(self) -> float:
        return 100.0 * self.passes_completed / self.passes if self.passes else 0.0

    @property
    def defensive_actions(self) -> int:
        """Tackles + interceptions + blocks + clearances + recoveries -- a defending tally."""
        return (
            self.tackles + self.interceptions + self.blocks + self.clearances + self.ball_recoveries
        )

    def per90(self, value: float) -> float:
        return value / self.minutes * 90.0 if self.minutes else 0.0


@dataclass(frozen=True)
class MatchLogRow:
    """One player's full stat line from a SINGLE match -- shooting + every event-stat column,
    with that match's own identity attached (date, competition, season, opponent, home/away).

    `PlayerProfile` sums this shape across every match into a season-long aggregate; this is
    the un-aggregated row it's built from, for a match-by-match view rather than one number.
    """

    match_id: int
    match_date: str | None
    competition: str | None
    season: str | None
    team: str
    opponent: str | None
    is_home: bool | None
    minutes: int
    goals: int
    xg: float
    assists: int
    xa: float
    key_passes: int
    passes: int
    passes_completed: int
    progressive_passes: int
    carries: int
    progressive_carries: int
    tackles: int
    interceptions: int
    blocks: int
    clearances: int
    ball_recoveries: int
    pressures: int
    fouls: int
    fouled: int
    yellow_cards: int
    red_cards: int
    touches: int

    @property
    def pass_pct(self) -> float:
        return 100.0 * self.passes_completed / self.passes if self.passes else 0.0

    @property
    def defensive_actions(self) -> int:
        return (
            self.tackles + self.interceptions + self.blocks + self.clearances + self.ball_recoveries
        )


@dataclass(frozen=True)
class ResultRow:
    """The slim result shape the models consume (satisfies their Outcome protocols)."""

    match_date: date
    home: str
    away: str
    home_norm: str
    away_norm: str
    fthg: int
    ftag: int
    home_shots_target: int | None = None
    away_shots_target: int | None = None
    home_xg: float | None = None
    away_xg: float | None = None
    # Closing 1X2 odds of this (already played) match -- the market's view of the two
    # teams, which `fit_poisson_shots(market_weight=...)` turns into implied expected goals.
    close_home_odds: float | None = None
    close_draw_odds: float | None = None
    close_away_odds: float | None = None
    close_over25_odds: float | None = None
    close_under25_odds: float | None = None


def _result_row(r: tuple[Any, ...]) -> ResultRow:
    """A ResultRow from (9 core columns + 5 closing-odds columns); xG stays None."""
    return ResultRow(
        match_date=r[0],
        home=r[1],
        away=r[2],
        home_norm=r[3],
        away_norm=r[4],
        fthg=r[5],
        ftag=r[6],
        home_shots_target=r[7],
        away_shots_target=r[8],
        close_home_odds=r[9],
        close_draw_odds=r[10],
        close_away_odds=r[11],
        close_over25_odds=r[12],
        close_under25_odds=r[13],
    )


@dataclass(frozen=True)
class OddsRow:
    """A dated result plus its closing 1X2 odds, for market-edge analysis.

    Satisfies the same DatedOutcome shape the models fit on (match_date, home_norm,
    away_norm, fthg, ftag), with the closing decimal odds alongside. Odds may be None.
    """

    match_date: date
    home: str
    away: str
    home_norm: str
    away_norm: str
    fthg: int
    ftag: int
    close_home_odds: float | None
    close_draw_odds: float | None
    close_away_odds: float | None
    home_shots_target: int | None = None
    away_shots_target: int | None = None
    home_xg: float | None = None
    away_xg: float | None = None
    close_over25_odds: float | None = None
    close_under25_odds: float | None = None
    # The same bookmaker's early line (days before kickoff), for line-movement analysis.
    early_home_odds: float | None = None
    early_draw_odds: float | None = None
    early_away_odds: float | None = None
    close_odds_book: str | None = None

    @property
    def has_odds(self) -> bool:
        return None not in (self.close_home_odds, self.close_draw_odds, self.close_away_odds)

    @property
    def has_early_odds(self) -> bool:
        return None not in (self.early_home_odds, self.early_draw_odds, self.early_away_odds)


@dataclass(frozen=True)
class TeamMatchXg:
    """One match's team xG from a provider, bridged to the results table's club names."""

    provider: str
    fixture_id: int
    league_id: int
    season: str  # football-data.co.uk season code ("2425"), matching `results`
    division: str
    match_date: date
    home: str  # the provider's names
    away: str
    home_norm: str | None  # bridged results-table names; None if unmatched
    away_norm: str | None
    home_xg: float | None
    away_xg: float | None
    fetched_at: datetime


@dataclass(frozen=True)
class OddsLine:
    """The latest pre-match line for an upcoming match, plus where it started."""

    division: str
    match_date: date
    kickoff: str | None
    home: str
    away: str
    home_norm: str
    away_norm: str
    book: str
    home_odds: float
    draw_odds: float
    away_odds: float
    over25_odds: float | None
    under25_odds: float | None
    observed_at: datetime
    first_home_odds: float
    first_draw_odds: float
    first_away_odds: float
    first_observed_at: datetime
    observations: int


@dataclass(frozen=True)
class MatchMeta:
    """StatsBomb match identity: what competition/season a match_id belongs to."""

    match_id: int
    competition: str
    season: str
    competition_id: int | None
    season_id: int | None
    match_date: str | None
    home_team: str
    away_team: str

    @property
    def label(self) -> str:
        return f"{self.home_team} v {self.away_team}"


@dataclass(frozen=True)
class SquadMember:
    """One player on a club's current roster, from football-data.org's teams endpoint.

    `team_norm`/`player_norm` are `normalize_name` outputs so a squad row joins straight
    onto results (`home_norm`) and StatsBomb player rows without a second identity system.
    """

    competition: str
    team: str
    team_norm: str
    team_id: int | None
    player: str
    player_norm: str
    position: str | None
    nationality: str | None
    date_of_birth: str | None
    fetched_at: str


@dataclass(frozen=True)
class SquadRow:
    """A squad member as read back for display."""

    player: str
    position: str | None
    nationality: str | None
    date_of_birth: str | None

    @property
    def age(self) -> int | None:
        """Whole years from date_of_birth to today, or None if the DOB is missing/bad."""
        if not self.date_of_birth:
            return None
        try:
            born = date.fromisoformat(self.date_of_birth[:10])
        except ValueError:
            return None
        today = date.today()
        return today.year - born.year - ((today.month, today.day) < (born.month, born.day))


class AnalyticsDB:
    def __init__(self, path: Path | str, *, connect_retries: int = 6) -> None:
        self.path = Path(path)
        if self.path.parent != Path():
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._con = self._connect(connect_retries)
        self._con.execute("SET enable_progress_bar = false")  # keep CLI output clean
        self._con.execute(_SCHEMA)
        self._migrate()

    def _connect(self, retries: int) -> duckdb.DuckDBPyConnection:
        """Open the database, retrying briefly if another process holds the write lock.

        DuckDB is single-writer: while `soccer serve` writes its 6-hourly refresh, a
        dashboard read would otherwise raise. The write window is milliseconds, so a short
        backoff lets the two run side by side instead of erroring the page.
        """
        import time

        for attempt in range(retries):
            try:
                return duckdb.connect(str(self.path))
            except (duckdb.IOException, duckdb.ConnectionException):
                if attempt == retries - 1:
                    raise
                time.sleep(0.2 * (attempt + 1))
        raise RuntimeError("unreachable")  # pragma: no cover

    def _migrate(self) -> None:
        """Idempotent column additions for databases created before a column existed."""
        self._con.execute(
            "CREATE TABLE IF NOT EXISTS store_meta (key VARCHAR PRIMARY KEY, value VARCHAR)"
        )
        row = self._con.execute("SELECT value FROM store_meta WHERE key='names_version'").fetchone()
        if row is None or int(row[0]) < NAMES_VERSION:
            self._renormalize_names()
            self._con.execute(
                "INSERT OR REPLACE INTO store_meta VALUES ('names_version', ?)",
                [str(NAMES_VERSION)],
            )
        for column in (
            "close_home_odds",
            "close_draw_odds",
            "close_away_odds",
            "close_over25_odds",
            "close_under25_odds",
        ):
            self._con.execute(f"ALTER TABLE results ADD COLUMN IF NOT EXISTS {column} DOUBLE")
        self._con.execute("ALTER TABLE results ADD COLUMN IF NOT EXISTS close_odds_book VARCHAR")
        for column in ("early_home_odds", "early_draw_odds", "early_away_odds"):
            self._con.execute(f"ALTER TABLE results ADD COLUMN IF NOT EXISTS {column} DOUBLE")

    def _renormalize_names(self) -> None:
        """Recompute stored name keys after a change to `normalize_name` (see NAMES_VERSION).

        Only names with non-ASCII letters can have changed, so only those are touched; each
        key is recomputed from its stored display name. Then clubs the source renamed
        (CLUB_RENAMES) take their new name and key, as freshly parsed files do.
        """
        from soccer.domain.names import normalize_name

        for table, name, norm in (
            ("results", "home", "home_norm"),
            ("results", "away", "away_norm"),
            ("squads", "team", "team_norm"),
        ):
            rows = self._con.execute(
                f"SELECT DISTINCT {name}, {norm} FROM {table} "
                f"WHERE regexp_matches({name}, '[^\\x00-\\x7F]')"
            ).fetchall()
            for display, stored in rows:
                fresh = normalize_name(display)
                if fresh and fresh != stored:
                    self._con.execute(
                        f"UPDATE {table} SET {norm}=? WHERE {name}=?", [fresh, display]
                    )
        for (division, old), new in CLUB_RENAMES.items():
            for table in ("results", "odds_observation"):
                for side in ("home", "away"):
                    self._con.execute(
                        f"UPDATE {table} SET {side}=?, {side}_norm=? WHERE division=? AND {side}=?",
                        [new, normalize_name(new), division, old],
                    )

    def close(self) -> None:
        self._con.close()

    def __enter__(self) -> AnalyticsDB:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def load_results(self, results: list[MatchResult]) -> int:
        """Load results, replacing each (season, division) unit so re-ingest is idempotent.

        A division-season is the natural reload unit: football-data.co.uk revises a
        season's file as matches are played, so replacing the whole unit keeps it current
        without duplicating rows.
        """
        if not results:
            return 0

        # Infer types from every row: older seasons lack some odds columns entirely, so the
        # first 100 rows alone can make a float column look all-null.
        frame = pl.DataFrame([asdict(r) for r in results], infer_schema_length=None)
        units = {(r.season, r.division) for r in results}

        # DuckDB reads the Polars frame directly by name via a replacement scan.
        self._con.register("incoming", frame)
        try:
            self._con.execute("BEGIN")
            for season, division in units:
                self._con.execute(
                    "DELETE FROM results WHERE season = ? AND division = ?",
                    [season, division],
                )
            self._con.execute("INSERT INTO results BY NAME SELECT * FROM incoming")
            self._con.execute("COMMIT")
        except Exception:
            self._con.execute("ROLLBACK")
            raise
        finally:
            self._con.unregister("incoming")
        return len(results)

    def team_games(self, season: str, division: str) -> dict[str, int]:
        """Matches played per normalized team in one season of one division."""
        rows = self._con.execute(
            "SELECT team, COUNT(*) FROM ("
            "  SELECT home_norm AS team FROM results WHERE division = ? AND season = ?"
            "  UNION ALL"
            "  SELECT away_norm FROM results WHERE division = ? AND season = ?"
            ") GROUP BY team",
            [division, season, division, season],
        ).fetchall()
        return {team: n for team, n in rows}

    def thin_teams(self, season: str, division: str) -> set[str]:
        """Teams that played under half the season's median games (once that median is 6+):
        a club split across two spellings, or a lower-division side in a play-off."""
        teams = self.team_games(season, division)
        counts = sorted(teams.values())
        median = counts[len(counts) // 2] if counts else 0
        if median < THIN_MIN_MEDIAN:
            return set()
        return {t for t, n in teams.items() if n < 0.5 * median}

    def playoff_sides(self, season: str, division: str) -> set[str]:
        """Thin teams whose first match came after PLAYOFF_LATE_SHARE of the season's matches:
        promotion/relegation play-off opponents from the division below (FIN 2026 PK-35 v
        Jaro, IRL 2026 UC Dublin v Drogheda). A split spelling plays all season instead."""
        thin = self.thin_teams(season, division)
        if not thin:
            return set()
        dates = [
            r[0]
            for r in self._con.execute(
                "SELECT match_date FROM results WHERE season = ? AND division = ? "
                "ORDER BY match_date",
                [season, division],
            ).fetchall()
        ]
        sides: set[str] = set()
        for team in thin:
            first = self._con.execute(
                "SELECT MIN(match_date) FROM results WHERE season = ? AND division = ? "
                "AND (home_norm = ? OR away_norm = ?)",
                [season, division, team, team],
            ).fetchone()
            if first is None or first[0] is None:
                continue
            before = sum(d < first[0] for d in dates)
            if before >= PLAYOFF_LATE_SHARE * len(dates):
                sides.add(team)
        return sides

    def _league_games(self, season: str, division: str) -> tuple[str, list[str]]:
        """(WHERE clause, its parameters) for a season's results without play-off matches.
        Only "?" placeholders are ever built into the clause."""
        excluded = sorted(self.playoff_sides(season, division))
        skip = ""
        if excluded:
            marks = ", ".join("?" for _ in excluded)
            skip = f" AND home_norm NOT IN ({marks}) AND away_norm NOT IN ({marks})"
        return f"season=? AND division=?{skip}", [season, division, *excluded, *excluded]

    def league_table(self, season: str, division: str) -> list[TableRow]:
        """Compute a standings table from results -- validates the data end to end.

        Play-off matches against a lower-division side (`playoff_sides`) are left out: they
        are real results (ratings keep them) but not league games, and they added a 1-2 game
        "PK-35" row to the bottom of the table and extra games to its opponent's row."""
        where, params = self._league_games(season, division)
        rows = self._con.execute(
            f"""
            WITH sides AS (
                SELECT home AS team, fthg AS gf, ftag AS ga,
                       CASE WHEN fthg>ftag THEN 3 WHEN fthg=ftag THEN 1 ELSE 0 END AS pts,
                       (fthg>ftag)::INT AS w, (fthg=ftag)::INT AS d, (fthg<ftag)::INT AS l
                FROM results WHERE {where}
                UNION ALL
                SELECT away AS team, ftag AS gf, fthg AS ga,
                       CASE WHEN ftag>fthg THEN 3 WHEN ftag=fthg THEN 1 ELSE 0 END AS pts,
                       (ftag>fthg)::INT AS w, (ftag=fthg)::INT AS d, (ftag<fthg)::INT AS l
                FROM results WHERE {where}
            )
            SELECT team, COUNT(*) AS played, SUM(w) AS won, SUM(d) AS drawn,
                   SUM(l) AS lost, SUM(gf) AS gf, SUM(ga) AS ga,
                   SUM(gf)-SUM(ga) AS gd, SUM(pts) AS pts
            FROM sides GROUP BY team
            ORDER BY pts DESC, gd DESC, gf DESC, team
            """,
            params + params,
        ).fetchall()

        return [
            TableRow(
                position=i + 1,
                team=r[0],
                played=r[1],
                won=r[2],
                drawn=r[3],
                lost=r[4],
                goals_for=r[5],
                goals_against=r[6],
                goal_difference=r[7],
                points=r[8],
            )
            for i, r in enumerate(rows)
        ]

    def team_form(self, season: str, division: str, *, last_n: int = 5) -> list[TeamForm]:
        """Per-team form for a season, sorted hottest-first (recent PPG, then season PPG).

        Season-to-date points/goals and over-2.5 / both-teams-scored rates, plus a
        last-`last_n` window and its record string, so the trends view can show who is
        rising or sliding relative to their own season baseline.
        """
        from collections import defaultdict

        where, params = self._league_games(season, division)
        rows = self._con.execute(
            "SELECT match_date, home, away, fthg, ftag FROM results "
            f"WHERE {where} ORDER BY match_date, home",
            params,
        ).fetchall()

        # team -> chronological list of (points, gf, ga, result_char, over25, btts)
        history: dict[str, list[tuple[int, int, int, str, bool, bool]]] = defaultdict(list)
        for _md, home, away, hg, ag in rows:
            over25, btts = (hg + ag) > 2, hg > 0 and ag > 0
            history[home].append((_pts(hg, ag), hg, ag, _res(hg, ag), over25, btts))
            history[away].append((_pts(ag, hg), ag, hg, _res(ag, hg), over25, btts))

        forms: list[TeamForm] = []
        for team, games in history.items():
            played = len(games)
            recent = games[-last_n:]
            forms.append(
                TeamForm(
                    team=team,
                    played=played,
                    points=sum(g[0] for g in games),
                    goals_for=sum(g[1] for g in games),
                    goals_against=sum(g[2] for g in games),
                    over25_rate=sum(1 for g in games if g[4]) / played,
                    btts_rate=sum(1 for g in games if g[5]) / played,
                    recent_form="".join(g[3] for g in recent),
                    recent_points=sum(g[0] for g in recent),
                    recent_played=len(recent),
                )
            )
        forms.sort(key=lambda f: (-f.recent_ppg, -f.ppg, f.team))
        return forms

    def team_streaks(self, season: str, division: str) -> list[TeamStreak]:
        """Active runs per team (unbeaten / winning / winless / scoring), longest-run first.

        Streaks are counted back from each team's most recent match, so they answer "who is
        on a run right now" -- the records-to-watch view. `longest_unbeaten` is the season's
        best unbeaten sequence for context.
        """
        from collections import defaultdict

        where, params = self._league_games(season, division)
        rows = self._con.execute(
            "SELECT match_date, home, away, fthg, ftag FROM results "
            f"WHERE {where} ORDER BY match_date, home",
            params,
        ).fetchall()
        history: dict[str, list[tuple[str, bool]]] = defaultdict(list)
        for _md, home, away, hg, ag in rows:
            history[home].append((_res(hg, ag), hg > 0))
            history[away].append((_res(ag, hg), ag > 0))

        def run_back(seq: list[tuple[str, bool]], predicate: Callable[..., bool]) -> int:
            count = 0
            for item in reversed(seq):
                if predicate(item):
                    count += 1
                else:
                    break
            return count

        def longest_run(seq: list[tuple[str, bool]], predicate: Callable[..., bool]) -> int:
            best = current = 0
            for item in seq:
                current = current + 1 if predicate(item) else 0
                best = max(best, current)
            return best

        streaks = [
            TeamStreak(
                team=team,
                unbeaten=run_back(games, lambda g: g[0] != "L"),
                winning=run_back(games, lambda g: g[0] == "W"),
                winless=run_back(games, lambda g: g[0] != "W"),
                scoring=run_back(games, lambda g: g[1]),
                longest_unbeaten=longest_run(games, lambda g: g[0] != "L"),
            )
            for team, games in history.items()
        ]
        streaks.sort(key=lambda s: (-s.unbeaten, -s.winning, s.team))
        return streaks

    def _match_records(
        self, season: str, division: str, order_by: str, limit: int
    ) -> list[MatchRecord]:
        rows = self._con.execute(
            "SELECT match_date, home, away, fthg, ftag FROM results "
            f"WHERE season=? AND division=? ORDER BY {order_by} LIMIT ?",  # order_by is internal
            [season, division, limit],
        ).fetchall()
        return [MatchRecord(*r) for r in rows]

    def biggest_wins(self, season: str, division: str, *, limit: int = 5) -> list[MatchRecord]:
        """Results with the largest winning margin (ties broken by total goals)."""
        return self._match_records(season, division, "ABS(fthg-ftag) DESC, (fthg+ftag) DESC", limit)

    def highest_scoring(self, season: str, division: str, *, limit: int = 5) -> list[MatchRecord]:
        """Results with the most total goals."""
        return self._match_records(season, division, "(fthg+ftag) DESC, ABS(fthg-ftag) DESC", limit)

    def notable_matches(
        self, division: str, order_by: str, *, limit: int = 5
    ) -> list[tuple[str, str, str, int, int]]:
        """(season, home, away, fthg, ftag) for a division across ALL seasons, ranked.

        `order_by` is an internal expression (never user input) -- e.g. biggest margin or
        most goals -- for all-time leaderboards over the full loaded history.
        """
        return self._con.execute(
            f"SELECT season, home, away, fthg, ftag FROM results WHERE division=? "
            f"ORDER BY {order_by} LIMIT ?",
            [division, limit],
        ).fetchall()

    def result_count(self, season: str | None = None, division: str | None = None) -> int:
        clauses: list[str] = []
        params: list[str] = []
        if season is not None:
            clauses.append("season = ?")
            params.append(season)
        if division is not None:
            clauses.append("division = ?")
            params.append(division)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        row = self._con.execute(f"SELECT COUNT(*) FROM results{where}", params).fetchone()
        assert row is not None
        return int(row[0])

    def delete_division(self, division: str) -> int:
        """Remove all results for a division. Returns the number of rows removed."""
        removed = self.result_count(division=division)
        self._con.execute("DELETE FROM results WHERE division = ?", [division])
        return removed

    def seasons_loaded(self) -> list[tuple[str, str, int]]:
        """(season, division, match count) for everything loaded, newest season first."""
        rows = self._con.execute(
            "SELECT season, division, COUNT(*) FROM results GROUP BY season, division"
        ).fetchall()
        # Order in Python: season codes must sort chronologically, not lexically (a 1990s
        # code like "9900" is lexically greater than "2526" but chronologically earlier).
        return sorted(rows, key=lambda r: (-season_sort_key(r[0]), r[1]))

    def latest_season(self, division: str) -> str | None:
        """The most-recent loaded season for a division, or None if it has no results.

        Lets forecasting fit on whatever a division's newest data is without hardcoding a
        season string. Uses a chronological key, not lexical MAX -- once pre-2000 history
        is loaded, "9900" (1999/2000) is lexically the largest but chronologically oldest.
        """
        rows = self._con.execute(
            "SELECT DISTINCT season FROM results WHERE division = ?", [division]
        ).fetchall()
        seasons = [r[0] for r in rows]
        return max(seasons, key=season_sort_key) if seasons else None

    def latest_result_date(self, division: str | None = None) -> date | None:
        """The newest match date loaded -- for one division, or across the whole store."""
        if division is None:
            row = self._con.execute("SELECT MAX(match_date) FROM results").fetchone()
        else:
            row = self._con.execute(
                "SELECT MAX(match_date) FROM results WHERE division = ?", [division]
            ).fetchone()
        return row[0] if row else None

    def outcomes_for(
        self, season: str, division: str, *, league_only: bool = False
    ) -> list[ResultRow]:
        """Results for one (season, division) in date order, for the models to fit on.

        `league_only` drops play-off matches (`playoff_sides`), as `league_table` does: use it
        wherever the rows stand for the league itself -- its clubs, standings or fixtures left
        to play. Counting PK-35 as a 13th Finnish club gave a finished season 22 imaginary
        fixtures and its champion 68% title odds (2026-12-21)."""
        rows = self._con.execute(
            "SELECT match_date, home, away, home_norm, away_norm, fthg, ftag, "
            "home_shots_target, away_shots_target, close_home_odds, close_draw_odds, "
            "close_away_odds, close_over25_odds, close_under25_odds "
            "FROM results WHERE season=? AND division=? ORDER BY match_date, home",
            [season, division],
        ).fetchall()
        outcomes = [_result_row(r) for r in rows]
        if league_only and (sides := self.playoff_sides(season, division)):
            return [o for o in outcomes if not {o.home_norm, o.away_norm} & sides]
        return outcomes

    def head_to_head(
        self, a_norm: str, b_norm: str, *, limit: int = 200
    ) -> list[tuple[str, str, date, str, str, int, int]]:
        """Every result between two teams (either orientation), across all loaded seasons.

        Returns (season, division, match_date, home, away, fthg, ftag), most recent first --
        the raw material for a head-to-head summary spanning the whole loaded history.
        """
        return self._con.execute(
            "SELECT season, division, match_date, home, away, fthg, ftag FROM results "
            "WHERE (home_norm=? AND away_norm=?) OR (home_norm=? AND away_norm=?) "
            "ORDER BY match_date DESC LIMIT ?",
            [a_norm, b_norm, b_norm, a_norm, limit],
        ).fetchall()

    def recent_outcomes_through(
        self, division: str, season: str, *, n_seasons: int = 3
    ) -> list[ResultRow]:
        """Outcomes from the `n_seasons` most recent seasons up to and including `season`.

        Combined and date-ordered, for a recency-weighted fit: pairing this with a
        time-decay Dixon-Coles blends last season as a prior while letting recent form
        dominate. Season windows are chosen chronologically (not by lexical string order).
        """
        all_seasons = [
            r[0]
            for r in self._con.execute(
                "SELECT DISTINCT season FROM results WHERE division=?", [division]
            ).fetchall()
        ]
        cutoff = season_sort_key(season)
        seasons = sorted(
            (s for s in all_seasons if season_sort_key(s) <= cutoff),
            key=season_sort_key,
            reverse=True,
        )[:n_seasons]
        if not seasons:
            return []
        placeholders = ",".join("?" * len(seasons))
        rows = self._con.execute(
            "SELECT match_date, home, away, home_norm, away_norm, fthg, ftag, "
            "home_shots_target, away_shots_target, close_home_odds, close_draw_odds, "
            "close_away_odds, close_over25_odds, close_under25_odds "
            f"FROM results WHERE division=? AND season IN ({placeholders}) "
            "ORDER BY match_date, home",
            [division, *seasons],
        ).fetchall()
        return [_result_row(r) for r in rows]

    def outcomes_with_odds(self, season: str, division: str) -> list[OddsRow]:
        """Results for one (season, division) carrying closing 1X2 odds, date order.

        For the market-edge analysis. Rows without a full odds triple keep None there;
        the value backtest skips them, so pre-odds seasons degrade rather than break.
        """
        rows = self._con.execute(
            "SELECT match_date, home, away, home_norm, away_norm, fthg, ftag, "
            "       close_home_odds, close_draw_odds, close_away_odds, "
            "       home_shots_target, away_shots_target, close_over25_odds, close_under25_odds, "
            "       early_home_odds, early_draw_odds, early_away_odds, close_odds_book "
            "FROM results WHERE season=? AND division=? ORDER BY match_date, home",
            [season, division],
        ).fetchall()
        return [
            OddsRow(
                match_date=r[0],
                home=r[1],
                away=r[2],
                home_norm=r[3],
                away_norm=r[4],
                fthg=r[5],
                ftag=r[6],
                close_home_odds=r[7],
                close_draw_odds=r[8],
                close_away_odds=r[9],
                home_shots_target=r[10],
                away_shots_target=r[11],
                close_over25_odds=r[12],
                close_under25_odds=r[13],
                early_home_odds=r[14],
                early_draw_odds=r[15],
                early_away_odds=r[16],
                close_odds_book=r[17],
            )
            for r in rows
        ]

    def results_between(self, division: str, start: date, end: date) -> list[OddsRow]:
        """Every result in a division dated start..end inclusive (any season), with its
        closing odds -- the candidates a forecast-ledger row is graded against."""
        rows = self._con.execute(
            "SELECT match_date, home, away, home_norm, away_norm, fthg, ftag, "
            "       close_home_odds, close_draw_odds, close_away_odds "
            "FROM results WHERE division=? AND match_date BETWEEN ? AND ? "
            "ORDER BY match_date, home",
            [division, start, end],
        ).fetchall()
        return [
            OddsRow(
                match_date=r[0],
                home=r[1],
                away=r[2],
                home_norm=r[3],
                away_norm=r[4],
                fthg=r[5],
                ftag=r[6],
                close_home_odds=r[7],
                close_draw_odds=r[8],
                close_away_odds=r[9],
            )
            for r in rows
        ]

    def outcome_counts(self, division: str, start: date, before: date) -> tuple[int, int, int]:
        """(home wins, draws, away wins) in a division dated start <= date < before."""
        row = self._con.execute(
            "SELECT COUNT(*) FILTER (WHERE fthg > ftag), COUNT(*) FILTER (WHERE fthg = ftag), "
            "       COUNT(*) FILTER (WHERE fthg < ftag) "
            "FROM results WHERE division=? AND match_date >= ? AND match_date < ?",
            [division, start, before],
        ).fetchone()
        return (int(row[0]), int(row[1]), int(row[2])) if row else (0, 0, 0)

    def odds_coverage(self, season: str, division: str) -> tuple[int, int]:
        """(matches with a full closing-odds triple, total matches) for a slice."""
        row = self._con.execute(
            "SELECT COUNT(*) FILTER (WHERE close_home_odds IS NOT NULL "
            "  AND close_draw_odds IS NOT NULL AND close_away_odds IS NOT NULL), COUNT(*) "
            "FROM results WHERE season=? AND division=?",
            [season, division],
        ).fetchone()
        return (row[0], row[1]) if row else (0, 0)

    # --- Team xG (API-Football) --------------------------------------------------

    def upsert_team_xg(self, rows: list[TeamMatchXg]) -> int:
        for r in rows:
            self._con.execute(
                "INSERT OR REPLACE INTO team_match_xg VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                [
                    r.provider,
                    r.fixture_id,
                    r.league_id,
                    r.season,
                    r.division,
                    r.match_date,
                    r.home,
                    r.away,
                    r.home_norm,
                    r.away_norm,
                    r.home_xg,
                    r.away_xg,
                    r.fetched_at,
                ],
            )
        return len(rows)

    def team_xg_fixture_ids(self, provider: str, league_id: int, season: str) -> set[int]:
        rows = self._con.execute(
            "SELECT fixture_id FROM team_match_xg WHERE provider=? AND league_id=? AND season=?",
            [provider, league_id, season],
        ).fetchall()
        return {int(r[0]) for r in rows}

    def team_xg_for(self, division: str, season: str) -> list[TeamMatchXg]:
        rows = self._con.execute(
            "SELECT * FROM team_match_xg WHERE division=? AND season=? ORDER BY match_date",
            [division, season],
        ).fetchall()
        return [TeamMatchXg(*r) for r in rows]

    # --- Upcoming-match odds ---------------------------------------------------

    def load_upcoming_odds(self, lines: list[UpcomingOdds], observed_at: datetime) -> int:
        """Record a fetch of upcoming lines; returns how many were new observations.

        A line identical to the latest stored one for the same match and book is not
        re-added, so the table holds one row per distinct price, i.e. the line's history.
        """
        if not lines:
            return 0
        added = 0
        self._con.execute("BEGIN")
        try:
            for o in lines:
                last = self._con.execute(
                    "SELECT home_odds, draw_odds, away_odds, over25_odds, under25_odds "
                    "FROM odds_observation WHERE division=? AND match_date=? AND home_norm=? "
                    "AND away_norm=? AND book=? ORDER BY observed_at DESC LIMIT 1",
                    [o.division, o.match_date, o.home_norm, o.away_norm, o.book],
                ).fetchone()
                price = (o.home_odds, o.draw_odds, o.away_odds, o.over25_odds, o.under25_odds)
                if last is not None and tuple(last) == price:
                    continue
                self._con.execute(
                    "INSERT INTO odds_observation VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    [
                        o.division,
                        o.match_date,
                        o.kickoff,
                        o.home,
                        o.away,
                        o.home_norm,
                        o.away_norm,
                        o.book,
                        *price,
                        observed_at,
                    ],
                )
                added += 1
            self._con.execute("COMMIT")
        except Exception:
            self._con.execute("ROLLBACK")
            raise
        return added

    def upcoming_odds(self, from_date: date) -> list[OddsLine]:
        """The latest observed line per match on or after `from_date`, kickoff order."""
        rows = self._con.execute(
            "SELECT division, match_date, kickoff, home, away, home_norm, away_norm, book, "
            "       home_odds, draw_odds, away_odds, over25_odds, under25_odds, observed_at, "
            "       first_home, first_draw, first_away, first_observed, n_obs "
            "FROM ("
            "  SELECT *, "
            "    first_value(home_odds) OVER w AS first_home, "
            "    first_value(draw_odds) OVER w AS first_draw, "
            "    first_value(away_odds) OVER w AS first_away, "
            "    first_value(observed_at) OVER w AS first_observed, "
            "    count(*) OVER w AS n_obs, "
            "    row_number() OVER (PARTITION BY division, match_date, home_norm, away_norm, book "
            "                       ORDER BY observed_at DESC) AS rn "
            "  FROM odds_observation WHERE match_date >= ? "
            "  WINDOW w AS (PARTITION BY division, match_date, home_norm, away_norm, book "
            "               ORDER BY observed_at "
            "               ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)"
            ") WHERE rn = 1 ORDER BY match_date, kickoff, division, home",
            [from_date],
        ).fetchall()
        return [OddsLine(*r) for r in rows]

    def latest_odds_observation(self) -> datetime | None:
        row = self._con.execute("SELECT max(observed_at) FROM odds_observation").fetchone()
        return row[0] if row else None

    # --- StatsBomb shots / xG -------------------------------------------------

    def load_shots(self, shots: list[Shot]) -> int:
        """Load shots, replacing each match's set so re-ingest is idempotent."""
        if not shots:
            return 0
        frame = pl.DataFrame([asdict(s) for s in shots])
        match_ids = {s.match_id for s in shots}
        self._con.register("incoming_shots", frame)
        try:
            self._con.execute("BEGIN")
            for match_id in match_ids:
                self._con.execute("DELETE FROM shots WHERE match_id = ?", [match_id])
            self._con.execute("INSERT INTO shots BY NAME SELECT * FROM incoming_shots")
            self._con.execute("COMMIT")
        except Exception:
            self._con.execute("ROLLBACK")
            raise
        finally:
            self._con.unregister("incoming_shots")
        return len(shots)

    def team_xg(self, match_id: int) -> list[XgRow]:
        """Per-team xG, goals and shot count for a match, highest xG first."""
        rows = self._con.execute(
            "SELECT team, SUM(xg), SUM(is_goal::INT), COUNT(*) FROM shots "
            "WHERE match_id=? GROUP BY team ORDER BY SUM(xg) DESC",
            [match_id],
        ).fetchall()
        return [XgRow(name=r[0], team=None, xg=r[1], goals=r[2], shots=r[3]) for r in rows]

    def top_shooters(self, match_id: int, limit: int = 10) -> list[XgRow]:
        """Players by total xG in a match."""
        rows = self._con.execute(
            "SELECT player, team, SUM(xg), SUM(is_goal::INT), COUNT(*) FROM shots "
            "WHERE match_id=? GROUP BY player, team ORDER BY SUM(xg) DESC LIMIT ?",
            [match_id, limit],
        ).fetchall()
        return [XgRow(name=r[0], team=r[1], xg=r[2], goals=r[3], shots=r[4]) for r in rows]

    def match_xg_by_competition(
        self, competition: str, season: str
    ) -> list[tuple[int, str | None, str, str, float, float]]:
        """(match_id, match_date, home_team, away_team, home_xg, away_xg) for one StatsBomb
        competition/season, raw team-name strings as StatsBomb spells them (not normalized).

        The raw ingredient for bridging StatsBomb's own shot-quality xG onto a
        football-data.co.uk result row for backtesting -- name resolution and the actual
        merge live with the caller (see `fit_poisson_xg` and the model comparison
        experiment), since this method only knows what StatsBomb itself reports.
        """
        return self._con.execute(
            "SELECT m.match_id, m.match_date, m.home_team, m.away_team, "
            "  SUM(CASE WHEN s.team = m.home_team THEN s.xg ELSE 0 END) AS home_xg, "
            "  SUM(CASE WHEN s.team = m.away_team THEN s.xg ELSE 0 END) AS away_xg "
            "FROM match_meta m JOIN shots s ON s.match_id = m.match_id "
            "WHERE m.competition = ? AND m.season = ? "
            "GROUP BY m.match_id, m.match_date, m.home_team, m.away_team",
            [competition, season],
        ).fetchall()

    def shots_for(self, match_id: int) -> list[dict[str, object]]:
        """All shots in a match with location, for shot-map rendering."""
        rows = self._con.execute(
            "SELECT team, player, minute, x, y, xg, outcome, is_goal FROM shots "
            "WHERE match_id=? ORDER BY minute",
            [match_id],
        ).fetchall()
        return [
            {
                "team": r[0],
                "player": r[1],
                "minute": r[2],
                "x": r[3],
                "y": r[4],
                "xg": r[5],
                "outcome": r[6],
                "is_goal": r[7],
            }
            for r in rows
        ]

    def matches_with_shots(self) -> list[int]:
        return [
            r[0]
            for r in self._con.execute(
                "SELECT DISTINCT match_id FROM shots ORDER BY match_id"
            ).fetchall()
        ]

    def shot_match_labels(self) -> list[tuple[int, str]]:
        """(match_id, 'Team A vs Team B') for every match with shots, for a selector."""
        rows = self._con.execute(
            "SELECT match_id, string_agg(DISTINCT team, ' vs ') "
            "FROM shots GROUP BY match_id ORDER BY match_id"
        ).fetchall()
        return [(r[0], r[1]) for r in rows]

    def shot_matches_indexed(self) -> list[tuple[int, str, str, str, str | None]]:
        """(match_id, label, competition, season, date) for matches with shots.

        Uses the real home/away, competition and season from match_meta when present,
        falling back to the aggregated team names, 'Other' and '' so matches ingested
        before metadata still appear. Ordered by competition then season then date.
        """
        rows = self._con.execute(
            "SELECT s.match_id, "
            "  COALESCE(m.home_team || ' v ' || m.away_team, "
            "           string_agg(DISTINCT s.team, ' v ')) AS label, "
            "  COALESCE(m.competition, 'Other') AS competition, "
            "  COALESCE(m.season, '') AS season, m.match_date "
            "FROM shots s LEFT JOIN match_meta m ON m.match_id = s.match_id "
            "GROUP BY s.match_id, m.home_team, m.away_team, m.competition, m.season, m.match_date "
            "ORDER BY competition, season DESC, m.match_date NULLS FIRST, s.match_id"
        ).fetchall()
        return [(r[0], r[1], r[2], r[3], r[4]) for r in rows]

    def player_leaderboard(
        self, *, limit: int = 20, min_shots: int = 3, order: str = "xg"
    ) -> list[PlayerRow]:
        """Players ranked across all loaded shots -- xG, non-penalty xG, goals, shots.

        `order` is 'xg', 'goals' or 'npxg'. `min_shots` filters out cameo appearances.
        """
        order_col = {"xg": "xg", "goals": "goals", "npxg": "npxg"}.get(order, "xg")
        rows = self._con.execute(
            f"""
            SELECT player, mode(team) AS team, SUM(xg) AS xg,
                   COALESCE(SUM(xg) FILTER (WHERE NOT is_penalty), 0) AS npxg,
                   SUM(is_goal::INT) AS goals, COUNT(*) AS shots
            FROM shots GROUP BY player
            HAVING COUNT(*) >= ?
            ORDER BY {order_col} DESC
            LIMIT ?
            """,  # order_col is from a fixed allowlist above
            [min_shots, limit],
        ).fetchall()
        return [
            PlayerRow(player=r[0], team=r[1], xg=r[2], npxg=r[3], goals=r[4], shots=r[5])
            for r in rows
        ]

    def player_shot_log(self, player: str) -> list[dict[str, object]]:
        """One player's shots across all loaded matches, for a profile view."""
        rows = self._con.execute(
            "SELECT match_id, minute, xg, outcome, is_goal, is_penalty, body_part "
            "FROM shots WHERE player=? ORDER BY match_id, minute",
            [player],
        ).fetchall()
        return [
            {
                "match_id": r[0],
                "minute": r[1],
                "xg": r[2],
                "outcome": r[3],
                "is_goal": r[4],
                "is_penalty": r[5],
                "body_part": r[6],
            }
            for r in rows
        ]

    def player_count(self) -> int:
        row = self._con.execute("SELECT COUNT(DISTINCT player) FROM shots").fetchone()
        assert row is not None
        return int(row[0])

    # --- StatsBomb full-event player stats ------------------------------------

    def load_player_stats(self, stats: list[PlayerMatchStats]) -> int:
        """Load per-match player stats, replacing each match's set so re-ingest is idempotent."""
        if not stats:
            return 0
        frame = pl.DataFrame([asdict(s) for s in stats])
        match_ids = {s.match_id for s in stats}
        self._con.register("incoming_pstats", frame)
        try:
            self._con.execute("BEGIN")
            for match_id in match_ids:
                self._con.execute("DELETE FROM player_match_stats WHERE match_id = ?", [match_id])
            self._con.execute(
                "INSERT INTO player_match_stats BY NAME SELECT * FROM incoming_pstats"
            )
            self._con.execute("COMMIT")
        except Exception:
            self._con.execute("ROLLBACK")
            raise
        finally:
            self._con.unregister("incoming_pstats")
        return len(stats)

    # --- StatsBomb actions and expected threat -------------------------------

    def load_actions(self, actions: list[Action]) -> int:
        """Load ball-moving actions, replacing each match's set so re-ingest is idempotent."""
        if not actions:
            return 0
        frame = pl.DataFrame([asdict(a) for a in actions])
        match_ids = sorted({a.match_id for a in actions})
        self._con.register("incoming_actions", frame)
        try:
            self._con.execute("BEGIN")
            self._con.execute(
                f"DELETE FROM actions WHERE match_id IN ({','.join('?' * len(match_ids))})",
                match_ids,
            )
            self._con.execute("INSERT INTO actions BY NAME SELECT * FROM incoming_actions")
            self._con.execute("COMMIT")
        except Exception:
            self._con.execute("ROLLBACK")
            raise
        finally:
            self._con.unregister("incoming_actions")
        return len(actions)

    def refresh_xt(self) -> int:
        """Refit the xT grid on every loaded action and rebuild each player's xT per match.

        Returns the number of actions the grid was fit on (0 = nothing loaded, tables
        emptied). Open-play value only: successful passes and carries, set pieces excluded.
        """
        from soccer.models.xthreat import (
            GRID_X,
            GRID_Y,
            KIND_CARRY,
            KIND_PASS,
            KIND_SHOT,
            PITCH_LENGTH,
            PITCH_WIDTH,
            fit_xt,
        )

        arrays = self._con.execute(
            f"SELECT CASE kind WHEN 'pass' THEN {KIND_PASS} WHEN 'carry' THEN {KIND_CARRY} "
            f"ELSE {KIND_SHOT} END AS kind, x0, y0, x1, y1, ok, set_piece FROM actions"
        ).fetchnumpy()
        n = len(arrays["kind"])
        grid: list[float] = []
        if n:
            import numpy as np

            def col(name: str, dtype: type) -> Any:
                return np.asarray(arrays[name], dtype=dtype)

            grid = fit_xt(
                col("kind", np.int64),
                col("x0", np.float64),
                col("y0", np.float64),
                col("x1", np.float64),
                col("y1", np.float64),
                col("ok", np.bool_),
                col("set_piece", np.bool_),
            ).tolist()

        def cell(x: str, y: str) -> str:  # SQL twin of xthreat.cell_index
            return (
                f"LEAST(GREATEST(CAST(FLOOR({x} / {PITCH_LENGTH} * {GRID_X}) AS INTEGER), 0), "
                f"{GRID_X - 1}) * {GRID_Y} + LEAST(GREATEST(CAST(FLOOR({y} / {PITCH_WIDTH} * "
                f"{GRID_Y}) AS INTEGER), 0), {GRID_Y - 1})"
            )

        self._con.execute("BEGIN")
        try:
            self._con.execute("DELETE FROM xt_grid")
            self._con.execute("DELETE FROM player_match_xt")
            if n:
                self._con.executemany(
                    "INSERT INTO xt_grid VALUES (?, ?)", [(i, float(v)) for i, v in enumerate(grid)]
                )
                self._con.execute(
                    f"""
                    INSERT INTO player_match_xt
                    SELECT a.match_id, a.player, SUM(e.xt - s.xt)
                    FROM actions a
                    JOIN xt_grid s ON s.cell = {cell("a.x0", "a.y0")}
                    JOIN xt_grid e ON e.cell = {cell("a.x1", "a.y1")}
                    WHERE a.kind <> 'shot' AND a.ok AND NOT a.set_piece
                    GROUP BY a.match_id, a.player
                    """
                )
            self._con.execute("COMMIT")
        except Exception:
            self._con.execute("ROLLBACK")
            raise
        return n

    def xt_grid(self) -> list[float]:
        """The fitted xT value of every grid cell (x-major), or [] before refresh_xt()."""
        return [r[0] for r in self._con.execute("SELECT xt FROM xt_grid ORDER BY cell").fetchall()]

    def squad_teams(self) -> list[tuple[str, str, str]]:
        """(competition code, club, stored club key) for every club with a loaded squad."""
        rows = self._con.execute(
            "SELECT DISTINCT competition, team, team_norm FROM squads"
        ).fetchall()
        return [(str(c), str(t), str(n)) for c, t, n in rows]

    def event_match_ids(self) -> list[int]:
        """Every StatsBomb match with event stats loaded."""
        rows = self._con.execute(
            "SELECT DISTINCT match_id FROM player_match_stats ORDER BY match_id"
        ).fetchall()
        return [int(r[0]) for r in rows]

    def player_stats_count(self) -> int:
        row = self._con.execute("SELECT COUNT(DISTINCT player) FROM player_match_stats").fetchone()
        assert row is not None
        return int(row[0])

    def player_minutes(self) -> list[tuple[str, int]]:
        """(player, total minutes) for every player -- for name matching in the assistant."""
        return self._con.execute(
            "SELECT player, SUM(minutes) FROM player_match_stats GROUP BY player"
        ).fetchall()

    def player_profiles(
        self,
        *,
        limit: int = 30,
        min_minutes: int = 90,
        order: str = "contributions",
        competition: str | None = None,
        season: str | None = None,
    ) -> list[PlayerProfile]:
        """Full player profiles across loaded matches, ranked by `order`.

        `order` is one of the keys in `_PROFILE_ORDER` (goals, xg, assists, xa,
        contributions, progressive, defensive, ...). `min_minutes` drops cameos;
        `competition`/`season` restrict the pool so percentiles stay era-comparable.
        """
        order_expr = _PROFILE_ORDER.get(order, _PROFILE_ORDER["contributions"])
        select, params = _profile_select(competition, season)
        rows = self._con.execute(
            f"{select} WHERE p.minutes >= ? "
            f"ORDER BY {order_expr} DESC, p.minutes DESC LIMIT ?",  # order_expr is allowlisted
            [*params, min_minutes, limit],
        ).fetchall()
        return [PlayerProfile(*r) for r in rows]

    def player_profile(
        self, player: str, *, competition: str | None = None, season: str | None = None
    ) -> PlayerProfile | None:
        """One player's full profile, or None if they have no event stats loaded."""
        select, params = _profile_select(competition, season)
        rows = self._con.execute(f"{select} WHERE p.player = ?", [*params, player]).fetchall()
        return PlayerProfile(*rows[0]) if rows else None

    def player_match_log(
        self, player: str, *, competition: str | None = None, season: str | None = None
    ) -> list[MatchLogRow]:
        """One player's full stat line per match, most recent first.

        Shooting (goals/xg) comes from a per-match aggregate of the `shots` table (a player
        can take several shots in one match, so it's summed there before joining -- unlike
        `_profile_select`, which sums across ALL matches at once); the rest of the row is the
        matching `player_match_stats` row as-is (already one row per player per match); match
        identity (date/competition/season/opponent/home-away) comes from `match_meta`, kept
        as a LEFT JOIN so a match ingested before metadata existed still shows up, just with
        those fields blank rather than dropping the row.
        """
        conditions = ["p.player = ?"]
        params: list[str] = [player]
        if competition:
            conditions.append("m.competition = ?")
            params.append(competition)
        if season:
            conditions.append("m.season = ?")
            params.append(season)
        rows = self._con.execute(
            f"""
            SELECT p.match_id, m.match_date, m.competition, m.season, p.team,
                   CASE WHEN p.team = m.home_team THEN m.away_team
                        WHEN p.team = m.away_team THEN m.home_team END AS opponent,
                   CASE WHEN p.team = m.home_team THEN true
                        WHEN p.team = m.away_team THEN false END AS is_home,
                   p.minutes, COALESCE(sh.goals, 0), COALESCE(sh.xg, 0.0),
                   p.assists, p.xa, p.key_passes, p.passes, p.passes_completed,
                   p.progressive_passes, p.carries, p.progressive_carries,
                   p.tackles, p.interceptions, p.blocks, p.clearances, p.ball_recoveries,
                   p.pressures, p.fouls, p.fouled, p.yellow_cards, p.red_cards, p.touches
            FROM player_match_stats p
            LEFT JOIN match_meta m ON m.match_id = p.match_id
            LEFT JOIN (
                SELECT match_id, player, SUM(xg) AS xg, SUM(is_goal::INT) AS goals
                FROM shots GROUP BY match_id, player
            ) sh ON sh.match_id = p.match_id AND sh.player = p.player
            WHERE {" AND ".join(conditions)}
            ORDER BY m.match_date DESC NULLS LAST, p.match_id DESC
            """,
            params,
        ).fetchall()
        return [MatchLogRow(*r) for r in rows]

    # --- StatsBomb match metadata ---------------------------------------------

    def load_match_meta(self, metas: list[MatchMeta]) -> int:
        """Upsert match identities so player stats can be filtered by competition."""
        if not metas:
            return 0
        frame = pl.DataFrame([asdict(m) for m in metas])
        self._con.register("incoming_meta", frame)
        try:
            self._con.execute("BEGIN")
            for meta in metas:
                self._con.execute("DELETE FROM match_meta WHERE match_id = ?", [meta.match_id])
            self._con.execute("INSERT INTO match_meta BY NAME SELECT * FROM incoming_meta")
            self._con.execute("COMMIT")
        except Exception:
            self._con.execute("ROLLBACK")
            raise
        finally:
            self._con.unregister("incoming_meta")
        return len(metas)

    def competitions_loaded(self) -> list[tuple[str, int]]:
        """(competition, matches with player stats) for the loaded-competition filter."""
        return self._con.execute(
            "SELECT m.competition, COUNT(DISTINCT p.match_id) "
            "FROM player_match_stats p JOIN match_meta m ON m.match_id = p.match_id "
            "GROUP BY m.competition ORDER BY COUNT(DISTINCT p.match_id) DESC"
        ).fetchall()

    def competition_seasons(self, competition: str) -> list[tuple[str, int]]:
        """(season, match count) for one competition's player-stat matches, newest first."""
        return self._con.execute(
            "SELECT m.season, COUNT(DISTINCT p.match_id) "
            "FROM player_match_stats p JOIN match_meta m ON m.match_id = p.match_id "
            "WHERE m.competition = ? GROUP BY m.season ORDER BY m.season DESC",
            [competition],
        ).fetchall()

    def match_label(self, match_id: int) -> str | None:
        """'Home v Away (competition season)' for a match, if its metadata is loaded."""
        row = self._con.execute(
            "SELECT home_team, away_team, competition, season FROM match_meta WHERE match_id = ?",
            [match_id],
        ).fetchone()
        if not row:
            return None
        return f"{row[0]} v {row[1]} ({row[2]} {row[3]})"

    def load_squads(self, members: list[SquadMember]) -> int:
        """Replace each competition's roster wholesale, so a re-fetch stays current.

        One `competition_teams` call returns a whole league's squads, so the competition is
        the natural reload unit: drop its rows, insert the fresh set. A club that appears in
        several competitions (a league and a cup) keeps a row per competition.
        """
        if not members:
            return 0
        frame = pl.DataFrame([asdict(m) for m in members])
        competitions = {m.competition for m in members}
        self._con.register("incoming_squads", frame)
        try:
            self._con.execute("BEGIN")
            for competition in competitions:
                self._con.execute("DELETE FROM squads WHERE competition = ?", [competition])
            self._con.execute("INSERT INTO squads BY NAME SELECT * FROM incoming_squads")
            self._con.execute("COMMIT")
        except Exception:
            self._con.execute("ROLLBACK")
            raise
        finally:
            self._con.unregister("incoming_squads")
        return len(members)

    def squad_for(self, team_norm: str) -> list[SquadRow]:
        """A club's current roster by normalized name, keepers first then out by line.

        Deduplicates across competitions (a club in both its league and a cup) on player
        name. football-data.org gives specific positions ('Centre-Back', 'Right Winger'),
        so ordering is by keyword bucket, not an exact match.
        """
        rows = self._con.execute(
            "SELECT player, position, nationality, date_of_birth FROM squads WHERE team_norm = ?",
            [team_norm],
        ).fetchall()
        seen: set[str] = set()
        members: list[SquadRow] = []
        for player, position, nationality, dob in rows:
            key = player.casefold()
            if key in seen:
                continue
            seen.add(key)
            members.append(SquadRow(player, position, nationality, dob))
        members.sort(key=lambda m: (_position_rank(m.position), m.player))
        return members

    def squads_fetched(self) -> date | None:
        """When the stored squads were last fetched (the newest competition's fetch date)."""
        row = self._con.execute("SELECT MAX(fetched_at) FROM squads").fetchone()
        return date.fromisoformat(str(row[0])[:10]) if row and row[0] else None

    def squad_count(self) -> int:
        """Distinct players across all loaded squads -- for the doctor/home summary."""
        row = self._con.execute("SELECT COUNT(DISTINCT player_norm) FROM squads").fetchone()
        assert row is not None
        return int(row[0])

    def teams_with_squads(self) -> int:
        """How many clubs have a roster loaded."""
        row = self._con.execute("SELECT COUNT(DISTINCT team_norm) FROM squads").fetchone()
        assert row is not None
        return int(row[0])
