"""Dashboard data preparation -- pure reads, no Streamlit.

Kept free of any UI import so it is unit-testable and so the Streamlit layer stays a
thin render over these models. Everything here is a read over the live database and the
source registry; the dashboard never touches the network (that is `soccer ingest`'s
job). A view that cannot be filled by the data we actually have is simply not produced
-- there is no Player Hub, because nothing ingests player-season data yet.
"""

from __future__ import annotations

import functools
import hashlib
import itertools
import logging
import pickle
import threading
from collections import OrderedDict
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, ParamSpec, TypeVar, cast

from soccer.config import Settings
from soccer.domain.aliases import Alias, AliasStore, DuplicateCandidate, suggest_duplicates
from soccer.domain.availability import AvailabilityAdjustment
from soccer.domain.freshness import LIVE_STALE_AFTER, Freshness, freshness, injuries_as_of
from soccer.domain.ledger import (
    MATCH_WINDOW_DAYS,
    FinalResult,
    ForecastLedger,
    LedgerDB,
    LiveOutcome,
    LiveRecord,
    PublishedForecast,
    RecordOutcome,
    grade,
    safe_record,
)
from soccer.domain.match_state import MatchStateStore, MatchView
from soccer.domain.names import normalize_name
from soccer.models.dixon_coles import DixonColesModel
from soccer.models.elo import EloRating, power_ranking
from soccer.models.evaluation import ForecastReport
from soccer.models.markets import Market, MarketSlate
from soccer.models.poisson import (
    DEFAULT_RHO,
    PoissonModel,
    calibrate_model,
    fit_poisson_shots,
    implied_goal_rates,
    implied_goal_rates_with_total,
)
from soccer.models.season_backtest import SeasonBacktest
from soccer.models.simulation import (
    TeamProjection,
    games_by_team,
    remaining_round_robin,
    season_rating_noise,
    simulate_season,
    standings,
)
from soccer.models.value import ValueReport
from soccer.sources.football_data_co_uk import relegation_places
from soccer.sources.registry import SOURCES, Capability, attributions, sources_for
from soccer.storage.analytics_db import (
    AnalyticsDB,
    MatchLogRow,
    MatchRecord,
    OddsLine,
    OddsRow,
    PlayerProfile,
    PlayerRow,
    ResultRow,
    TableRow,
    TeamForm,
    TeamStreak,
    XgRow,
)
from soccer.storage.live_db import LiveDB

# Past this age, a refresh's "in play" matches can no longer be trusted -- nothing re-polls
# them automatically unless `soccer serve` is running as a background process, which the
# button-driven, no-terminal-needed dashboard does not require. `any_stale` below only flags
# a source that actively failed and fell back to cache; it says nothing about a fetch that
# succeeded but is simply old, which is the common case for a casual, one-off "Refresh".
# 30 minutes: a third of a match. At 120, a snapshot showing games in stoppage time ("90+6")
# still read as live 52 minutes later, long after they had finished.
STALE_LIVE_AGE_MINUTES = int(LIVE_STALE_AFTER.total_seconds() // 60)


@dataclass(frozen=True)
class LiveKpis:
    total: int
    in_play: int
    finished: int
    competitions: int
    sources: int
    last_updated: datetime | None
    any_stale: bool

    @property
    def freshness_label(self) -> str:
        if self.last_updated is None:
            return "never"
        age = datetime.now(UTC) - self.last_updated
        minutes = int(age.total_seconds() // 60)
        if minutes < 1:
            return "just now"
        if minutes < 60:
            return f"{minutes} min ago"
        return f"{minutes // 60}h ago"

    @property
    def is_aging(self) -> bool:
        """Old enough that any "in play" status in this snapshot is more likely stale than
        live. Only meaningful when something IS shown in play -- a purely historical listing
        doesn't change by going untouched."""
        if self.last_updated is None or self.in_play == 0:
            return False
        age_minutes = (datetime.now(UTC) - self.last_updated).total_seconds() / 60
        return age_minutes > STALE_LIVE_AGE_MINUTES


@dataclass(frozen=True)
class LiveSnapshot:
    kpis: LiveKpis
    matches: list[MatchView]
    competition_counts: list[tuple[str, int]]
    """(competition, match count), most matches first -- coverage at a glance."""
    mode: str = "live"
    """'live' when matches are in play, else 'recent' (full-time results, last 7 days)."""


def live_snapshot(
    db: LiveDB, *, in_play_only: bool = False, competition: str | None = None
) -> LiveSnapshot:
    """The live centre: whatever is in play now, or -- if nothing is -- the last week's
    full-time results. Ordered by relevance, not by the oldest kickoff on file."""
    store = MatchStateStore(db)
    live = store.list_current(in_play_only=True, limit=2000)
    if live:
        pool, mode = live, "live"
    else:
        pool, mode = store.recent_finished(days=7, limit=300), "recent"

    kpis = LiveKpis(
        total=len(pool),
        in_play=sum(1 for v in pool if v.status.is_in_play),
        finished=sum(1 for v in pool if v.status.is_concluded),
        competitions=len({v.competition for v in pool}),
        sources=len({v.source for v in pool}),
        last_updated=_last_updated(db),
        any_stale=any(v.is_stale for v in pool),
    )

    counts: dict[str, int] = {}
    for view in pool:
        counts[view.competition] = counts.get(view.competition, 0) + 1
    competition_counts = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))

    shown = pool
    if in_play_only:
        shown = [v for v in shown if v.status.is_in_play]
    if competition:
        shown = [v for v in shown if v.competition == competition]

    return LiveSnapshot(kpis=kpis, matches=shown, competition_counts=competition_counts, mode=mode)


logger = logging.getLogger(__name__)

_P = ParamSpec("_P")
_R = TypeVar("_R")


@functools.cache
def _code_version() -> float:
    """Newest modification time of the package's own source: part of every on-disk cache key,
    so a code change can never be answered from a result computed by older code."""
    root = Path(__file__).resolve().parents[1]
    return max((f.stat().st_mtime for f in root.rglob("*.py")), default=0.0)


def _cached_until_data_changes(
    maxsize: int = 32, *, persist: bool = False
) -> Callable[[Callable[_P, _R]], Callable[_P, _R]]:
    """Memoize an expensive read until any database file it was given changes.

    The pages cache through Streamlit (keyed on the DB's mtime); the assistant calls these
    same functions directly and was recomputing a walk-forward evaluation (~7s) or a Monte
    Carlo season (~2s) on every question. The key adds the mtime of every Path argument,
    so a data refresh invalidates it exactly as it does the pages' caches.

    Concurrent callers of the same key wait for the one computation in flight: the startup
    warm-up thread and the first page visit used to compute the same thing twice, side by
    side, which is how the first Predictions visit took ~30s. `persist=True` also keeps the
    result on disk (`cache/` beside the first database argument), keyed by the same mtimes
    plus the code version, so a restart with unchanged data is a file read, not a recompute.
    """

    def decorate(fn: Callable[_P, _R]) -> Callable[_P, _R]:
        cache: OrderedDict[tuple[Any, ...], _R] = OrderedDict()
        guard = threading.Lock()
        in_flight: dict[tuple[Any, ...], threading.Lock] = {}

        def mtime(p: Path) -> float:
            try:
                return p.stat().st_mtime
            except OSError:
                return 0.0

        def disk_path(key: tuple[Any, ...], paths: list[Path]) -> Path:
            digest = hashlib.sha256(repr((key, _code_version())).encode()).hexdigest()[:24]
            return paths[0].parent / "cache" / f"{fn.__name__}-{digest}.pkl"

        def load(path: Path) -> tuple[bool, Any]:
            try:
                with path.open("rb") as fh:
                    return True, pickle.load(fh)  # our own file, written below
            except (OSError, pickle.UnpicklingError, EOFError, AttributeError, ImportError):
                return False, None

        def save(path: Path, result: Any) -> None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                with tmp.open("wb") as fh:
                    pickle.dump(result, fh)
                tmp.replace(path)
                # keep only the newest few results per function
                old = sorted(path.parent.glob(f"{fn.__name__}-*.pkl"), key=mtime)[:-4]
                for stale in old:
                    stale.unlink(missing_ok=True)
            except (OSError, pickle.PicklingError, TypeError) as exc:
                logger.warning("could not persist %s: %s", fn.__name__, exc)

        def key_of(args: Any, kwargs: Any) -> tuple[tuple[Any, ...], list[Path]]:
            values = [*args, *kwargs.values()]
            paths = [Path(v) for v in values if isinstance(v, Path)]
            stamps = tuple(mtime(v) for v in paths)
            return (tuple(str(a) for a in args), tuple(sorted(kwargs.items())), stamps), paths

        def peek(*args: Any, **kwargs: Any) -> tuple[bool, Any]:
            """(True, result) if already computed -- in memory or on disk -- else (False,
            None). Never computes, so a page can show a slow result only once it is ready."""
            key, paths = key_of(args, kwargs)
            with guard:
                if key in cache:
                    return True, cache[key]
            if persist and paths:
                found, stored = load(disk_path(key, paths))
                if found:
                    with guard:
                        cache[key] = stored
                    return True, stored
            return False, None

        @functools.wraps(fn)
        def wrapper(*args: _P.args, **kwargs: _P.kwargs) -> _R:
            key, paths = key_of(args, kwargs)
            with guard:
                if key in cache:
                    cache.move_to_end(key)
                    return cache[key]
                lock = in_flight.setdefault(key, threading.Lock())
            with lock:  # a second caller waits here for the first one's result
                with guard:
                    if key in cache:
                        return cache[key]
                found, stored = load(disk_path(key, paths)) if persist and paths else (False, None)
                if found:
                    result = cast(_R, stored)
                else:
                    result = fn(*args, **kwargs)
                    if persist and paths:
                        save(disk_path(key, paths), result)
                with guard:
                    cache[key] = result
                    in_flight.pop(key, None)
                    if len(cache) > maxsize:
                        cache.popitem(last=False)
                return result

        wrapper.cache_clear = cache.clear  # type: ignore[attr-defined]
        wrapper.peek = peek  # type: ignore[attr-defined]
        return wrapper

    return decorate


def _last_updated(db: LiveDB) -> datetime | None:
    row = db.connection.execute("SELECT MAX(updated_at) AS t FROM match_state").fetchone()
    return datetime.fromisoformat(row["t"]) if row and row["t"] else None


@dataclass(frozen=True)
class SourceHealth:
    name: str
    enabled: bool
    reason: str | None
    trust: str
    latency_label: str
    is_live: bool
    licence: str
    licence_unresolved: bool


@dataclass(frozen=True)
class CapabilityRow:
    capability: str
    providers: list[str]

    @property
    def available(self) -> bool:
        return bool(self.providers)


@dataclass(frozen=True)
class HealthSnapshot:
    sources: list[SourceHealth]
    coverage: list[CapabilityRow]
    aliases: list[Alias]
    duplicate_suggestions: list[DuplicateCandidate]
    attributions: list[str]


def _latency_label(latency_seconds: int | None) -> tuple[str, bool]:
    """(human label, is_live)."""
    if latency_seconds is None:
        return "static", False
    if latency_seconds <= 120:
        return f"live (~{latency_seconds}s)", True
    if latency_seconds < 86_400:
        return f"delayed (~{latency_seconds // 3600}h)", False
    return f"delayed (~{latency_seconds // 86_400}d)", False


def data_freshness(settings: Settings) -> Freshness:
    """How current the results are and when they were last checked (see domain/freshness)."""
    through, squads, headline = None, None, None
    if settings.analytics_db.exists():
        with AnalyticsDB(settings.analytics_db) as adb:
            through = adb.latest_result_date()
            squads = adb.squads_fetched()
            headline = adb.latest_result_date("E0")
    with LiveDB(settings.live_db) as db:
        return freshness(db, through, squads_as_of=squads, headline_through=headline)


def health_snapshot(settings: Settings, db: LiveDB) -> HealthSnapshot:
    sources: list[SourceHealth] = []
    for source in SOURCES.values():
        enabled = settings.is_enabled(source.id)
        reason = None
        if not enabled:
            reason = "no token" if source.id.value == "football_data_org" else "off by default"
        label, is_live = _latency_label(source.latency_seconds)
        sources.append(
            SourceHealth(
                name=source.name,
                enabled=enabled,
                reason=reason,
                trust=source.trust.value,
                latency_label=label,
                is_live=is_live,
                licence=source.licence,
                licence_unresolved=(
                    "NO EXPLICIT" in source.licence or "UNCONFIRMED" in source.licence
                ),
            )
        )

    coverage = [
        CapabilityRow(
            capability=capability.value,
            providers=[
                s.name
                for s in sources_for(capability, include_disabled=True)
                if settings.is_enabled(s.id)
            ],
        )
        for capability in Capability
    ]

    alias_store = AliasStore(db)
    return HealthSnapshot(
        sources=sources,
        coverage=coverage,
        aliases=alias_store.all(),
        duplicate_suggestions=suggest_duplicates(db, "team"),
        attributions=attributions(),
    )


@dataclass(frozen=True)
class AnalyticsSnapshot:
    season: str
    division: str
    available: list[tuple[str, str, int]]
    """(season, division, match count) pairs loaded, for the selector."""
    table: list[TableRow]
    power: list[EloRating]
    title_odds: list[TeamProjection]
    names: dict[str, str]
    played: int = 0  # matches already banked in the table the title odds start from
    total: int = 0  # matches in the full season


def analytics_available(analytics_db: Path) -> list[tuple[str, str, int]]:
    """What (season, division) data exists, for the dashboard selector. [] if none."""
    if not Path(analytics_db).exists():
        return []
    with AnalyticsDB(analytics_db) as adb:
        return adb.seasons_loaded()


def analytics_snapshot(
    analytics_db: Path, season: str, division: str, *, sims: int = 10_000, seed: int = 1
) -> AnalyticsSnapshot | None:
    """League table, Elo ranking and title odds for one (season, division).

    The title odds are `season_briefing`'s -- the backtested projection from the current
    table that the Season tab and the assistant use -- so the app shows one number per club.
    They used to be a separate replay of the whole season from zero points, which put Arsenal
    on 29% here and 42% on the Season tab at the same moment. Opens its own connection so the
    caller can cache on plain (path, season, division) arguments. None if no results.
    """
    with AnalyticsDB(analytics_db) as adb:
        available = adb.seasons_loaded()
        table = adb.league_table(season, division)
        outcomes = adb.outcomes_for(season, division, league_only=True)

    if not outcomes:
        return None

    names = {o.home_norm: o.home for o in outcomes} | {o.away_norm: o.away for o in outcomes}
    power = power_ranking(outcomes)
    briefing = season_briefing(analytics_db, season, division, n_sims=sims, seed=seed)
    projections = (
        sorted(briefing.projections, key=lambda p: (-p.title_pct, p.avg_position))
        if briefing
        else []
    )

    return AnalyticsSnapshot(
        season=season,
        division=division,
        available=available,
        table=table,
        power=power,
        title_odds=projections,
        names=names,
        played=briefing.played if briefing else 0,
        total=briefing.total if briefing else 0,
    )


@dataclass(frozen=True)
class ShotMapData:
    match_id: int
    label: str
    shots: list[dict[str, Any]]
    """Each: team, player, minute, x, y, xg, outcome, is_goal (StatsBomb 120x80 frame)."""
    team_xg: list[XgRow]
    timeline: list[dict[str, Any]]
    """Cumulative-xG points per team: team, minute, cum_xg, is_goal, player (a step chart)."""


def shot_matches(analytics_db: Path) -> list[tuple[int, str, str, str]]:
    """(match_id, label, competition, season) for matches with StatsBomb shots. [] if none."""
    if not Path(analytics_db).exists():
        return []
    with AnalyticsDB(analytics_db) as adb:
        return [
            (mid, label, comp, season)
            for mid, label, comp, season, _date in adb.shot_matches_indexed()
        ]


def _xg_timeline(shots: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build per-team cumulative-xG points over match minutes, from a match's shots.

    Each team starts at (0, 0) and steps up by a shot's xG at its minute -- the "xG race"
    that shows how a scoreline compares to the balance of chances.
    """
    teams = sorted({s["team"] for s in shots})
    cumulative = dict.fromkeys(teams, 0.0)
    points = [
        {"team": t, "minute": 0, "cum_xg": 0.0, "is_goal": False, "player": ""} for t in teams
    ]
    for shot in sorted(shots, key=lambda s: s["minute"]):
        cumulative[shot["team"]] += shot["xg"]
        points.append(
            {
                "team": shot["team"],
                "minute": shot["minute"],
                "cum_xg": round(cumulative[shot["team"]], 3),
                "is_goal": shot["is_goal"],
                "player": shot["player"],
            }
        )
    return points


def shot_map(analytics_db: Path, match_id: int) -> ShotMapData | None:
    """Shots, per-team xG and the cumulative-xG timeline for one match. None if absent."""
    with AnalyticsDB(analytics_db) as adb:
        shots = adb.shots_for(match_id)
        if not shots:
            return None
        team_xg = adb.team_xg(match_id)
        label = adb.match_label(match_id) or next(
            (lbl for mid, lbl, _c, _s, _d in adb.shot_matches_indexed() if mid == match_id),
            str(match_id),
        )
    return ShotMapData(
        match_id=match_id,
        label=label,
        shots=shots,
        team_xg=team_xg,
        timeline=_xg_timeline(shots),
    )


def forecast_teams(analytics_db: Path, season: str, division: str) -> list[str]:
    """Display names available to forecast in a season/division, for the selectors."""
    if not Path(analytics_db).exists():
        return []
    with AnalyticsDB(analytics_db) as adb:
        outcomes = adb.outcomes_for(season, division)
    names = {o.home for o in outcomes} | {o.away for o in outcomes}
    return sorted(names)


def team_form(analytics_db: Path, season: str, division: str, *, last_n: int = 5) -> list[TeamForm]:
    """Per-team form for a season, hottest first. [] if no results."""
    if not Path(analytics_db).exists():
        return []
    with AnalyticsDB(analytics_db) as adb:
        return adb.team_form(season, division, last_n=last_n)


@dataclass(frozen=True)
class SeasonRecords:
    streaks: list[TeamStreak]  # longest active unbeaten first
    biggest_wins: list[MatchRecord]
    highest_scoring: list[MatchRecord]


def season_records(
    analytics_db: Path, season: str, division: str, *, limit: int = 6
) -> SeasonRecords | None:
    """Active streaks and notable results for a season, or None if it has no results."""
    if not Path(analytics_db).exists():
        return None
    with AnalyticsDB(analytics_db) as adb:
        streaks = adb.team_streaks(season, division)
        if not streaks:
            return None
        return SeasonRecords(
            streaks=streaks,
            biggest_wins=adb.biggest_wins(season, division, limit=limit),
            highest_scoring=adb.highest_scoring(season, division, limit=limit),
        )


@dataclass(frozen=True)
class SeasonBriefing:
    season: str
    division: str
    n_sims: int
    top_n: int
    relegation: int
    projections: list[TeamProjection]  # team = normalized name
    names: dict[str, str]  # normalized -> display name
    played: int = 0  # matches already banked in the table the projection starts from
    total: int = 0  # matches in the full (double round-robin) season


def _attack_defence_goodness(
    model: DixonColesModel | PoissonModel, team: str
) -> tuple[float, float, float]:
    """(attack, defence, goodness) for `team`, in whatever units `model` natively uses.

    The two model types disagree on what a HIGH defence value means: DixonColesModel is
    additive log-space where higher attack and higher defence are both good; PoissonModel
    is a multiplicative ratio where higher attack is good but higher defence means
    leakier (worse). `goodness` normalises that so "sort ascending, take the front" always
    means "weakest team" regardless of which model fit the window.
    """
    if isinstance(model, PoissonModel):
        s = model.strengths[team]
        return s.attack, s.defence, s.attack - s.defence
    return model.strengths[team], model.defence[team], model.strengths[team] + model.defence[team]


def _stabilize_thin_samples(
    model: DixonColesModel | PoissonModel,
    teams: list[str],
    match_counts: dict[str, int],
    priors: dict[str, tuple[float, float]] | None = None,
) -> list[str]:
    """Give every thin-sample team a rating blended toward the league's weakest well-supported
    teams, in place on `model`. Returns the sorted list of teams the fit never saw at all (a
    prior from scratch, not a blend) -- the "newly promoted, no data" case callers report.

    A team with fewer than `SEASON_SIM_MIN_MATCHES` matches in the fitting window gets an
    unregularised fit that is not just noisy: with as few as one or two lopsided results it
    can pin a team's attack/defence at an extreme, degenerate value rather than a real
    estimate -- e.g. a side that has been shut out in both its games so far. Blending that
    raw, unbounded value toward the prior by sample-size weight still lets a fraction of the
    artifact through and can rate the team WORSE than every genuinely weak, well-supported
    side in the league. Clipping the raw fit to the range actually spanned by well-supported
    teams before blending closes that gap.

    `priors` (team -> (attack, defence), in `model`'s units) replaces the weakest-teams prior
    for the clubs it names -- a club relegated into the division is not a weak newcomer
    (`_newcomer_priors`).
    """
    promoted = sorted(t for t in teams if t not in model.strengths)
    thin_sample = sorted(
        t for t in teams if t not in promoted and match_counts.get(t, 0) < SEASON_SIM_MIN_MATCHES
    )
    if not promoted and not thin_sample:
        return promoted

    established = [t for t in model.strengths if match_counts.get(t, 0) >= SEASON_SIM_MIN_MATCHES]
    pool = established or list(model.strengths)
    scores = {t: _attack_defence_goodness(model, t) for t in pool}
    weakest = sorted(pool, key=lambda t: scores[t][2])[:3]
    prior_attack = sum(scores[t][0] for t in weakest) / len(weakest)
    prior_defence = sum(scores[t][1] for t in weakest) / len(weakest)
    lo_a, hi_a = min(scores[t][0] for t in pool), max(scores[t][0] for t in pool)
    lo_d, hi_d = min(scores[t][1] for t in pool), max(scores[t][1] for t in pool)

    priors = priors or {}
    for norm in promoted:
        model.add_team(norm, *priors.get(norm, (prior_attack, prior_defence)))
    for norm in thin_sample:
        weight = match_counts.get(norm, 0) / SEASON_SIM_MIN_MATCHES
        raw_attack, raw_defence, _g = _attack_defence_goodness(model, norm)
        raw_attack = min(max(raw_attack, lo_a), hi_a)
        raw_defence = min(max(raw_defence, lo_d), hi_d)
        team_attack, team_defence = priors.get(norm, (prior_attack, prior_defence))
        model.add_team(
            norm,
            weight * raw_attack + (1 - weight) * team_attack,
            weight * raw_defence + (1 - weight) * team_defence,
        )
    return promoted


def _newcomer_priors(
    adb: AnalyticsDB, division: str, last_season: str, teams: list[str]
) -> dict[str, tuple[float, float]]:
    """Rating priors for the clubs in `teams` that were not in `division` in `last_season`
    but played in the division directly above or below it (DIVISION_LADDERS) that season.

    Each is rated by the same model on that division's recent results, then mapped onto
    this division's scale with NEWCOMER_RATING_MAP -- so a club relegated from the
    Championship starts League One as one of its stronger sides, not as the average of its
    three weakest. Clubs promoted into a top flight, and clubs from outside the loaded
    pyramid, are left out (the caller's weakest-three prior stands). {} for a division not in
    a ladder.
    """
    import math

    ladder = next((lad for lad in DIVISION_LADDERS if division in lad), None)
    if ladder is None:
        return {}
    staying = {o.home_norm for o in adb.outcomes_for(last_season, division)}
    newcomers = {t for t in teams if t not in staying}
    level = ladder.index(division)
    priors: dict[str, tuple[float, float]] = {}
    for direction, other_level in (("down", level - 1), ("up", level + 1)):
        if not newcomers or not 0 <= other_level < len(ladder):
            continue
        if direction == "up" and level == 0:
            continue  # a top flight's promoted sides: the weakest-three prior measured better
        other = ladder[other_level]
        moved = newcomers & {o.home_norm for o in adb.outcomes_for(last_season, other)}
        if not moved:
            continue
        (b_att, c_att), (b_def, c_def) = NEWCOMER_RATING_MAP[direction]
        source = _forecast_fit(
            adb.recent_outcomes_through(other, last_season, n_seasons=FORECAST_SEASONS)
        )
        for t in sorted(moved):
            s = source.strengths.get(t)
            if s is None:
                continue
            # The map was fit on uncalibrated ratings: undo FORECAST_SPREAD, map, redo it.
            log_att, log_def = (math.log(v) / FORECAST_SPREAD for v in (s.attack, s.defence))
            priors[t] = (
                math.exp(FORECAST_SPREAD * (c_att + b_att * log_att)),
                math.exp(FORECAST_SPREAD * (c_def + b_def * log_def)),
            )
        newcomers -= moved
    return priors


def _season_model(
    window: list[ResultRow],
    teams: list[str],
    priors: dict[str, tuple[float, float]] | None = None,
    *,
    preseason: bool = False,
) -> tuple[PoissonModel, list[str]]:
    """The season-projection rating model: the forecast model fit on `window`, with every
    thin-sample or unseen team in `teams` stabilised (`_stabilize_thin_samples`, toward
    `priors` for the clubs it names). Returns (model, the teams the fit never saw -- the
    newcomers). `preseason` (no match of the projected season in `window` yet) fits with the
    slower `SEASON_PRESEASON_DECAY_DAYS`."""
    model = _forecast_fit(
        window,
        half_life_days=SEASON_PRESEASON_DECAY_DAYS if preseason else FORECAST_TIME_DECAY_DAYS,
    )
    match_counts: dict[str, int] = {}
    for o in window:
        match_counts[o.home_norm] = match_counts.get(o.home_norm, 0) + 1
        match_counts[o.away_norm] = match_counts.get(o.away_norm, 0) + 1
    promoted = _stabilize_thin_samples(model, teams, match_counts, priors)
    return model, promoted


def _project_from_table(
    model: PoissonModel,
    teams: list[str],
    played: list[ResultRow],
    *,
    history: Mapping[str, int],
    n_sims: int,
    top_n: int,
    relegation: int,
    seed: int,
) -> tuple[list[TeamProjection], int, int]:
    """Project the final table from the points already banked.

    Only the unplayed fixtures are simulated, with rating noise that fades as the season is
    played and shrinks with each club's `history` (matches behind its rating;
    `season_rating_noise`). Backtested 2026-10-06 (`season_backtest`): replaying the
    whole season from zero -- what the projections did before -- ignores the table and is
    far worse once games are played (E0 halfway: title Brier 0.026 vs 0.015, points RMSE
    8.3 vs 5.7). Returns (projections, matches played, matches in the full season).
    """
    in_league = [o for o in played if o.home_norm in teams and o.away_norm in teams]
    points, goal_diff = standings(in_league)
    remaining, fraction = remaining_round_robin(teams, in_league)
    result = simulate_season(
        model,
        remaining,
        points_start=points,
        goal_diff_start=goal_diff,
        teams=teams,
        n_sims=n_sims,
        top_n=top_n,
        relegation=relegation,
        seed=seed,
        rating_noise={t: season_rating_noise(fraction, history.get(t, 0)) for t in teams},
    )
    total = len(teams) * (len(teams) - 1)
    return result.projections, total - len(remaining), total


@_cached_until_data_changes()
def season_briefing(
    analytics_db: Path,
    season: str,
    division: str,
    *,
    n_sims: int = 10_000,
    top_n: int = 4,
    relegation: int | None = None,
    seed: int = 1,
) -> SeasonBriefing | None:
    """Project `season`'s final table from its current standings, using the recency-weighted model.

    `relegation` defaults to the division's automatic relegation places (`relegation_places`).

    The points already banked stand; only the fixtures not yet played (of the double
    round-robin) are simulated, with the same multi-season rating model the single-match
    forecasts use (`fit_poisson_shots`, see `FORECAST_ALPHA`/`FORECAST_SHRINKAGE`) and rating
    noise that fades as the season is played (`_project_from_table`). A finished season
    therefore comes back as its actual final table. None if the season has no results. A team
    with fewer than `SEASON_SIM_MIN_MATCHES` matches in the fitting window has its rating
    blended toward the league's weakest teams (`_stabilize_thin_samples`).
    """
    with AnalyticsDB(analytics_db) as adb:
        anchor = adb.outcomes_for(season, division, league_only=True)
        window = adb.recent_outcomes_through(division, season, n_seasons=FORECAST_SEASONS)
        names = {o.home_norm: o.home for o in anchor} | {o.away_norm: o.away for o in anchor}
        teams = sorted(names)
        last = previous_season(adb.seasons_loaded(), division, season)
        priors = _newcomer_priors(adb, division, last, teams) if last and anchor else {}
    if not anchor:
        return None
    if relegation is None:
        relegation = relegation_places(division)

    model, _promoted = _season_model(window, teams, priors)
    projections, played, total = _project_from_table(
        model,
        teams,
        anchor,
        history=games_by_team(window),
        n_sims=n_sims,
        top_n=top_n,
        relegation=relegation,
        seed=seed,
    )
    return SeasonBriefing(
        season=season,
        division=division,
        n_sims=n_sims,
        top_n=top_n,
        relegation=relegation,
        projections=projections,
        names=names,
        played=played,
        total=total,
    )


def _next_season_code(code: str) -> str:
    """The season after `code` (European "2526" -> "2627"); unchanged if not that form.

    Only European football-data.co.uk codes encode as consecutive two-digit-year pairs;
    calendar-year codes (Brazil, MLS, ...) pass through unchanged rather than guessed at.
    """
    if len(code) == 4 and code.isdigit():
        first, second = int(code[:2]), int(code[2:])
        if (first + 1) % 100 == second:
            return f"{second % 100:02d}{(second + 1) % 100:02d}"
    return code


# A loaded season whose most recent match is more recent than this is treated as still in
# progress (label it as-is) rather than concluded (advance to the next season code). Chosen
# well inside a normal close-season gap (early June to early August is ~2 months) so it
# can't mistake a fresh new season's first few matches for last season's tail end, or vice
# versa.
IN_PROGRESS_WINDOW_DAYS = 270
# A new season's projection needs its fixtures to name at least this share of the previous
# season's club count; fewer is a partial feed, not a line-up.
NEW_SEASON_MIN_LINEUP = 0.8


@_cached_until_data_changes()
def upcoming_season_briefing(
    live_db: Path,
    analytics_db: Path,
    division: str,
    *,
    n_sims: int = 10_000,
    top_n: int = 4,
    relegation: int | None = None,
    seed: int = 1,
) -> tuple[SeasonBriefing, list[str]] | None:
    """Monte Carlo the UPCOMING season for a division from its real loaded fixtures.

    The team set is the actual new-season line-up -- taken from the loaded fixtures, so it
    includes promoted clubs and drops relegated ones -- rated by the same shots-on-target
    blend the single-match forecasts use (`fit_poisson_shots`, previously a plain goals-only
    Dixon-Coles fit here while match forecasts had already moved on -- unified so a league's
    title odds agree with its match-by-match forecasts) and simulated as a round-robin
    (schedule order doesn't affect a full-season points projection). A club with no recent
    top-flight history is given a 'typical promoted side' prior (the average of the model's
    three weakest teams); a club the fit DID see but on fewer than `SEASON_SIM_MIN_MATCHES`
    matches (any team, not just the newly promoted, early in a season) is blended toward that
    same prior in proportion to how little data it has -- otherwise an unregularised fit
    turns one or two flattering results (e.g. a promoted side's opening upset win) into a
    wildly overconfident title favourite. Once the season is under way (the fixtures' teams
    are the latest loaded season's own, and its most recent match is recent), the points
    already banked stand and only the unplayed fixtures are simulated (`_project_from_table`).
    Returns (SeasonBriefing, promoted_display_names) or None.
    """
    if not Path(live_db).exists():
        return None
    with AnalyticsDB(analytics_db) as adb:
        anchor_season = adb.latest_season(division)
        window = (
            adb.recent_outcomes_through(division, anchor_season, n_seasons=FORECAST_SEASONS)
            if anchor_season
            else []
        )
        anchor_rows = (
            adb.outcomes_for(anchor_season, division, league_only=True) if anchor_season else []
        )
    if not window:
        return None
    assert anchor_season is not None  # window is only non-empty when anchor_season was truthy
    if relegation is None:
        relegation = relegation_places(division)
    model_names = {o.home_norm: o.home for o in window} | {o.away_norm: o.away for o in window}

    comps = {c for c, d in COMPETITION_TO_DIVISION.items() if d == division}
    with LiveDB(live_db) as db:
        fixture_teams = {
            side
            for v in MatchStateStore(db).upcoming(limit=5000)
            if v.competition in comps
            for side in (v.home, v.away)
        }
    if len(fixture_teams) < 4:
        return None

    names: dict[str, str] = {}
    for raw in fixture_teams:
        disp, norm = resolve_canonical_name(raw, model_names)
        names.setdefault(norm, disp)

    # `anchor_season` is "the latest loaded season" -- which used to always mean the last
    # CONCLUDED one, so the projection was safely labelled the season after it. That breaks
    # the instant this season's own results start loading: anchor_season then already IS the
    # season being projected, and blindly advancing it mislabels the projection a full year
    # ahead. Tell the cases apart from the data itself (and recent enough to be in progress):
    # * every club in that season's results still has fixtures (maybe plus clubs yet to
    #   play) -> in progress, roster = both;
    # * the fixtures only cover some of that season's clubs (a partial fixture feed) -> in
    #   progress, roster = the season's own clubs -- simulating just the clubs that happen to
    #   have fixtures once produced a five-team "league" whose top four and bottom three
    #   overlapped (78% top four AND 75% relegated);
    # * clubs have left AND new ones arrived -> the NEXT season, whose table starts empty --
    #   trusted only if the fixtures name close to a full line-up.
    most_recent_match = max(o.match_date for o in window)
    days_since = (datetime.now(UTC).date() - most_recent_match).days
    anchor_names = {o.home_norm: o.home for o in anchor_rows} | {
        o.away_norm: o.away for o in anchor_rows
    }
    anchor_teams, fixture_set = set(anchor_names), set(names)
    recent = days_since <= IN_PROGRESS_WINDOW_DAYS
    still_in_progress = recent and (anchor_teams <= fixture_set or fixture_set <= anchor_teams)
    if still_in_progress:
        names = anchor_names | names
    elif len(fixture_set) < NEW_SEASON_MIN_LINEUP * len(anchor_teams):
        return None  # a partial fixture list is no line-up to project a season from

    teams = sorted(names)
    season_label_code = anchor_season if still_in_progress else _next_season_code(anchor_season)

    # Newcomers are the clubs new since the last COMPLETED season: the anchor itself once it
    # is over, the one before it while it is still being played.
    with AnalyticsDB(analytics_db) as adb:
        last = (
            previous_season(adb.seasons_loaded(), division, anchor_season)
            if still_in_progress
            else anchor_season
        )
        priors = _newcomer_priors(adb, division, last, teams) if last else {}
    model, promoted = _season_model(window, teams, priors, preseason=not still_in_progress)
    projections, played, total = _project_from_table(
        model,
        teams,
        anchor_rows if still_in_progress else [],
        history=games_by_team(window),
        n_sims=n_sims,
        top_n=top_n,
        relegation=relegation,
        seed=seed,
    )
    briefing = SeasonBriefing(
        season=season_label_code,
        division=division,
        n_sims=n_sims,
        top_n=top_n,
        relegation=relegation,
        projections=projections,
        names=names,
        played=played,
        total=total,
    )
    return briefing, [names[n] for n in promoted]


# Recency-aware forecasting: fit on the last few seasons and re-fit as new results land,
# so the model tracks current form instead of one frozen old season. Time-decay was the
# obvious next knob, but a walk-forward backtest measured it DOWN skill monotonically
# (+2.7% none, +2.4% at 140d, +1.6% at 90d on E0) -- on the OLD goals-only Dixon-Coles MLE
# model, before the shots-on-target blend below existed. Deliberately off for that model.
# Kept as a tunable for the Matchup tab's "Dixon-Coles instead" toggle, not a default.
FORECAST_SEASONS = 3
FORECAST_HALF_LIFE_DAYS = 0  # 0 = no time-decay (measured best, DC MLE); see note above
# Shots-on-target blend for the standalone forecast model: pseudo-goals = a*goals + (1-a)*SoT-xG.
# Backtest across the top leagues put the model's log-loss gap to the closing line at roughly
# half the goals-only model's (best around 0.25); matches without shot data fall back to goals.
FORECAST_ALPHA = 0.25
# Pseudo-match shrinkage toward league average, so a side with only a few games (a newly
# promoted team early in the season) is regularised rather than taking an extreme value from
# one result. Measured: k=3 slightly improves overall log loss AND rescues promoted teams'
# early games (E0 that slice 1.33 -> 0.90, near the market's 0.86).
FORECAST_SHRINKAGE = 0.5  # was 3.0 before market-implied ratings; see FORECAST_MARKET_WEIGHT
# Time-decay for the shots-blend model specifically -- NOT the same finding as
# FORECAST_HALF_LIFE_DAYS above (that was the older goals-only DC model). Re-measured after
# the shots blend shipped: walk-forward across 5 leagues, half-life in {90,180,250,365,500}d.
# 4 of 5 leagues improve at a long, gentle decay (E0 -0.81% log loss at 180d, Bundesliga
# -0.22% at 250d, Serie A -0.10% at 500d, Ligue 1 -0.20% at 250d); only La Liga disagrees, and
# by a smaller margin (+0.21% at 250d) than the gains elsewhere. 250 days sits in every
# league's good range. See forecast-model-quality memory for the full sweep.
FORECAST_TIME_DECAY_DAYS = 60  # 250 before market ratings, 120 before opponent adjustment
# Market-implied ratings: each PLAYED match's closing 1X2 is inverted into the market's
# expected goals and used as the rating input (fit_poisson_shots market_weight; never an
# upcoming match's odds). Walk-forward vs the vig-free closing line, refit per matchday,
# 2026-10-05 -- log-loss gap to the market:
#   tuned on E0/SP1/D1/I1/F1 (4 seasons, 5,469 matches):     +0.0249 -> +0.0142
#   untuned E1/SP2/D2/I2/F2/N1/P1/B1/SC0 (10,021 matches):   +0.0194 -> +0.0127
#   untuned BRA/USA/ARG/MEX (6,559 matches):                  +0.0220 -> +0.0164
#   thin-history slice (a team with <6 games; promoted sides): +0.0269 -> +0.0126
# Every one of 18 leagues improved. Settings: weight 1.0, half-life 120d, shrinkage 0.5 --
# shrinkage 0 scored the same overall but worse on the thin slice (+0.0210), and faster
# decay (60d, 30d) was clearly worse. The model still trails the closing line.
# 2026-10-06: where a match carries a closing over/under 2.5 line (European divisions from
# 2019/20), it is inverted jointly with the 1X2, so the implied goal TOTAL comes from the
# totals market instead of the draw price. Walk-forward 2021/22-2026/27, 18 divisions,
# ~33,000 matches: gap +0.0150 -> +0.0146; 15 of 18 improved (G1 -0.0016, P1 -0.0020, E2
# -0.0008), E3 level, F2/I2 +0.0003/+0.0001. App Scorecard: E0 +0.0197 -> +0.0194, SP1 +0.0122
# -> +0.0119, D1 +0.0120 -> +0.0116, I1 +0.0089 -> +0.0083, F1 +0.0145 -> +0.0143. Weighting
# the O/U equation 0.5x-3x changed nothing (the three prices fit near-exactly). Asian handicap
# not added: with 1X2 + O/U both rates are already pinned and AH mostly restates supremacy.
FORECAST_MARKET_WEIGHT = 1.0
# Goal-space recalibration of the fitted model (`calibrate_model`). Walk-forward over 18
# divisions, 2012/13-2026/27 (~95,000 matches), refitting the three numbers pooled on all
# EARLIER seasons before scoring each season: the raw model was underconfident (a "0.64"
# favourite won 0.68), short on home wins (~1.5-2.5 points in every league) and long on draws
# (~1-2 points). Spreading strengths, nudging home advantage and easing the low-score
# correlation together cut the gap to the closing line +0.0134 -> +0.0126; each alone was
# worth ~0.0002. The fitted values barely moved across 15 seasons (spread 1.06-1.10, home
# 0.012-0.025, rho -0.08 to -0.11), so they are fixed here. Fitting them per league scored no
# better than pooled -- league-specific calibration is not worth its extra parameters.
# 2026-11-04: re-fit jointly with FORECAST_OPPONENT_ADJUST below -- spread 1.08 -> 1.14,
# home shift 0.02 -> 0.01, rho unchanged.
FORECAST_SPREAD = 1.14
FORECAST_HOME_SHIFT = 0.01
FORECAST_RHO = -0.09
# Opponent-adjusted ratings (`fit_poisson_shots(opponent_adjust=True)`): each team rated
# against the defences/attacks it actually faced, by iterative proportional fitting, instead
# of by its raw average -- which reads a side that has just played the top three as weak.
# Measured 2026-11-04 with `scripts/forecast_experiment.py`: the same walk-forward as the
# live model (three-season window, refit every matchday), 18 divisions 2012/13-2026/27,
# 94,146 matches. Settings chosen on 2012/13-2020/21 only, then scored on the untouched
# 2021/22-2026/27 holdout (41,664 matches), gap to the vig-free closing line:
#   live model before:                          +0.01322
#   same model, settings re-tuned (1.12, 90d):  +0.01263
#   opponent-adjusted + re-tuned (this):        +0.01115  (-0.00207 +/- 0.00033 per match)
#   thin-history slice (a team with <6 games):  +0.0216 -> +0.0134
# Every season 2012/13-2026/27 improved; 16 of 18 divisions on the holdout. Scotland (SC0,
# +0.0035) is the clear exception and La Liga is level. The adjustment wants faster decay:
# 60d beat 45/75/90/120d, where the plain ratio fit still prefers 90d.
# 2026-11-04, the Scotland exception, investigated: it is outcome noise, not a model fault.
# Scored by KL(closing line || model) -- the gap expected if the closing line were true,
# which ignores which result happened and so has ~1/7 of the log loss's per-division s.e. --
# the adjustment moves EVERY division toward the market on the holdout, SC0 by -0.00162 +/-
# 0.00026 (log loss +0.00347 +/- 0.00198, only 1.75 s.e.; tune seasons level, +0.00002) and
# SP1 by -0.00151 +/- 0.00018. In the SC0 holdout the market itself ran off: favourites priced
# 0.65-0.80 won 77.8% against 73.0% priced. Hypotheses ruled out
# (`scripts/market_inversion_diagnostics.py`, `forecast_experiment.py --divisions SC0`):
#   - the scipy closest-fit fallback in the odds inversion: hit by 0 of 108k played matches in
#     all 18 divisions (an ~85% favourite with a normal draw price solves exactly); SC0's
#     residuals (O/U-overdetermined, mean 0.0056) match E2/E3, which gained most;
#   - extreme favourites: SC0's loss is spread over every price band (fav < 0.50: +0.0044);
#     N1/P1/G1 have as many 80%+ favourites as SC0 and improved most. Only the 0.80+ band
#     drifts from the market in SC0 (KL +0.0007 +/- 0.0007), mixed elsewhere (E0/I1 closer,
#     D1/SP1 further), too small to act on;
#   - the post-split rounds (game 34+): KL improves there too (-0.00126 +/- 0.00057);
#   - 60d half-life too short for a 12-team league: SC0 alone prefers 60-90d on tune seasons,
#     120-250d is clearly worse, and the plain fit beats the adjusted by ~0.004 at every
#     half-life and spread on the SC0 holdout (the same outcome luck).
# `soccer backtest-season` cannot score SC0 (no complete round-robin season, the split).
# Note FORECAST_ALPHA is inert while FORECAST_MARKET_WEIGHT is 1.0: every match with odds
# is rated from its market expected goals alone; the shots blend only covers odds-less rows.
FORECAST_OPPONENT_ADJUST = True
# Rest days / fixture congestion -- measured 2026-11-04, NOT used (null result). Each side's
# days since its previous league match (bucketed <=3, 4-5, 6-7, 8-10, 11-20, first/>20) or its
# league matches in the previous 14 days (0, 1, 2, 3+) as log-multipliers on expected goals,
# fit on 2012/13-2020/21 by Poisson regression offset by the model's own xG, scored on the
# 2021/22-2026/27 holdout (41,664 matches; `scripts/forecast_experiment.py --fit-rest`):
#   rest buckets, fit to goals:          +0.01115 -> +0.01118  (+0.00003 +/- 0.00006)
#   rest buckets, fit to market xG:      +0.01115 -> +0.01120  (+0.00005 +/- 0.00003)
#   14-day count, fit to goals:          +0.01115 -> +0.01116  (+0.00001 +/- 0.00003)
#   14-day count, fit to market xG:      +0.01115 -> +0.01112  (-0.00003 +/- 0.00002)
# The best (14-day, market) improved 9 of 18 divisions -- a coin flip. The market does price
# schedule, but small: vs this model's xG, a side on <=3 days' rest is rated ~1% lower and its
# opponent ~1% higher (+/- 0.2%); a side with no match in 14 days ~0.8% lower. Fit to actual
# goals, every bucket is within 2 s.e. of zero. A 1% xG nudge moves 1X2 by ~0.3 points, below
# what log loss can see. Cup and European ties are not in the history, so the rest of clubs
# in Europe is mismeasured -- the one place a real effect could still hide.
# Pre-season projections (none of the season played yet) keep the slower 120-day decay. With
# 60 days the ratings going into a season are mostly last season's final ~8 games, and
# `soccer backtest-season` (20 seasons each) got worse pre-season in the top flights (E0
# points RMSE 10.85 -> 11.38, SP1 9.21 -> 9.61) while every in-season checkpoint improved
# (E0 25% played 8.62 -> 8.34, F1 7.95 -> 7.62, E2 10.59 -> 10.05). With 120 days pre-season
# matches or beats the old model: E0 10.88, SP1 9.26, D1 9.66, F1 10.37, I1 9.47, E2 14.48.
SEASON_PRESEASON_DECAY_DAYS = 120


def forecast_model_version() -> str:
    """A short, stable id for the live forecast model's configuration -- shown on the pages
    and stored with every forecast-ledger row (cup forecasts use `cup_model_version`).

    Derived from the settings above (not hand-maintained), so any change to them yields a new
    id: a Scorecard result or a forecast can be tied to the exact model that produced it.
    Measured-and-rejected features (Phase C: rest days, gradient-boosted stacking) never
    entered this configuration -- see scripts/experiments/.
    """
    import hashlib

    config = (
        f"shots-poisson|seasons={FORECAST_SEASONS}|alpha={FORECAST_ALPHA}"
        f"|shrink={FORECAST_SHRINKAGE}|decay={FORECAST_TIME_DECAY_DAYS}"
        f"|market={FORECAST_MARKET_WEIGHT}|spread={FORECAST_SPREAD}"
        f"|home_shift={FORECAST_HOME_SHIFT}|rho={FORECAST_RHO}"
        f"|opp_adjust={FORECAST_OPPONENT_ADJUST}|preseason={SEASON_PRESEASON_DECAY_DAYS}"
    )
    return "m-" + hashlib.sha256(config.encode()).hexdigest()[:7]


# Below this many matches in the fitting window, a team's goals-only Dixon-Coles fit (which
# has no shrinkage of its own, unlike the shots blend above) is unreliable -- `simulate_season`
# replays it hundreds of times, so one small-sample outlier compounds into a wildly overstated
# title or relegation probability. Below the threshold the team's rating is blended toward the
# "typical promoted side" prior in proportion to how little data it actually has.
SEASON_SIM_MIN_MATCHES = 5
# Pyramids with more than one division loaded, top first. A club new to a division usually
# came from the one directly above (relegated) or below (promoted) -- `_newcomer_priors`.
DIVISION_LADDERS = (
    ("E0", "E1", "E2", "E3"),
    ("SP1", "SP2"),
    ("D1", "D2"),
    ("I1", "I2"),
    ("F1", "F2"),
)
# A club new to a division is rated from the division it played in last season:
# log(new rating) = c + b * log(old rating), ((b_att, c_att), (b_def, c_def)) per direction.
# Least-squares on every move between adjacent divisions in DIVISION_LADDERS, 1995/96-2026/27
# (690 relegations, 706 promotions): the old rating is the season model's going into the move,
# the new one its single-season fit in the new division. Relegated clubs average attack 1.07,
# defence 0.92 in their new division (above average); the slopes are low (0.14-0.29) -- a
# club's old rating says much less than which way it moved. Before this every newcomer got the
# division's weakest-three prior, so relegated clubs finished far above their pre-season
# projection (actual - projected points: E2 +16.6, SP2 +10.8, E1 +9.8, D2 +8.2, I2 +8.1).
# `soccer backtest-season`, 20 seasons, pre-season skill (points RMSE), before -> after, on
# the recalibrated forecast model (FORECAST_SPREAD): E1 +2.1% (14.8) -> +14.0% (12.8); E2
# -10.2% (16.5) -> +4.9% (14.3); E3 -1.5% (13.9) -> +2.9% (13.6); SP2 -3.8% (13.3) -> +8.2%
# (11.7); D2 -2.1% (11.6) -> +9.8% (10.2); I2 -12.5% (14.8) -> +1.8% (13.2); F2 -1.2% (12.1)
# -> +6.5% (11.2). Before the recalibration the gains were the same within 1pp. Slopes fit on
# 2006+ only, or intercept-only (b=0), score within 0.5pp. From 25% played every newcomer has
# enough matches of its own, so later checkpoints are unchanged.
# Promoted INTO a top flight keeps the weakest-three prior: the "up" map there measured worse
# (pre-recalibration: E0 +39.9% -> +38.8%, RMSE 10.3 -> 10.5; SP1 +41.9% -> +41.4%) -- that
# prior already fits.
# 2026-11-04, re-checked on the opponent-adjusted ratings (`scripts/newcomer_map_experiment.py`):
# refit the same way on the 1,083 moves into 1996/97-2020/21 (source fit at the live 60d
# decay, target an undecayed single-season fit), the map barely moves -- down ((0.147, 0.097),
# (0.276, -0.125)), up ((0.239, -0.168), (0.239, 0.131)); relegated clubs still average attack
# 1.07, defence 0.92. On the 250 later moves its error is no better (down 0.0152 vs 0.0150,
# up 0.0183 vs 0.0173, mean squared log error). `soccer backtest-season`, 20 seasons,
# pre-season skill (points RMSE), live -> refit: E1 +13.4% (12.83) -> +13.4% (12.82); E2
# +4.7% (14.31) -> +4.8% (14.27); E3 -2.1% (13.54) -> -1.7% (13.51); SP2 +7.0% -> +6.9%
# (11.67); D2 +10.0% -> +9.9% (10.16); I2 +3.2% -> +3.1% (13.13); F2 +8.7% -> +8.8% (11.14).
# 2021/22+ seasons alone: 4 better, 3 worse, mean +0.1pp. The 25% checkpoint is identical
# (every newcomer has its own matches by then). Fitting the source at 120d (as pre-season)
# scored the same. Not shipped: within noise. Into a top flight the "up" map still loses to
# the weakest-three prior pre-season: E0 +41.3% -> +40.8%, D1 +39.0% -> +38.4%, I1 +39.3% ->
# +38.0% (RMSE 9.61 -> 9.92), SP1 +43.8% -> +43.4%, F1 +33.1% -> +33.2%; a map fit on
# top-flight promotions only gets level at best (E0 +41.0%, D1 +39.0%, I1 +38.3%).
NEWCOMER_RATING_MAP: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {
    "down": ((0.135, 0.098), (0.255, -0.128)),
    "up": ((0.223, -0.175), (0.291, 0.144)),
}


def _forecast_fit(
    outcomes: Sequence[Any], *, half_life_days: float = FORECAST_TIME_DECAY_DAYS
) -> PoissonModel:
    """The live forecast model: market-implied, opponent-adjusted ratings, then the measured
    goal-space recalibration (`FORECAST_SPREAD`/`FORECAST_HOME_SHIFT`/`FORECAST_RHO`)."""
    return calibrate_model(
        fit_poisson_shots(
            outcomes,
            alpha=FORECAST_ALPHA,
            shrinkage=FORECAST_SHRINKAGE,
            time_decay=_decay(half_life_days),
            market_weight=FORECAST_MARKET_WEIGHT,
            opponent_adjust=FORECAST_OPPONENT_ADJUST,
        ),
        spread=FORECAST_SPREAD,
        home_shift=FORECAST_HOME_SHIFT,
        rho=FORECAST_RHO,
    )


def _decay(half_life_days: float) -> float:
    """xi (per day) for fit_dixon_coles, from a half-life: weight halves every N days."""
    import math

    return math.log(2) / half_life_days if half_life_days > 0 else 0.0


def _expected_for(
    analytics_db: Path,
    season: str,
    division: str,
    home: str,
    away: str,
    *,
    mle: bool = False,
    weighted: bool = True,
) -> tuple[str, str, str, str, float, float, float] | None:
    """Fit the forecast model and return the raw expected goals for a matchup.

    Returns (home_display, away_display, home_norm, away_norm, lam, mu, rho), or None when a
    team is unknown or the league has no history. The single seam every forecast is built on:
    the plain slate and the availability-adjusted slate both start here, so they agree on the
    base numbers and differ only by the team-news nudge.

    `mle=False` (the default) fits the shots-on-target-blended Poisson -- measured
    walk-forward across the top leagues at roughly half the goals-only model's log-loss gap
    to the closing line, so it is the default everywhere the forecast is shown. `mle=True`
    switches to goals-only Dixon-Coles MLE (the dashboard's optional toggle).
    """
    from soccer.models.dixon_coles import fit_dixon_coles

    with AnalyticsDB(analytics_db) as adb:
        if weighted:
            outcomes = adb.recent_outcomes_through(division, season, n_seasons=FORECAST_SEASONS)
        else:
            outcomes = adb.outcomes_for(season, division)
    if not outcomes:
        return None
    names = {o.home_norm: o.home for o in outcomes} | {o.away_norm: o.away for o in outcomes}
    model: DixonColesModel | PoissonModel
    if mle:
        decay = _decay(FORECAST_HALF_LIFE_DAYS) if weighted else 0.0
        model = fit_dixon_coles(outcomes, time_decay=decay)
    else:
        model = _forecast_fit(outcomes)
    hn, an = normalize_name(home), normalize_name(away)
    if hn not in model.strengths or an not in model.strengths:
        return None
    lam, mu = model.expected_goals(hn, an)
    return names.get(hn, home), names.get(an, away), hn, an, lam, mu, model.rho


def forecast_slate(
    analytics_db: Path,
    season: str,
    division: str,
    home: str,
    away: str,
    *,
    mle: bool = False,
    weighted: bool = True,
) -> MarketSlate | None:
    """Full market slate for a matchup, or None if a team is unknown.

    Default fit is the shots-on-target-blended Poisson (steadier than goals-only, ~half the
    log-loss gap to the market). `mle` switches to Dixon-Coles instead. `weighted` fits over
    the last few seasons up to `season` so recent form dominates -- the self-updating fit.
    """
    from soccer.models.markets import compute_markets

    expected = _expected_for(analytics_db, season, division, home, away, mle=mle, weighted=weighted)
    if expected is None:
        return None
    home_disp, away_disp, _hn, _an, lam, mu, rho = expected
    return compute_markets(home_disp, away_disp, lam, mu, rho)


# The player-availability feed (Fantasy Premier League) is Premier League only, so the forecast
# adjustment applies to the English top flight and nothing else. Its division code is "E0".
ADJUSTABLE_DIVISION = "E0"


@dataclass(frozen=True)
class AdjustedForecast:
    """A PL matchup shown two ways: the base model, and the same model nudged for today's team
    news. The per-club adjustments are carried so the UI can show exactly what moved -- and how
    much -- rather than presenting one opaque adjusted number."""

    raw: MarketSlate
    adjusted: MarketSlate
    home_adj: AvailabilityAdjustment
    away_adj: AvailabilityAdjustment
    news_as_of: datetime | None = None
    """When the injury news behind the nudge was fetched -- shown so stale news can't pass
    as today's."""

    @property
    def news_label(self) -> str:
        d = self.news_as_of
        return f"news as of {d.day} {d:%b}" if d else "news date unknown"

    @property
    def is_material(self) -> bool:
        return self.home_adj.is_material or self.away_adj.is_material


def availability_adjusted_slate(
    analytics_db: Path,
    live_db: Path,
    season: str,
    division: str,
    home: str,
    away: str,
    *,
    mle: bool = False,
    weighted: bool = True,
) -> AdjustedForecast | None:
    """The base forecast plus one nudged for current PL team news, or None when it doesn't apply.

    Returns None -- meaning "just use the plain slate" -- when the matchup is not Premier League,
    or when neither club has anyone flagged (the nudge would be a strict no-op, so there is
    nothing to compare). Deliberately single-match only: the season simulation does NOT get this,
    because a player injured today is not injured all season.

    The nudge routes each club's loss to the right side of the ball: a club scores less with its
    own attackers out (attack_factor) and concedes more with the opponent's defenders out
    (the opponent's leak_factor). Same rho, so only the goal expectations move.
    """
    if division != ADJUSTABLE_DIVISION:
        return None
    from soccer.domain.availability import (
        AvailabilityStore,
        team_adjustment,
    )
    from soccer.models.markets import compute_markets

    # Read the (cheap) availability first and bail before fitting when nothing is flagged, so a
    # PL forecast with an empty/disabled feed costs exactly one model fit in the caller, not two.
    home_norm, away_norm = normalize_name(home), normalize_name(away)
    with LiveDB(live_db) as db:
        store = AvailabilityStore(db)
        home_adj = team_adjustment(store.for_team(home_norm))
        away_adj = team_adjustment(store.for_team(away_norm))
        news_as_of = injuries_as_of(db)
    if not (home_adj.is_material or away_adj.is_material):
        return None  # nobody flagged -> identical to the plain forecast; nothing to show

    expected = _expected_for(analytics_db, season, division, home, away, mle=mle, weighted=weighted)
    if expected is None:
        return None
    home_disp, away_disp, _hn, _an, lam, mu, rho = expected

    raw = compute_markets(home_disp, away_disp, lam, mu, rho)
    adj_lam = lam * home_adj.attack_factor * away_adj.leak_factor
    adj_mu = mu * away_adj.attack_factor * home_adj.leak_factor
    adjusted = compute_markets(home_disp, away_disp, adj_lam, adj_mu, rho)
    return AdjustedForecast(
        raw=raw, adjusted=adjusted, home_adj=home_adj, away_adj=away_adj, news_as_of=news_as_of
    )


def format_missing(adj: AvailabilityAdjustment, *, limit: int = 3) -> str:
    """The players driving an adjustment, most important first: 'Saka, Rice (+2 more)'.

    Empty string when nobody is flagged. Shared by the assistant and the dashboard so both
    name the same absences in the same order.
    """
    if not adj.missing:
        return ""
    shown = ", ".join(adj.missing[:limit])
    extra = len(adj.missing) - limit
    return f"{shown} (+{extra} more)" if extra > 0 else shown


# How many matches a rating needs before the forecast calls it well supported. This was the
# rating shrinkage (3) until market-implied ratings cut that to 0.5 -- after which nearly
# every forecast read "High" confidence. Decoupled so the label keeps its meaning: High
# from ~17 matches in the window, Low under ~5 (a promoted side's first weeks).
CONFIDENCE_PSEUDO_GAMES = 3.0


@dataclass(frozen=True)
class TeamFactor:
    name: str
    attack: float  # scoring rate vs league average (1.0 = average, >1 = scores more)
    solidity: float  # 1 / concede-rate vs league (1.0 = average, >1 = concedes fewer)
    games: int  # matches backing the rating in the fitting window
    data_weight: float  # games / (games + CONFIDENCE_PSEUDO_GAMES): data behind the rating


@dataclass(frozen=True)
class ForecastExplanation:
    home: str
    away: str
    home_xg: float
    away_xg: float
    league_home_avg: float
    league_away_avg: float
    home_factor: TeamFactor
    away_factor: TeamFactor
    confidence: str  # High / Moderate / Low, from how much data backs the thinner side
    summary: str  # plain-English "why"


def _pm(multiplier: float) -> str:
    """'35% above' / '8% below' — a strength multiplier as a readable deviation from average."""
    d = multiplier - 1.0
    return f"{abs(d):.0%} {'above' if d >= 0 else 'below'}"


def _explain_summary(hf: TeamFactor, af: TeamFactor, lam: float, mu: float) -> str:
    if abs(lam - mu) < 0.15:
        return (
            f"A close call — {hf.name} ({lam:.1f} xG) and {af.name} ({mu:.1f} xG) project "
            "similarly, so the draw carries real weight."
        )
    fav, dog, fxg, dxg = (hf, af, lam, mu) if lam > mu else (af, hf, mu, lam)
    reasons = []
    if fav.attack - 1 > 0.10:
        reasons.append(f"its attack runs {_pm(fav.attack)} the league rate")
    if dog.solidity < 0.90:
        reasons.append(f"{dog.name} concede about {(1 / dog.solidity - 1):.0%} more than average")
    if not reasons:
        reasons.append("it rates a shade stronger across the board")
    return f"{fav.name} are favoured ({fxg:.1f} vs {dxg:.1f} xG): " + ", and ".join(reasons) + "."


def forecast_explanation(
    analytics_db: Path, season: str, division: str, home: str, away: str
) -> ForecastExplanation | None:
    """Decompose the default matchup forecast into its drivers, honestly. None if unknown.

    Explains the same shots+shrinkage model the live forecast uses: each side's expected
    goals is league-baseline x its own attack x the opponent's leakiness, so the number can
    be attributed to concrete, checkable ratings -- and flagged for how much data backs them.
    """
    from soccer.domain.names import normalize_name

    with AnalyticsDB(analytics_db) as adb:
        outcomes = adb.recent_outcomes_through(division, season, n_seasons=FORECAST_SEASONS)
    if not outcomes:
        return None
    model = _forecast_fit(outcomes)
    hn, an = normalize_name(home), normalize_name(away)
    if hn not in model.strengths or an not in model.strengths:
        return None

    games: dict[str, int] = {}
    names: dict[str, str] = {}
    for o in outcomes:
        for norm, disp in ((o.home_norm, o.home), (o.away_norm, o.away)):
            games[norm] = games.get(norm, 0) + 1
            names[norm] = disp

    def factor(norm: str, fallback: str) -> TeamFactor:
        st = model.strengths[norm]
        g = games.get(norm, 0)
        return TeamFactor(
            name=names.get(norm, fallback),
            attack=st.attack,
            solidity=1.0 / max(st.defence, 0.05),
            games=g,
            data_weight=g / (g + CONFIDENCE_PSEUDO_GAMES) if g else 0.0,
        )

    hf, af = factor(hn, home), factor(an, away)
    lam, mu = model.expected_goals(hn, an)
    weight = min(hf.data_weight, af.data_weight)
    confidence = "High" if weight >= 0.85 else "Low" if weight < 0.6 else "Moderate"
    return ForecastExplanation(
        home=hf.name,
        away=af.name,
        home_xg=lam,
        away_xg=mu,
        league_home_avg=model.home_avg,
        league_away_avg=model.away_avg,
        home_factor=hf,
        away_factor=af,
        confidence=confidence,
        summary=_explain_summary(hf, af, lam, mu),
    )


@dataclass(frozen=True)
class UnderlyingRow:
    team: str
    played: int
    points: int
    xpoints: float  # expected points from shots-on-target chance quality
    goals_for: int
    xgf: float
    goals_against: int
    xga: float

    @property
    def points_diff(self) -> float:
        return self.points - self.xpoints  # >0 overperforming (hot/lucky), <0 unlucky

    @property
    def finishing(self) -> float:
        return self.goals_for - self.xgf  # >0 clinical/hot finishing


def underlying_table(analytics_db: Path, season: str, division: str) -> list[UnderlyingRow] | None:
    """Expected-points table from shots-on-target chance quality, or None without shot data.

    Each match's shots on target become expected goals (via the league's conversion), those
    two expected-goal rates give win/draw/loss probabilities and so expected points per team.
    Comparing to the real table shows who is over- or under-performing their underlying play
    -- the honest read on luck and likely regression, not a betting edge.
    """
    from soccer.models.poisson import DEFAULT_RHO, score_grid

    with AnalyticsDB(analytics_db) as adb:
        rows = adb.outcomes_for(season, division, league_only=True)
    with_shots = [
        r for r in rows if r.home_shots_target is not None and r.away_shots_target is not None
    ]
    tot_goals = sum(r.fthg + r.ftag for r in with_shots)
    # `with_shots` was already filtered to rows with both shots-on-target present, but the
    # comprehension that filtered it doesn't narrow the *stored* elements' attribute types --
    # cast (not int(), which rejects None outright) tells mypy what the filter guarantees.
    tot_sot = sum(
        cast(int, r.home_shots_target) + cast(int, r.away_shots_target) for r in with_shots
    )
    if not tot_sot:
        return None
    conv = tot_goals / tot_sot

    agg: dict[str, dict[str, float]] = {}
    for r in with_shots:
        hxg = cast(int, r.home_shots_target) * conv
        axg = cast(int, r.away_shots_target) * conv
        grid = score_grid(hxg, axg, DEFAULT_RHO)
        p_home = sum(p for (x, y), p in grid.items() if x > y)
        p_draw = sum(p for (x, y), p in grid.items() if x == y)
        home_xp, away_xp = 3 * p_home + p_draw, 3 * (1 - p_home - p_draw) + p_draw
        home_pts = 3 if r.fthg > r.ftag else 1 if r.fthg == r.ftag else 0
        away_pts = 3 if r.ftag > r.fthg else 1 if r.fthg == r.ftag else 0
        for team, gf, ga, pts, xp, xg_for, xg_ag in (
            (r.home, r.fthg, r.ftag, home_pts, home_xp, hxg, axg),
            (r.away, r.ftag, r.fthg, away_pts, away_xp, axg, hxg),
        ):
            d = agg.setdefault(
                team, {"pl": 0, "pts": 0, "xp": 0.0, "gf": 0, "xgf": 0.0, "ga": 0, "xga": 0.0}
            )
            d["pl"] += 1
            d["pts"] += pts
            d["xp"] += xp
            d["gf"] += gf
            d["xgf"] += xg_for
            d["ga"] += ga
            d["xga"] += xg_ag
    if not agg:
        return None
    result = [
        UnderlyingRow(
            team=t,
            played=int(d["pl"]),
            points=int(d["pts"]),
            xpoints=d["xp"],
            goals_for=int(d["gf"]),
            xgf=d["xgf"],
            goals_against=int(d["ga"]),
            xga=d["xga"],
        )
        for t, d in agg.items()
    ]
    return sorted(result, key=lambda r: (r.points, r.goals_for - r.goals_against), reverse=True)


@dataclass(frozen=True)
class TeamDossier:
    team: str
    division: str
    season: str
    position: int
    played: int
    points: int
    won: int
    drawn: int
    lost: int
    goals_for: int
    goals_against: int
    goal_difference: int
    xpoints: float | None
    xgf: float | None
    xga: float | None
    recent_form: str
    recent_ppg: float
    season_ppg: float
    trend: float
    attack: float  # scoring rate vs league average
    solidity: float  # 1 / concede-rate vs league average
    unbeaten: int
    winning: int
    scoring: int
    recent: list[dict[str, Any]]  # last matches, most recent first
    trajectory: list[dict[str, Any]]  # per-matchday cum. points (+ xpoints where shots exist)


def team_dossier(analytics_db: Path, division: str, season: str, team: str) -> TeamDossier | None:
    """One club's full picture for a (division, season): standing, form, underlying, trajectory.

    Consolidates the table, form, streaks, model strengths, expected points and the team's
    own results into a single team-centric view -- everything the other pages hold, gathered
    for one side. None if the team is not in that slice.
    """
    from soccer.domain.names import normalize_name
    from soccer.models.poisson import DEFAULT_RHO, score_grid

    norm = normalize_name(team)
    with AnalyticsDB(analytics_db) as adb:
        table = adb.league_table(season, division)
        row = next((r for r in table if normalize_name(r.team) == norm), None)
        if row is None:
            return None
        forms = adb.team_form(season, division, last_n=5)
        form = next((f for f in forms if f.team == row.team), None)
        streak = next((s for s in adb.team_streaks(season, division) if s.team == row.team), None)
        outcomes = adb.outcomes_for(season, division, league_only=True)
        model = _forecast_fit(outcomes)

    strength = model.strengths.get(norm)
    attack = strength.attack if strength else 1.0
    solidity = 1.0 / max(strength.defence, 0.05) if strength else 1.0

    under = underlying_table(analytics_db, season, division)
    urow = next((u for u in under if normalize_name(u.team) == norm), None) if under else None

    with_shots = [
        o for o in outcomes if o.home_shots_target is not None and o.away_shots_target is not None
    ]
    tot_sot = sum(
        cast(int, o.home_shots_target) + cast(int, o.away_shots_target) for o in with_shots
    )
    conv = (sum(o.fthg + o.ftag for o in with_shots) / tot_sot) if tot_sot else None

    matches = sorted(
        (o for o in outcomes if norm in (o.home_norm, o.away_norm)), key=lambda o: o.match_date
    )
    recent: list[dict[str, Any]] = []
    trajectory: list[dict[str, Any]] = []
    cum_pts, cum_xp = 0, 0.0
    for i, o in enumerate(matches, 1):
        at_home = o.home_norm == norm
        gf, ga = (o.fthg, o.ftag) if at_home else (o.ftag, o.fthg)
        result = "W" if gf > ga else "D" if gf == ga else "L"
        cum_pts += 3 if result == "W" else 1 if result == "D" else 0
        point: dict[str, Any] = {"matchday": i, "points": cum_pts}
        if conv and o.home_shots_target is not None and o.away_shots_target is not None:
            team_sot = o.home_shots_target if at_home else o.away_shots_target
            opp_sot = o.away_shots_target if at_home else o.home_shots_target
            grid = score_grid(team_sot * conv, opp_sot * conv, DEFAULT_RHO)
            p_win = sum(p for (x, y), p in grid.items() if x > y)
            p_draw = sum(p for (x, y), p in grid.items() if x == y)
            cum_xp += 3 * p_win + p_draw
            point["xpoints"] = round(cum_xp, 2)
        trajectory.append(point)
        recent.append(
            {
                "opponent": (o.away if at_home else o.home),
                "venue": "H" if at_home else "A",
                "score": f"{gf}-{ga}",
                "result": result,
            }
        )
    return TeamDossier(
        team=row.team,
        division=division,
        season=season,
        position=row.position,
        played=row.played,
        points=row.points,
        won=row.won,
        drawn=row.drawn,
        lost=row.lost,
        goals_for=row.goals_for,
        goals_against=row.goals_against,
        goal_difference=row.goal_difference,
        xpoints=urow.xpoints if urow else None,
        xgf=urow.xgf if urow else None,
        xga=urow.xga if urow else None,
        recent_form=form.recent_form if form else "",
        recent_ppg=form.recent_ppg if form else 0.0,
        season_ppg=form.ppg if form else 0.0,
        trend=form.trend if form else 0.0,
        attack=attack,
        solidity=solidity,
        unbeaten=streak.unbeaten if streak else 0,
        winning=streak.winning if streak else 0,
        scoring=streak.scoring if streak else 0,
        recent=recent[-6:][::-1],
        trajectory=trajectory,
    )


def previous_season(
    available: list[tuple[str, str, int]], division: str, season: str
) -> str | None:
    """The most recent loaded season for `division` strictly before `season`, or None if
    `season` is already the earliest loaded (or the only one) -- for a "vs last season"
    trajectory overlay (the Team page, and the assistant's team dossier). Chronological, not
    lexical (`season_sort_key`, not string order -- the exact bug class the season-ordering
    fix elsewhere in this codebase was about). `available` is the same (season, division,
    count) shape `AnalyticsDB.seasons_loaded()` returns.
    """
    from soccer.sources.football_data_co_uk import season_sort_key

    cutoff = season_sort_key(season)
    earlier = [s for s, d, _n in available if d == division and season_sort_key(s) < cutoff]
    return max(earlier, key=season_sort_key) if earlier else None


@dataclass(frozen=True)
class LeagueHistory:
    division: str
    seasons: int
    oldest: str
    newest: str
    title_counts: list[tuple[str, int]]  # (team, times finishing top), most first
    record_points: tuple[str, str, int] | None  # (team, season_label, points) -- best campaign
    biggest_wins: list[dict[str, str]]
    highest_scoring: list[dict[str, str]]


def league_history(analytics_db: Path, division: str) -> LeagueHistory | None:
    """All-time leaderboards for a division across every loaded season, or None if empty.

    Tallies table-toppers into a title count, finds the record points campaign, and the
    biggest wins and highest-scoring games in the whole loaded history -- a hall of fame for
    the deep backfill. The current season's leader is provisional (it may not be over).
    """
    from soccer.sources.football_data_co_uk import season_label, season_sort_key

    with AnalyticsDB(analytics_db) as adb:
        seasons = sorted(
            {s for s, d, _n in adb.seasons_loaded() if d == division}, key=season_sort_key
        )
        if not seasons:
            return None
        titles: dict[str, int] = {}
        record: tuple[str, str, int] | None = None
        for s in seasons:
            table = adb.league_table(s, division)
            if not table:
                continue
            champ = table[0]
            titles[champ.team] = titles.get(champ.team, 0) + 1
            if record is None or champ.points > record[2]:
                record = (champ.team, season_label(s), champ.points)
        biggest = adb.notable_matches(division, "ABS(fthg-ftag) DESC, (fthg+ftag) DESC", limit=6)
        scoring = adb.notable_matches(division, "(fthg+ftag) DESC, ABS(fthg-ftag) DESC", limit=6)

    def fmt(rows: list[tuple[str, str, str, int, int]]) -> list[dict[str, str]]:
        return [
            {"Season": season_label(r[0]), "Result": f"{r[1]} {r[3]}-{r[4]} {r[2]}"} for r in rows
        ]

    return LeagueHistory(
        division=division,
        seasons=len(seasons),
        oldest=season_label(seasons[0]),
        newest=season_label(seasons[-1]),
        title_counts=sorted(titles.items(), key=lambda kv: (-kv[1], kv[0])),
        record_points=record,
        biggest_wins=fmt(biggest),
        highest_scoring=fmt(scoring),
    )


@dataclass(frozen=True)
class LeagueProfile:
    division: str
    season: str
    played: int
    goals_per_game: float
    home_win_pct: float
    draw_pct: float
    away_win_pct: float
    over25_pct: float
    btts_pct: float


def league_profile(analytics_db: Path, season: str, division: str) -> LeagueProfile | None:
    """A league season's style-of-play fingerprint from its results, or None if empty.

    Aggregates every result into the rates that characterise a competition -- goals per
    game, the home/draw/away split, and how often games clear 2.5 goals or see both teams
    score -- so two leagues (or a league across seasons) can be compared like for like.
    """
    with AnalyticsDB(analytics_db) as adb:
        rows = adb.outcomes_for(season, division, league_only=True)
    n = len(rows)
    if not n:
        return None
    hw = sum(1 for r in rows if r.fthg > r.ftag)
    dr = sum(1 for r in rows if r.fthg == r.ftag)
    goals = sum(r.fthg + r.ftag for r in rows)
    over = sum(1 for r in rows if r.fthg + r.ftag > 2.5)
    btts = sum(1 for r in rows if r.fthg > 0 and r.ftag > 0)
    return LeagueProfile(
        division=division,
        season=season,
        played=n,
        goals_per_game=goals / n,
        home_win_pct=100.0 * hw / n,
        draw_pct=100.0 * dr / n,
        away_win_pct=100.0 * (n - hw - dr) / n,
        over25_pct=100.0 * over / n,
        btts_pct=100.0 * btts / n,
    )


def market_edge(
    analytics_db: Path, season: str, division: str, *, model: str = "poisson"
) -> ValueReport | None:
    """Closing-line-value backtest for a slice, or None if no odds are loaded.

    Uses the fast ratio-method (poisson) model by default so it can run interactively;
    the CLI `soccer value` offers the slower Dixon-Coles fit. Returns a ValueReport.
    """
    with AnalyticsDB(analytics_db) as adb:
        covered, _ = adb.odds_coverage(season, division)
        if covered == 0:
            return None
        rows = adb.outcomes_with_odds(season, division)
    from soccer.models.value import value_backtest

    try:
        return value_backtest(rows, model=model, min_history=60)
    except ValueError:
        return None


@_cached_until_data_changes()
def season_backtest(
    analytics_db: Path,
    division: str,
    *,
    n_seasons: int = 20,
    checkpoints: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75),
    n_sims: int = 4000,
    score_only: tuple[str, ...] | None = None,
) -> SeasonBacktest | None:
    """Score the season projections on a division's last `n_seasons` completed seasons
    (or just the `score_only` season codes among them).

    Same rating model, thin-sample handling and projection-from-the-table as the Season tab
    (`_season_model` + `season_rating_noise`), refit at each checkpoint on only what had been
    played -- see `backtest_season_projections`. None if no clean season could be scored.
    """
    from soccer.models.season_backtest import backtest_season_projections
    from soccer.sources.football_data_co_uk import season_sort_key

    with AnalyticsDB(analytics_db) as adb:
        codes = sorted(
            {s for s, d, _n in adb.seasons_loaded() if d == division}, key=season_sort_key
        )[-(n_seasons + FORECAST_SEASONS) :]
        seasons = [(code, adb.outcomes_for(code, division)) for code in codes]
        priors = {
            code: _newcomer_priors(adb, division, last, sorted({o.home_norm for o in rows}))
            for (last, _r), (code, rows) in itertools.pairwise(seasons)
        }

    own = {code: set(rows) for code, rows in seasons}

    def fit(window: list[ResultRow], teams: list[str], code: str) -> PoissonModel:
        # the window is the history seasons then the played part of `code`, in that order
        preseason = not window or window[-1] not in own[code]
        return _season_model(window, teams, priors.get(code), preseason=preseason)[0]

    return backtest_season_projections(
        seasons,
        fit,
        checkpoints=checkpoints,
        history_seasons=FORECAST_SEASONS - 1,
        n_sims=n_sims,
        relegation=relegation_places(division),
        score_only=score_only,
    )


_scorecards_running: set[tuple[str, str, int]] = set()
_scorecards_lock = threading.Lock()


def forecast_report_if_ready(
    analytics_db: Path, division: str, *, n_seasons: int = 6
) -> tuple[bool, ForecastReport | None]:
    """The scorecard if it is already computed; otherwise start computing it in the
    background and return (False, None) at once.

    The walk-forward refits the model before every match (~18s for six Premier League
    seasons), and Streamlit runs every tab's body on every visit -- so a blocking scorecard
    made the whole Predictions page wait for it, even for someone who only wanted the
    fixtures. The page now shows it once ready.
    """
    ready, report = forecast_report.peek(analytics_db, division, n_seasons=n_seasons)  # type: ignore[attr-defined]
    if ready:
        return True, report
    job = (str(analytics_db), division, n_seasons)
    with _scorecards_lock:
        if job in _scorecards_running:
            return False, None
        _scorecards_running.add(job)

    def run() -> None:
        try:
            forecast_report(analytics_db, division, n_seasons=n_seasons)
        except Exception:  # shown as "not ready"; the next visit retries
            logger.exception("scorecard for %s failed", division)
        finally:
            with _scorecards_lock:
                _scorecards_running.discard(job)

    threading.Thread(target=run, name=f"scorecard-{division}", daemon=True).start()
    return False, None


@_cached_until_data_changes(persist=True)
def forecast_report(
    analytics_db: Path, division: str, *, n_seasons: int = 6, model: str = "shots"
) -> ForecastReport | None:
    """Model-vs-market-vs-blend scorecard for a division's recent odds-bearing seasons.

    The honest measurement instrument: walk-forward scores the model, the vig-free closing
    line, and their log-opinion blend on log loss / RPS / Brier, plus a blend-weight curve
    (its optimum near 0 means the market dominates), calibration, and the biggest
    model-vs-market disagreements. Returns a ForecastReport, or None if no odds are loaded.
    """
    from soccer.models.evaluation import evaluate_forecasts
    from soccer.sources.football_data_co_uk import season_sort_key

    with AnalyticsDB(analytics_db) as adb:
        seasons = sorted(
            {s for s, d, _n in adb.seasons_loaded() if d == division},
            key=season_sort_key,
            reverse=True,
        )[:n_seasons]
        rows = [r for s in seasons for r in adb.outcomes_with_odds(s, division)]
    if not rows:
        return None
    return evaluate_forecasts(
        rows,
        model=model,
        alpha=FORECAST_ALPHA,
        shrinkage=FORECAST_SHRINKAGE,
        time_decay=_decay(FORECAST_TIME_DECAY_DAYS),
        market_weight=FORECAST_MARKET_WEIGHT,
        opponent_adjust=FORECAST_OPPONENT_ADJUST,
        calibration={
            "spread": FORECAST_SPREAD,
            "home_shift": FORECAST_HOME_SHIFT,
            "rho": FORECAST_RHO,
        },
        min_history=60,
    )


def player_board(
    analytics_db: Path, *, top: int = 25, min_shots: int = 3, order: str = "xg"
) -> list[PlayerRow]:
    """Player leaderboard from ingested shots. [] if none."""
    if not Path(analytics_db).exists():
        return []
    with AnalyticsDB(analytics_db) as adb:
        if adb.player_count() == 0:
            return []
        return adb.player_leaderboard(limit=top, min_shots=min_shots, order=order)


def player_profiles(
    analytics_db: Path,
    *,
    top: int = 30,
    min_minutes: int = 180,
    order: str = "contributions",
    competition: str | None = None,
    season: str | None = None,
) -> list[PlayerProfile]:
    """Full player profiles from ingested events. [] if none loaded."""
    if not Path(analytics_db).exists():
        return []
    with AnalyticsDB(analytics_db) as adb:
        if adb.player_stats_count() == 0:
            return []
        return adb.player_profiles(
            limit=top,
            min_minutes=min_minutes,
            order=order,
            competition=competition,
            season=season,
        )


def player_profile(
    analytics_db: Path, player: str, *, competition: str | None = None, season: str | None = None
) -> PlayerProfile | None:
    """One player's full profile, or None."""
    if not Path(analytics_db).exists():
        return None
    with AnalyticsDB(analytics_db) as adb:
        return adb.player_profile(player, competition=competition, season=season)


def player_match_log(
    analytics_db: Path, player: str, *, competition: str | None = None, season: str | None = None
) -> list[MatchLogRow]:
    """A player's full stat line per match, most recent first. [] if none loaded."""
    if not Path(analytics_db).exists():
        return []
    with AnalyticsDB(analytics_db) as adb:
        return adb.player_match_log(player, competition=competition, season=season)


def player_competitions(analytics_db: Path) -> list[tuple[str, int]]:
    """(competition, match count) for competitions with player stats. [] if none."""
    if not Path(analytics_db).exists():
        return []
    with AnalyticsDB(analytics_db) as adb:
        return adb.competitions_loaded()


def player_seasons(analytics_db: Path, competition: str) -> list[tuple[str, int]]:
    """(season, match count) within one competition, newest first. [] if none."""
    if not Path(analytics_db).exists():
        return []
    with AnalyticsDB(analytics_db) as adb:
        return adb.competition_seasons(competition)


def has_player_events(analytics_db: Path) -> bool:
    """Whether any full-event player stats are loaded -- gates the rich Players view."""
    if not Path(analytics_db).exists():
        return False
    with AnalyticsDB(analytics_db) as adb:
        return adb.player_stats_count() > 0


@dataclass(frozen=True)
class MetricPercentile:
    category: str
    label: str
    value: float
    """Per-90 value (or a raw ratio like pass %), as displayed."""
    percentile: float  # 0..100 within the qualifying pool


# The scouting fingerprint: metrics grouped by phase of play, each a per-90 rate unless
# flagged otherwise. (category, label, attribute, is_per90).
_PERCENTILE_METRICS = [
    ("Attacking", "Non-pen xG", "npxg", True),
    ("Attacking", "Goals", "goals", True),
    ("Attacking", "Shots", "shots", True),
    ("Attacking", "xA", "xa", True),
    ("Attacking", "Key passes", "key_passes", True),
    ("Possession", "Passes", "passes", True),
    ("Possession", "Pass %", "pass_pct", False),
    ("Possession", "Prog. passes", "progressive_passes", True),
    ("Possession", "Prog. carries", "progressive_carries", True),
    ("Possession", "Dribbles", "dribbles_completed", True),
    # Open-play expected threat added by passes and carries -- see models/xthreat.py for why
    # it earns a place: as repeatable as progressive passes, barely correlated with them,
    # and the best of these at predicting a team's future goals.
    ("Possession", "Threat added (xT)", "xt", True),
    ("Defending", "Tackles", "tackles", True),
    ("Defending", "Interceptions", "interceptions", True),
    ("Defending", "Blocks", "blocks", True),
    ("Defending", "Clearances", "clearances", True),
    ("Defending", "Recoveries", "ball_recoveries", True),
    ("Defending", "Pressures", "pressures", True),
]


def player_percentiles(
    analytics_db: Path,
    player: str,
    *,
    min_minutes: int = 200,
    competition: str | None = None,
    season: str | None = None,
) -> list[MetricPercentile]:
    """A player's per-90 rates and their percentile rank within the qualifying pool.

    The FBref-style scouting fingerprint: for each metric, what fraction of players
    (with at least `min_minutes`) this player is at or above. [] if the player is not in
    the pool. `competition`/`season` keep the comparison within one league season, where
    percentiles are far more meaningful than across a mix of tournaments and eras.
    """
    profiles = player_profiles(
        analytics_db,
        top=100_000,
        min_minutes=min_minutes,
        order="minutes",
        competition=competition,
        season=season,
    )
    target = next((p for p in profiles if p.player == player), None)
    if target is None or not profiles:
        return []

    def value_of(profile: PlayerProfile, attr: str, is_per90: bool) -> float:
        raw = getattr(profile, attr)
        return float(profile.per90(raw)) if is_per90 else float(raw)

    out: list[MetricPercentile] = []
    for category, label, attr, is_per90 in _PERCENTILE_METRICS:
        target_value = value_of(target, attr, is_per90)
        pool = [value_of(p, attr, is_per90) for p in profiles]
        pct = 100.0 * sum(1 for v in pool if v <= target_value) / len(pool)
        out.append(MetricPercentile(category, label, round(target_value, 2), round(pct)))
    return out


@dataclass(frozen=True)
class SimilarPlayer:
    player: str
    team: str
    position: str | None
    distance: float
    """Euclidean distance between the two players' standardized per-90 profiles. Lower is
    more similar; 0 would be an identical profile."""
    similarity: float
    """A friendlier 0-100 score derived from `distance` (100 = identical). Not a
    probability or a percentage of anything -- just `distance` inverted and rescaled so a
    UI can show a single number without explaining a raw distance."""


def player_similarity(
    analytics_db: Path,
    player: str,
    *,
    min_minutes: int = 450,
    competition: str | None = None,
    season: str | None = None,
    limit: int = 10,
) -> list[SimilarPlayer]:
    """The `limit` players whose per-90 statistical profile is closest to `player`'s.

    Reuses the exact metric set `_PERCENTILE_METRICS` already uses for the scouting
    percentile fingerprint, so "similar players" and "percentile rank" describe playing
    style the same way rather than inventing a second notion of it. Each metric is
    z-scored across the qualifying pool first (so a raw-count metric like passes doesn't
    swamp a rate like pass %, which live on very different scales), then similarity is
    plain Euclidean distance in that standardized space -- a dependency-free nearest-
    neighbour search; the pool here (a few hundred players at most) is far too small to
    need a real ML library for one distance computation. `min_minutes` defaults higher
    than `player_percentiles`' (450 vs 200) because a THIN sample's per-90 rates are
    noisy enough to produce spurious "closest matches" -- style similarity needs more
    signal than a single percentile bar does. [] if the player isn't in the qualifying pool.
    """
    profiles = player_profiles(
        analytics_db,
        top=100_000,
        min_minutes=min_minutes,
        order="minutes",
        competition=competition,
        season=season,
    )
    target = next((p for p in profiles if p.player == player), None)
    if target is None or len(profiles) < 2:
        return []

    def value_of(profile: PlayerProfile, attr: str, is_per90: bool) -> float:
        raw = getattr(profile, attr)
        return float(profile.per90(raw)) if is_per90 else float(raw)

    vectors = {
        p.player: [value_of(p, attr, is_per90) for _, _, attr, is_per90 in _PERCENTILE_METRICS]
        for p in profiles
    }
    n = len(_PERCENTILE_METRICS)
    pool_size = len(vectors)
    means = [sum(v[i] for v in vectors.values()) / pool_size for i in range(n)]
    variances = [
        sum((v[i] - means[i]) ** 2 for v in vectors.values()) / pool_size for i in range(n)
    ]
    # A metric with zero spread across this pool (everyone tied) contributes nothing to
    # distance rather than dividing by zero.
    stdevs = [v**0.5 or 1.0 for v in variances]

    def standardize(vector: list[float]) -> list[float]:
        return [(vector[i] - means[i]) / stdevs[i] for i in range(n)]

    target_z = standardize(vectors[player])
    by_player = {p.player: p for p in profiles}
    ranked = []
    for name, raw_vector in vectors.items():
        if name == player:
            continue
        z = standardize(raw_vector)
        distance = sum((a - b) ** 2 for a, b in zip(target_z, z, strict=True)) ** 0.5
        ranked.append((distance, by_player[name]))
    ranked.sort(key=lambda dp: dp[0])
    return [
        SimilarPlayer(
            player=p.player,
            team=p.team,
            position=p.position,
            distance=round(d, 3),
            similarity=round(100.0 / (1.0 + d), 1),
        )
        for d, p in ranked[:limit]
    ]


# football-data.org competition names -> football-data.co.uk division codes, for
# forecasting upcoming fixtures with the model fitted on that league's history.
COMPETITION_TO_DIVISION = {
    "Premier League": "E0",
    "Championship": "E1",
    "Primera Division": "SP1",
    "La Liga": "SP1",
    "Serie A": "I1",
    "Bundesliga": "D1",
    "Ligue 1": "F1",
    "Eredivisie": "N1",
    "Primeira Liga": "P1",
    "Campeonato Brasileiro Série A": "BRA",
    "Campeonato Brasileiro Serie A": "BRA",
}

# Every live-store competition whose results we keep, -> its results division: the leagues
# above plus the cup stored under "UCL". For freshness checks only -- forecasting must not
# treat the cup as a league (fixture_forecasts has its own cup path).
RESULTS_COMPETITIONS = {**COMPETITION_TO_DIVISION, "UEFA Champions League": "UCL"}

# football-data.org (verbose) fixture names -> football-data.co.uk (terse) model names,
# for the handful of clubs whose short names are not a token-subset of the verbose ones
# ("Athletic Club" vs "Ath Bilbao"). Keyed and valued by normalized name; only entries
# that hit a real team in the loaded model actually apply, so a stale one is inert.
_FDCOUK_ALIASES_RAW = {
    # Cup-tie clubs whose names normalization mangles ("ø" is dropped, so "FC København"
    # becomes "k benhavn") or that differ outright from the domestic file's spelling.
    "FC København": "FC Copenhagen",
    "FK Bodø/Glimt": "Bodo/Glimt",
    "FC Red Bull Salzburg": "Salzburg",
    "SK Sturm Graz": "Sturm Graz",
    # Spain (SP1)
    "Athletic Club": "Ath Bilbao",
    "Club Atlético de Madrid": "Ath Madrid",
    "Atlético de Madrid": "Ath Madrid",
    "RCD Espanyol de Barcelona": "Espanol",
    "RCD Espanyol": "Espanol",
    # "Racing" alone is ambiguous across leagues (e.g. Argentina's Racing Club).
    "Real Racing Club de Santander": "Santander",
    "Racing Santander": "Santander",
    # Portugal (P1)
    "Sporting Clube de Portugal": "Sp Lisbon",
    "Sporting CP": "Sp Lisbon",
    "Sporting Clube de Braga": "Sp Braga",
    "SC Braga": "Sp Braga",
    "Vitória SC": "Guimaraes",
    # Netherlands (N1)
    "Fortuna Sittard": "For Sittard",
    "NEC": "Nijmegen",
    "NEC Nijmegen": "Nijmegen",
    # England (E1, Championship)
    "Queens Park Rangers FC": "QPR",
    "West Bromwich Albion FC": "West Brom",
    # Brazil (BRA) -- verbose club prefixes the short file drops
    "CA Mineiro": "Atletico-MG",
    "Clube Atlético Mineiro": "Atletico-MG",
    "CA Paranaense": "Athletico-PR",
    "Botafogo FR": "Botafogo RJ",
    "CR Flamengo": "Flamengo RJ",
    # UEFA cup participants whose football-data.org name isn't a token-subset of the terse
    # domestic one (or which a subset would mis-match). Bridges Champions League results to
    # each club's league so head-to-head and records line up across the two sources.
    "FC Bayern München": "Bayern Munich",
    "FC Internazionale Milano": "Inter",
    "Manchester City FC": "Man City",
    "Manchester United FC": "Man United",
    "Eintracht Frankfurt": "Ein Frankfurt",
    "Racing Club de Lens": "Lens",
    "Stade Brestois 29": "Brest",
    "Royale Union Saint-Gilloise": "St. Gilloise",
    "Paris Saint-Germain FC": "Paris SG",  # else a token-subset grabs the new "Paris FC"
    # Established clubs whose football-data.org name isn't a token-subset of the terse
    # football-data.co.uk one, so a season projection wouldn't recognise them.
    "Nottingham Forest": "Nott'm Forest",
    "Nottingham Forest FC": "Nott'm Forest",
    "Wolverhampton Wanderers FC": "Wolves",
    "Borussia Mönchengladbach": "M'gladbach",
    "Hamburger SV": "Hamburg",
    "Olympique Lyonnais": "Lyon",
    "Stade Rennais FC 1901": "Rennes",
    # Fantasy Premier League spells two clubs shorter than football-data.co.uk does, and a
    # token-subset can't bridge them ("utd" != "united", "spurs" shares no word with
    # "tottenham"). Curated so FPL availability joins onto the loaded Premier League names.
    "Man Utd": "Man United",
    "Spurs": "Tottenham",
}
FDCOUK_ALIASES: dict[str, str] = {normalize_name(k): v for k, v in _FDCOUK_ALIASES_RAW.items()}


def match_team(name: str, candidates: Collection[str]) -> str | None:
    """The one cross-source name matcher: a source team name -> a normalized candidate, or None.

    Every bridge between sources (fixtures -> league models, cup ties -> club ratings, squads
    and injuries -> results) goes through here, in this order:
    1. the curated FDCOUK_ALIASES -- a deliberate human decision, so it wins, but only when
       its target is among `candidates` (a stale or other-league entry is inert);
    2. an exact normalized match;
    3. a UNIQUE token-subset ("Borussia Dortmund" -> "Dortmund"); ambiguous -> no match.
    Callers should pass ONE league's names whenever the competition is known: across every
    league at once, Portugal's "Vitória SC" exact-matched Brazil's "Vitoria" before the
    alias to Guimaraes was ever consulted. `soccer audit-names` reports what this resolves.
    """
    n = normalize_name(name)
    aliased = FDCOUK_ALIASES.get(n)
    if aliased and normalize_name(aliased) in candidates:
        return normalize_name(aliased)
    if n in candidates:
        return n
    tokens = set(n.split())
    subset = [c for c in candidates if set(c.split()) < tokens or tokens < set(c.split())]
    return subset[0] if len(subset) == 1 else None


def resolve_canonical_name(name: str, registry: dict[str, str]) -> tuple[str, str]:
    """Map a source team name to a loaded team's (display, norm), for cross-source bridging.

    `registry` is {norm: display} of the canonical (football-data.co.uk) names to bridge to
    -- one league's where the competition is known (see `match_team`). Falls back to the
    source name when nothing matches, so a club from an unloaded league keeps its own name.
    """
    matched = match_team(name, registry)
    if matched is not None:
        return registry[matched], matched
    return name, normalize_name(name)


@dataclass(frozen=True)
class NameLink:
    """How well one cross-source bridge resolves club names (see `name_audit`)."""

    link: str  # e.g. "Fixtures → Premier League model"
    total: int  # distinct source names
    resolved: int
    unresolved: list[str]
    collisions: dict[str, list[str]]  # loaded club -> the several source names matched to it
    expected_complete: bool  # a domestic league: every club should resolve
    """False for cups, whose clubs can come from leagues that are not loaded at all."""

    @property
    def healthy(self) -> bool:
        return not self.collisions and (not self.expected_complete or not self.unresolved)


def name_audit(live_db: Path, analytics_db: Path) -> list[NameLink]:
    """Every cross-source name bridge, measured: coverage, misses and collisions.

    Sources share no ids, so clubs are joined by name (`match_team`). Coverage alone can't
    catch the worst failure -- two different clubs matched to one -- so collisions are
    reported too, and a domestic league is only healthy when every club resolves. Cup
    clubs from unloaded leagues are listed but expected. Also checks the curated aliases.
    """
    from soccer.dashboard.actions import SQUAD_DIVISIONS, _canonical_registry
    from soccer.sources.football_data_co_uk import CUP_DIVISIONS

    if not Path(analytics_db).exists():
        return []
    with AnalyticsDB(analytics_db) as adb:
        divisions = {d for _s, d, _n in adb.seasons_loaded() if d not in CUP_DIVISIONS}
        registries = {d: _canonical_registry(adb, d) for d in divisions}
        squads = adb.squad_teams()
        ratings = _club_ratings(adb)

    def audit(link: str, names: set[str], candidates: Collection[str], complete: bool) -> NameLink:
        hits: dict[str, list[str]] = {}
        missing = []
        for name in sorted(names):
            matched = match_team(name, candidates)
            if matched is None:
                missing.append(name)
            else:
                hits.setdefault(matched, []).append(name)
        return NameLink(
            link=link,
            total=len(names),
            resolved=len(names) - len(missing),
            unresolved=missing,
            collisions={k: v for k, v in hits.items() if len(v) > 1},
            expected_complete=complete,
        )

    links: list[NameLink] = []
    fixtures: dict[str, set[str]] = {}
    if Path(live_db).exists():
        with LiveDB(live_db) as db:
            for v in MatchStateStore(db).upcoming(limit=10_000):
                fixtures.setdefault(v.competition, set()).update((v.home, v.away))
    for competition, names in sorted(fixtures.items()):
        division = COMPETITION_TO_DIVISION.get(competition)
        if division in registries:
            links.append(
                audit(f"Fixtures → {competition} model", names, registries[division], True)
            )
        elif "champions league" in competition.lower():
            links.append(audit(f"Fixtures → {competition} ratings", names, ratings, False))
    # Squads are stored already bridged, so check the STORED key against that league's clubs
    # -- re-resolving the stored name would let an alias mask a club filed under the wrong key.
    by_competition: dict[str, dict[str, str]] = {}
    for competition, team, norm in squads:
        by_competition.setdefault(competition, {})[team] = norm
    for code, stored in sorted(by_competition.items()):
        division = SQUAD_DIVISIONS.get(code)
        if division not in registries:
            continue
        clubs: dict[str, list[str]] = {}
        for team, norm in stored.items():
            clubs.setdefault(norm, []).append(team)
        missing = sorted(t for t, n in stored.items() if n not in registries[division])
        links.append(
            NameLink(
                link=f"Squads ({code}) → results",
                total=len(stored),
                resolved=len(stored) - len(missing),
                unresolved=missing,
                collisions={k: v for k, v in clubs.items() if len(v) > 1},
                expected_complete=True,
            )
        )
    if Path(live_db).exists() and "E0" in registries:
        with LiveDB(live_db) as db:
            teams = {r[0] for r in db.connection.execute("SELECT team FROM player_availability")}
        if teams:
            links.append(audit("Injuries (FPL) → Premier League", teams, registries["E0"], True))
    return links


def alias_audit(analytics_db: Path) -> tuple[list[str], list[str]]:
    """(stale aliases, shadowing aliases) among the curated FDCOUK_ALIASES.

    Stale: the target names no loaded club (harmless -- inert -- but worth pruning, or a
    sign a league's spelling changed). Shadowing: the alias's own source name is itself a
    loaded club in the same league as its target, so it would redirect a real club.
    """
    from soccer.dashboard.actions import _canonical_registry
    from soccer.sources.football_data_co_uk import CUP_DIVISIONS

    with AnalyticsDB(analytics_db) as adb:
        divisions = {d for _s, d, _n in adb.seasons_loaded() if d not in CUP_DIVISIONS}
        registries = {d: _canonical_registry(adb, d) for d in divisions}
    stale, shadowing = [], []
    for source, target in sorted(_FDCOUK_ALIASES_RAW.items()):
        target_norm, source_norm = normalize_name(target), normalize_name(source)
        homes = [d for d, reg in registries.items() if target_norm in reg]
        if not homes:
            stale.append(f"{source} → {target}")
        elif any(source_norm in registries[d] and source_norm != target_norm for d in homes):
            shadowing.append(f"{source} → {target}")
    return stale, shadowing


BOOK_NAMES = {"PS": "Pinnacle", "Avg": "market average", "B365": "Bet365"}


@dataclass(frozen=True)
class MarketLine:
    """A bookmaker's current pre-match line for an upcoming match, as probabilities."""

    match_date: date
    book: str  # display name: "Pinnacle", "market average", "Bet365"
    probs: tuple[float, float, float]  # vig-free home / draw / away
    margin: float  # the book's overround on this line
    over25: float | None  # vig-free P(over 2.5 goals), when the line has a total
    observed_at: datetime
    opened: tuple[float, float, float]  # vig-free at the first observation
    opened_at: datetime
    observations: int

    @property
    def moved(self) -> bool:
        return self.observations > 1 and self.opened != self.probs


def _market_line(o: OddsLine) -> MarketLine:
    from soccer.market.implied import implied_probabilities, overround

    over = None
    if o.over25_odds and o.under25_odds:
        raw_o, raw_u = 1 / o.over25_odds, 1 / o.under25_odds
        over = raw_o / (raw_o + raw_u)
    return MarketLine(
        match_date=o.match_date,
        book=BOOK_NAMES.get(o.book, o.book),
        probs=implied_probabilities(o.home_odds, o.draw_odds, o.away_odds),
        margin=overround(o.home_odds, o.draw_odds, o.away_odds),
        over25=over,
        observed_at=o.observed_at,
        opened=implied_probabilities(o.first_home_odds, o.first_draw_odds, o.first_away_odds),
        opened_at=o.first_observed_at,
        observations=o.observations,
    )


# A line is matched to a fixture only within this many days of its kickoff, so a rearranged
# fixture or the reverse leg can't pick up the wrong match's price.
MARKET_DATE_TOLERANCE_DAYS = 3


def _upcoming_lines(adb: AnalyticsDB) -> dict[tuple[str, str, str], list[MarketLine]]:
    """(division, home norm, away norm) -> upcoming lines, one per match date/book.

    Starts a day back so a late kickoff on a UTC date boundary keeps its line.
    """
    since = datetime.now(UTC).date() - timedelta(days=1)
    out: dict[tuple[str, str, str], list[MarketLine]] = {}
    for o in adb.upcoming_odds(since):
        out.setdefault((o.division, o.home_norm, o.away_norm), []).append(_market_line(o))
    return out


def _line_near(lines: list[MarketLine], day: date) -> MarketLine | None:
    near = [m for m in lines if abs((m.match_date - day).days) <= MARKET_DATE_TOLERANCE_DAYS]
    return min(near, key=lambda m: abs((m.match_date - day).days)) if near else None


def market_line(analytics_db: Path, division: str, home: str, away: str) -> MarketLine | None:
    """The current bookmaker line for the next meeting of these two clubs, if priced."""
    if not Path(analytics_db).exists():
        return None
    with AnalyticsDB(analytics_db) as adb:
        lines = _upcoming_lines(adb).get((division, normalize_name(home), normalize_name(away)), [])
    return min(lines, key=lambda m: m.match_date) if lines else None


@dataclass(frozen=True)
class FixtureForecast:
    kickoff_utc: datetime
    competition: str
    home: str
    away: str
    slate: MarketSlate | None  # None when no model covers the matchup
    experimental: bool = False
    """A cross-league cup forecast (models/crossleague.py) -- measured, but on few matches."""
    match_id: str | None = None
    """The live store's canonical match id -- the fixture's identity in the forecast ledger."""
    division: str | None = None
    """The results division the forecast came from ("E0", "UCL", ...), when one did."""
    home_norm: str | None = None
    away_norm: str | None = None
    """The model's normalized team names (football-data.co.uk spelling for leagues)."""
    market: MarketLine | None = None
    """The bookmakers' current line for this fixture, when football-data.co.uk prices it."""
    market_slate: MarketSlate | None = None
    """Every market implied by `market`: its 1X2 exactly, the rest from the expected goals
    the prices imply (so they stay mutually consistent). None without `market`."""

    @property
    def headline(self) -> MarketSlate | None:
        """What the Upcoming list leads with: the bookmakers' line where there is one
        (measurably the stronger forecast -- see PREMATCH_ODDS_HEADLINE), else the model.
        `slate` is always the model's own."""
        if PREMATCH_ODDS_HEADLINE and self.market_slate is not None:
            return self.market_slate
        return self.slate

    @property
    def from_odds(self) -> bool:
        return PREMATCH_ODDS_HEADLINE and self.market_slate is not None


# Lead the Upcoming forecasts with the bookmakers' pre-match line where a fixture has one
# (football-data.co.uk's fixtures files, `MarketLine`); the model's own forecast stays beside
# it and is all there is beyond the coming round and for cups. Measured 2026-11-16,
# `scripts/prematch_odds_backtest.py`: the live walk-forward, 18 divisions, 2021/22-2026/27
# holdout (34,891 matches), log-loss gap to the vig-free closing line --
#   model alone                              +0.01088 +/- 0.00074
#   pre-match market average alone           +0.00408 +/- 0.00041
#   blend, weight fit on 2019/20-2020/21     +0.00407  (vs odds alone: -0.00000 +/- 0.00007)
#   Bet365 pre-match alone / blended at 15%  +0.00434 / +0.00428
# The pre-match line is closer to the close in all 18 divisions and the model adds nothing
# measurable on top, so the line is shown as it is -- no blend. It is the market's view, not
# the model's: False puts the model back in the lead everywhere. (Named outside FORECAST_* on
# purpose: not a model setting, so it does not change forecast_model_version.)
PREMATCH_ODDS_HEADLINE = True


def implied_slate(home: str, away: str, line: MarketLine) -> MarketSlate:
    """The full market slate a bookmakers' line implies.

    The vig-free prices are inverted into the market's expected goals (1X2 jointly with the
    over/under 2.5 where priced -- the same inversion the ratings use on closing lines), and
    every market is read off that score grid. The 1X2 and double chance are then set to the
    vig-free prices exactly, so the headline is the line itself, not a fit to it.
    """
    from soccer.models.markets import compute_markets

    h, d, a = line.probs
    if line.over25 is not None:
        lam, mu = implied_goal_rates_with_total(round(h, 3), round(a, 3), round(line.over25, 3))
    else:
        lam, mu = implied_goal_rates(round(h, 3), round(a, 3))
    slate = compute_markets(home, away, lam, mu, DEFAULT_RHO)
    return replace(
        slate,
        result=[Market(home, h), Market("Draw", d), Market(away, a)],
        double_chance=[
            Market(f"{home} or Draw", h + d),
            Market(f"{home} or {away}", h + a),
            Market(f"Draw or {away}", d + a),
        ],
    )


# Cup competitions forecast by the cross-league model, and its measured standing so every
# surface can state it. Walk-forward over the 2024/25 and 2025/26 Champions League (270
# matches with both clubs rated; ratings from the previous domestic season, league strengths
# from earlier cup seasons only): log loss 0.979 vs 1.015 for base rates (+3.5% +/- 2.0%,
# 1 s.e.), vs 1.035 for domestic ratings with no league adjustment. Worse than base rates in
# 2024/25 (95 training matches), clearly better in 2025/26 (225) -- it improves with history.
CUP_COMPETITIONS = {"UEFA Champions League": "UCL"}
CUP_RIDGE = 8.0  # best of 0.5-256 in that walk-forward; 8-16 was a plateau
# The domestic ratings the cup model was validated on (goals + shots blend). Pinned rather
# than following FORECAST_*: re-measured on the market-implied domestic ratings, the cup
# model got WORSE (0.979 -> 0.993 log loss, skill +3.5% -> +2.1% +/- 2.3%) -- market-implied
# strengths are relative to each league's own market, which suits within-league forecasts
# but not cross-league comparison.
CUP_RATING_ALPHA = 0.25
CUP_RATING_SHRINKAGE = 3.0
CUP_RATING_DECAY_DAYS = 250
CUP_MODEL_NOTE = (
    "Experimental cross-league forecast: domestic ratings plus fitted league strengths. "
    "Backtested at +3.5% (± 2%) skill over base rates on 270 Champions League matches."
)


def _club_ratings(adb: AnalyticsDB, start_year: int | None = None) -> dict[str, Any]:
    """{club norm: ClubRating} from each domestic league's production fit.

    `start_year=None` uses each league's latest season (for live forecasts); a year uses the
    league's season starting then (for leakage-free training on past cup seasons).
    """
    from soccer.models.crossleague import ClubRating
    from soccer.sources.football_data_co_uk import CUP_DIVISIONS, season_sort_key

    loaded = adb.seasons_loaded()
    out: dict[str, Any] = {}
    for division in sorted({d for _s, d, _n in loaded if d not in CUP_DIVISIONS}):
        seasons = [s for s, d, _n in loaded if d == division]
        if start_year is None:
            season: str | None = max(seasons, key=season_sort_key)
        else:
            season = next((s for s in seasons if season_sort_key(s) == start_year), None)
        if season is None:
            continue
        outcomes = adb.recent_outcomes_through(division, season, n_seasons=FORECAST_SEASONS)
        if len(outcomes) < 50:
            continue
        model = fit_poisson_shots(
            outcomes,
            alpha=CUP_RATING_ALPHA,
            shrinkage=CUP_RATING_SHRINKAGE,
            time_decay=_decay(CUP_RATING_DECAY_DAYS),
        )
        for team, strength in model.strengths.items():
            out.setdefault(team, ClubRating(division, strength.attack, strength.defence))
    return out


def _cup_norm(norm: str) -> str:
    aliased = FDCOUK_ALIASES.get(norm)
    return normalize_name(aliased) if aliased else norm


@_cached_until_data_changes()
def cup_model(analytics_db: Path, division: str = "UCL") -> tuple[Any, dict[str, Any]] | None:
    """(CrossLeagueModel, current club ratings) for a cup, or None without enough history.

    Trained on every loaded season of the cup, each match rated from the PREVIOUS domestic
    season (as in the backtest); live forecasts then use the current ratings.
    """
    from soccer.models.crossleague import CupMatch, fit_cross_league
    from soccer.sources.football_data_co_uk import season_sort_key

    if not Path(analytics_db).exists():
        return None
    with AnalyticsDB(analytics_db) as adb:
        seasons = [s for s, d, _n in adb.seasons_loaded() if d == division]
        matches: list[CupMatch] = []
        for season in seasons:
            ratings = _club_ratings(adb, season_sort_key(season) - 1)
            for o in adb.outcomes_for(season, division):
                h, a = ratings.get(_cup_norm(o.home_norm)), ratings.get(_cup_norm(o.away_norm))
                if h and a:
                    matches.append(CupMatch(h, a, o.fthg, o.ftag))
        current = _club_ratings(adb)
    if len(matches) < 100:
        return None
    return fit_cross_league(matches, ridge=CUP_RIDGE), current


@_cached_until_data_changes(persist=True)
def fixture_forecasts(
    live_db: Path, analytics_db: Path, *, limit: int = 60
) -> list[FixtureForecast]:
    """Upcoming fixtures (from the live DB), each forecast via its league's model.

    A fixture is forecast only when its competition maps to loaded history and both team
    names resolve into that model; otherwise it is listed without a forecast, honestly.
    Each division's model is fit on its most-recent loaded season -- a preseason
    projection (European "2526", Brazil's calendar-year "2026", ... resolved per league).
    """
    from soccer.models.markets import compute_markets

    def resolve(name: str, model: PoissonModel) -> str | None:
        """A fixture team name -> a team in that league's model (`match_team`), else None."""
        return match_team(name, model.strengths)

    if not Path(live_db).exists():
        return []
    with LiveDB(live_db) as db:
        ups = MatchStateStore(db).upcoming(limit=limit)

    models: dict[str, PoissonModel | None] = {}
    model_names: dict[str, dict[str, str]] = {}  # division -> {norm: canonical display}

    def model_for(division: str) -> PoissonModel | None:
        if division not in models:
            model = None
            if Path(analytics_db).exists():
                with AnalyticsDB(analytics_db) as adb:
                    season = adb.latest_season(division)
                    outcomes = (
                        adb.recent_outcomes_through(division, season, n_seasons=FORECAST_SEASONS)
                        if season
                        else []
                    )
                if outcomes:
                    # Recency window (last few seasons), fit on the shots-on-target blend --
                    # measured to roughly halve the goals-only model's gap to the market.
                    model = _forecast_fit(outcomes)
                    model_names[division] = {o.home_norm: o.home for o in outcomes} | {
                        o.away_norm: o.away for o in outcomes
                    }
            models[division] = model
        return models[division]

    def cup_resolve(name: str, ratings: dict[str, Any]) -> str | None:
        return match_team(name, ratings)

    lines: dict[tuple[str, str, str], list[MarketLine]] = {}
    if Path(analytics_db).exists():
        with AnalyticsDB(analytics_db) as adb:
            lines = _upcoming_lines(adb)

    out: list[FixtureForecast] = []
    for v in ups:
        slate = None
        market = None
        home, away = v.home, v.away
        hn = an = None
        division = COMPETITION_TO_DIVISION.get(v.competition)
        cup = CUP_COMPETITIONS.get(v.competition)
        if cup:
            fitted = cup_model(Path(analytics_db), cup)
            if fitted is not None:
                cup_fit, ratings = fitted
                hn, an = cup_resolve(v.home, ratings), cup_resolve(v.away, ratings)
                if hn and an:
                    lam, mu = cup_fit.expected_goals(ratings[hn], ratings[an])
                    slate = compute_markets(home, away, lam, mu, DEFAULT_RHO)
            out.append(
                FixtureForecast(
                    v.kickoff_utc,
                    v.competition,
                    home,
                    away,
                    slate,
                    True,
                    match_id=v.match_id,
                    division=cup,
                    home_norm=hn if slate else None,
                    away_norm=an if slate else None,
                )
            )
            continue
        if division:
            model = model_for(division)
            if model:
                hn, an = resolve(v.home, model), resolve(v.away, model)
                if hn and an:
                    # Show the league's own spelling ("Bayern Munich", not "FC Bayern
                    # München"), so fixtures read consistently and a club filter matches.
                    names = model_names.get(division, {})
                    home, away = names.get(hn, v.home), names.get(an, v.away)
                    lam, mu = model.expected_goals(hn, an)
                    slate = compute_markets(home, away, lam, mu, model.rho)
                    market = _line_near(lines.get((division, hn, an), []), v.kickoff_utc.date())
        out.append(
            FixtureForecast(
                v.kickoff_utc,
                v.competition,
                home,
                away,
                slate,
                market=market,
                market_slate=implied_slate(home, away, market) if market else None,
                match_id=v.match_id,
                division=division,
                home_norm=hn if slate else None,
                away_norm=an if slate else None,
            )
        )
    return out


# --- Forecast ledger (domain/ledger.py): the live track record ---------------------------


def _constants_digest(prefixes: tuple[str, ...], exclude: Collection[str] = ()) -> str:
    """A short hash of this module's tuning constants with the given prefixes."""
    values = {
        k: v
        for k, v in globals().items()
        if k.startswith(prefixes) and k.isupper() and k not in exclude
    }
    return hashlib.sha256(repr(sorted(values.items())).encode()).hexdigest()[:8]


def cup_model_version() -> str:
    """The ledger's version tag for the cross-league cup model: a hash of its CUP_* settings."""
    return "cup-" + _constants_digest(("CUP_",), exclude={"CUP_MODEL_NOTE"})


def ledger_rows(forecasts: Sequence[FixtureForecast]) -> list[PublishedForecast]:
    """The ledger's record of a fixture list: one row per fixture the MODEL forecast, with
    the bookmakers' line shown beside it where there was one -- so the live record grades
    both (an unforecast fixture has nothing of the model's to grade)."""
    league_version, cup_version = forecast_model_version(), cup_model_version()
    rows = []
    for f in forecasts:
        if f.slate is None:
            continue
        p_home, p_draw, p_away = (m.probability for m in f.slate.result)
        rows.append(
            PublishedForecast(
                match_id=f.match_id,
                competition=f.competition,
                division=f.division,
                kickoff_utc=f.kickoff_utc,
                home=f.home,
                away=f.away,
                home_norm=f.home_norm or normalize_name(f.home),
                away_norm=f.away_norm or normalize_name(f.away),
                p_home=p_home,
                p_draw=p_draw,
                p_away=p_away,
                home_xg=f.slate.home_expected,
                away_xg=f.slate.away_expected,
                model_version=cup_version if f.experimental else league_version,
                team_news=False,  # the fixture list shows the base model, never the nudge
                prematch=f.market.probs if f.market else None,
                prematch_book=f.market.book if f.market else None,
            )
        )
    return rows


def record_fixture_forecasts(
    ledger_db: Path, forecasts: Sequence[FixtureForecast]
) -> RecordOutcome | None:
    """Write the published fixture forecasts to the ledger; never raises (a ledger failure
    must not break the page or job that computed them). Returns the RecordOutcome or None."""
    try:
        rows = ledger_rows(forecasts)
    except Exception:  # a malformed slate must not take the page down
        logger.exception("could not build ledger rows")
        return None
    return safe_record(Path(ledger_db), rows) if rows else None


def _odds_triple(r: OddsRow) -> tuple[float, float, float] | None:
    h, d, a = r.close_home_odds, r.close_draw_odds, r.close_away_odds
    return (h, d, a) if h is not None and d is not None and a is not None else None


# Base rates for grading: each division's home/draw/away shares over this many days before
# the ledger's first graded kickoff there -- so the baseline never sees the matches it scores.
LEDGER_BASE_RATE_DAYS = 3 * 365


def live_record(ledger_db: Path, analytics_db: Path, live_db: Path | None = None) -> LiveRecord:
    """The ledger graded against every result we have (domain/ledger.py `LiveRecord`).

    Results come from the analytics store (football-data.co.uk, with closing odds); a fixture
    with a canonical match id whose result isn't there yet falls back to the live store's
    final score, graded without odds. Teams are bridged with `match_team`, per division.
    """
    from datetime import timedelta

    if not Path(ledger_db).exists():
        return LiveRecord(recorded=0, upcoming=0, awaiting=0, unmatched=0, void=0)
    with LedgerDB(Path(ledger_db)) as db:
        entries = ForecastLedger(db).entries()
    now = datetime.now(UTC)
    played = [e for e in entries if e.kickoff_utc <= now]

    results: dict[str, list[FinalResult]] = {}
    base_rates: dict[str, tuple[float, float, float]] = {}
    divisions = sorted({e.division for e in played if e.division})
    if divisions and Path(analytics_db).exists():
        window = timedelta(days=MATCH_WINDOW_DAYS)
        with AnalyticsDB(Path(analytics_db)) as adb:
            for division in divisions:
                days = [e.kickoff_utc.date() for e in played if e.division == division]
                start, end = min(days) - window, max(days) + window
                results[division] = [
                    FinalResult(
                        match_date=r.match_date,
                        home=r.home,
                        away=r.away,
                        home_norm=r.home_norm,
                        away_norm=r.away_norm,
                        home_goals=r.fthg,
                        away_goals=r.ftag,
                        closing_odds=_odds_triple(r),
                    )
                    for r in adb.results_between(division, start, end)
                ]
                first = min(days) - window
                counts = adb.outcome_counts(
                    division, first - timedelta(days=LEDGER_BASE_RATE_DAYS), first
                )
                total = sum(counts)
                if total >= 30:
                    base_rates[division] = (
                        counts[0] / total,
                        counts[1] / total,
                        counts[2] / total,
                    )

    live: dict[str, LiveOutcome] = {}
    ids = [e.match_id for e in played if e.match_id]
    if ids and live_db is not None and Path(live_db).exists():
        with LiveDB(Path(live_db)) as ldb:
            store = MatchStateStore(ldb)
            for match_id in ids:
                state = store.get(match_id)
                if state is not None:
                    live[match_id] = LiveOutcome(
                        str(state.status), state.home_score, state.away_score
                    )
    return grade(entries, results, live=live, base_rates=base_rates, matcher=match_team, now=now)
