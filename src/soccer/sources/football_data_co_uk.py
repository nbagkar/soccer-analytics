"""football-data.co.uk adapter -- historical results, the analytics backbone.

Static season CSVs (one per division), so this is a batch source, not part of the live
async pipeline: no rate limit, no live state, just download -> snapshot -> parse. It is
a name-only source (no match or team ids), so identity is by normalized name -- the same
`normalize_name` the live crosswalk uses, so football-data.co.uk "Arsenal" and
football-data.org "Arsenal FC" share a join key without a second identity system.

Terms note: no explicit licence exists (see docs/source-verification.md). Downloading and
analysing is plainly the intended use; the CSVs must never be redistributed verbatim.
"""

from __future__ import annotations

import csv
import io
import logging
from dataclasses import dataclass
from datetime import date, datetime

import httpx

from soccer.domain.names import normalize_name
from soccer.sources.registry import SourceId
from soccer.storage.raw import RawStore

logger = logging.getLogger(__name__)

BASE_URL = "https://www.football-data.co.uk/mmz4281"
# The "extra" leagues (Brazil, Argentina, USA, ...) live under a different path with a
# different schema: one file per country holding every season, no shot/card columns.
NEW_LEAGUE_BASE = "https://www.football-data.co.uk/new"

# football-data.co.uk division codes -> the leagues they actually are, for display. The
# codes are the storage key everywhere; this maps them to human names at the edges (the
# dashboard selectors, CLI titles). Unknown codes fall back to the code itself.
DIVISION_NAMES = {
    "E0": "Premier League",
    "E1": "Championship",
    "E2": "League One",
    "E3": "League Two",
    "EC": "National League",
    "SC0": "Scottish Premiership",
    "SC1": "Scottish Championship",
    "SC2": "Scottish League One",
    "SC3": "Scottish League Two",
    "D1": "Bundesliga",
    "D2": "2. Bundesliga",
    "I1": "Serie A",
    "I2": "Serie B",
    "SP1": "La Liga",
    "SP2": "La Liga 2",
    "F1": "Ligue 1",
    "F2": "Ligue 2",
    "N1": "Eredivisie",
    "B1": "Belgian Pro League",
    "P1": "Primeira Liga",
    "T1": "Super Lig",
    "G1": "Super League Greece",
    # "new leagues" country codes
    "BRA": "Brazil Serie A",
    "ARG": "Argentina Primera",
    "USA": "MLS",
    "MEX": "Liga MX",
    "AUT": "Austrian Bundesliga",
    "DNK": "Danish Superliga",
    "NOR": "Eliteserien",
    "SWE": "Allsvenskan",
    "JPN": "J1 League",
    "POL": "Ekstraklasa",
    "ROU": "Liga I",
    "FIN": "Veikkausliiga",
    "IRL": "League of Ireland",
    "CHN": "Chinese Super League",
    # UEFA club competitions (not from football-data.co.uk; ingested via football-data.org).
    "UCL": "Champions League",
    "UEL": "Europa League",
    "UECL": "Conference League",
}

# Cross-national knockout competitions: stored as results for head-to-head and records, but
# kept out of domestic team resolution and league-title projections.
CUP_DIVISIONS = frozenset({"UCL", "UEL", "UECL"})

# Automatic relegation places per division under the current rules: the bottom N that go
# straight down. Play-off and play-out places are not counted -- the season simulation doesn't
# play them, so "relegation %" means finishing in the places that go down outright (2.
# Bundesliga's 16th, say, is a play-off, not counted). 0 = no relegation (MLS, Liga MX).
# Leagues not listed decide the drop after a split or by points averages (Belgium, Greece,
# Austria, Denmark, Romania, Finland, Argentina), which the projection doesn't model; they
# keep the bottom-three default as a rough stand-in.
RELEGATION_PLACES = {
    "E0": 3,
    "E1": 3,
    "E2": 4,
    "E3": 2,
    "SC0": 1,
    "SC1": 1,
    "SC2": 1,
    "SC3": 1,
    "D1": 2,
    "D2": 2,
    "I1": 3,
    "I2": 3,
    "SP1": 3,
    "SP2": 4,
    "F1": 2,
    "F2": 2,
    "N1": 2,
    "P1": 2,
    "T1": 3,
    "BRA": 4,
    "JPN": 3,
    "POL": 3,
    "CHN": 2,
    "NOR": 2,
    "SWE": 2,
    "IRL": 1,
    "USA": 0,
    "MEX": 0,
}
DEFAULT_RELEGATION_PLACES = 3


def relegation_places(code: str) -> int:
    """How many clubs go straight down from a division (RELEGATION_PLACES)."""
    return RELEGATION_PLACES.get(code, DEFAULT_RELEGATION_PLACES)


def division_name(code: str) -> str:
    """Human league name for a division code, or the code itself if unmapped."""
    return DIVISION_NAMES.get(code, code)


def season_label(season: str) -> str:
    """Readable season: European "2526" -> "2025/26"; a calendar year "2026" stays as is.

    football-data.co.uk's European files use a two-year code (consecutive halves), while
    the extra-country files use a single calendar year. The consecutive-halves test tells
    them apart without a per-division flag.
    """
    if len(season) == 4 and season.isdigit():
        first, second = int(season[:2]), int(season[2:])
        if (first + 1) % 100 == second:
            # Two-digit year -> century. football-data.co.uk history starts in 1993, so a
            # high prefix (>=90) is a 1990s season; everything else is 20xx. Without this,
            # "9394" rendered as "2093/94".
            century = "19" if first >= 90 else "20"
            return f"{century}{season[:2]}/{season[2:]}"
    return season


def season_sort_key(season: str) -> int:
    """Chronological sort key (the season's start year) for a football-data.co.uk code.

    European codes are consecutive two-year halves ("9900" -> 1999, "2526" -> 2025); the
    extra-country files use a calendar year ("2026" -> 2026) or, for autumn-spring leagues
    (Austria, Denmark, Poland, ...), a full span ("2026/2027" -> 2026). Ordering the raw
    strings is WRONG once pre-2000 data is present -- "9900" sorts after "2526" lexically --
    so any max/sort over season codes must go through this instead.
    """
    if len(season) == 4 and season.isdigit():
        first, second = int(season[:2]), int(season[2:])
        if (first + 1) % 100 == second:
            return (1900 if first >= 90 else 2000) + first
    # "2026/2027" used to fall through to int() and score 0 -- every such season tied, so
    # "latest season" for those leagues was arbitrary (Austria's table showed 2012/13).
    span = season.split("/")
    if len(span) == 2 and all(p.isdigit() and len(p) == 4 for p in span):
        return int(span[0])
    try:
        return int(season)  # calendar-year code (or best effort for anything odd)
    except ValueError:
        return 0


# football-data.co.uk "new leagues" country codes (the /new/ path), distinct from the
# European division codes (E0, SP1, ...). Used to route a loaded division to the right
# fetcher when refreshing the current season.
NEW_LEAGUE_CODES = frozenset(
    {
        "ARG",
        "AUT",
        "BRA",
        "CHN",
        "DNK",
        "FIN",
        "IRL",
        "JPN",
        "MEX",
        "NOR",
        "POL",
        "ROU",
        "SWE",
        "USA",
    }
)


def current_season_code(today: date) -> str:
    """The football-data.co.uk season code for the European season current on `today`.

    Seasons span August->May, so from July onward the *new* season's code applies (its
    file may 404 until the season actually starts -- callers treat that as a no-op). E.g.
    2026-08-01 -> "2627"; 2026-03-01 -> "2526".
    """
    start = today.year if today.month >= 7 else today.year - 1
    return f"{start % 100:02d}{(start + 1) % 100:02d}"


@dataclass(frozen=True)
class MatchResult:
    season: str
    division: str
    match_date: date
    home: str
    away: str
    home_norm: str
    away_norm: str
    fthg: int
    ftag: int
    ftr: str  # 'H' | 'D' | 'A'
    hthg: int | None
    htag: int | None
    home_shots: int | None
    away_shots: int | None
    home_shots_target: int | None
    away_shots_target: int | None
    home_corners: int | None
    away_corners: int | None
    home_yellows: int | None
    away_yellows: int | None
    home_reds: int | None
    away_reds: int | None
    referee: str | None
    # Closing 1X2 decimal odds (best available), for market-edge analysis. Defaulted so
    # existing constructions that predate odds still build.
    close_home_odds: float | None = None
    close_draw_odds: float | None = None
    close_away_odds: float | None = None
    # Closing over/under 2.5 goals odds -- the market's price on the goal total, which pins
    # the attack/defence split of its implied expected goals (see market_expected_goals).
    close_over25_odds: float | None = None
    close_under25_odds: float | None = None
    # Which columns the closing triple came from ("PSC" Pinnacle, "AvgC" market average,
    # "B365C" Bet365; "PS"/"Avg"/"B365" when only pre-match lines existed).
    close_odds_book: str | None = None
    # The SAME bookmaker's early 1X2 line (collected days before kickoff -- Friday for a
    # weekend match, Tuesday for midweek), so early -> close is one book's line movement.
    # None when the close fell back to pre-match lines, or the book has no early column.
    early_home_odds: float | None = None
    early_draw_odds: float | None = None
    early_away_odds: float | None = None


# Preference order for closing 1X2 odds: Pinnacle closing (sharpest) -> market-average
# closing -> Bet365 closing -> opening lines as a last resort. The first fully-present
# triple wins. Column names are shared between the mmz4281 and new-league schemas.
_ODDS_KEYS = (
    ("PSCH", "PSCD", "PSCA"),
    ("AvgCH", "AvgCD", "AvgCA"),
    ("B365CH", "B365CD", "B365CA"),
    ("PSH", "PSD", "PSA"),
    ("AvgH", "AvgD", "AvgA"),
    ("B365H", "B365D", "B365A"),
)


# Closing over/under 2.5 only (Pinnacle -> market average -> Bet365). The files carry them from
# 2019/20; earlier seasons have just a pre-match Betbrain average, deliberately not used --
# the backtest that justified this measured closing lines only.
_OU_KEYS = (
    ("PC>2.5", "PC<2.5"),
    ("AvgC>2.5", "AvgC<2.5"),
    ("B365C>2.5", "B365C<2.5"),
)


def _float(row: dict[str, str], key: str) -> float | None:
    raw = (row.get(key) or "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


Triple = tuple[float, float, float]


def _triple(row: dict[str, str], h_key: str, d_key: str, a_key: str) -> Triple | None:
    h, d, a = _float(row, h_key), _float(row, d_key), _float(row, a_key)
    if h and d and a and h > 1 and d > 1 and a > 1:
        return h, d, a
    return None


def _best_close_odds(row: dict[str, str]) -> tuple[float | None, float | None, float | None]:
    """The best available closing 1X2 odds triple, or (None, None, None) if none parse."""
    found = _close_and_early(row)
    return found[0] if found[0] else (None, None, None)


def _close_and_early(row: dict[str, str]) -> tuple[Triple | None, str | None, Triple | None]:
    """(closing triple, its column prefix, the same book's early triple).

    The early line is only paired with a genuine closing line from the same bookmaker
    family: comparing Pinnacle's close to the market average's early price would read a
    difference between books as a movement over time.
    """
    for h_key, d_key, a_key in _ODDS_KEYS:
        close = _triple(row, h_key, d_key, a_key)
        if close is None:
            continue
        book = h_key[:-1]  # "PSCH" -> "PSC"
        early = None
        if book.endswith("C"):
            stem = book[:-1]  # "PSC" -> "PS"
            early = _triple(row, f"{stem}H", f"{stem}D", f"{stem}A")
        return close, book, early
    return None, None, None


def _best_close_over_under(row: dict[str, str]) -> tuple[float | None, float | None]:
    """The best available closing over/under 2.5 pair, or (None, None) if none parse."""
    for o_key, u_key in _OU_KEYS:
        over, under = _float(row, o_key), _float(row, u_key)
        if over and under and over > 1 and under > 1:
            return over, under
    return None, None


def _parse_date(value: str) -> date | None:
    """football-data.co.uk uses DD/MM/YYYY, or DD/MM/YY in older seasons."""
    value = value.strip()
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    return None


def _int(row: dict[str, str], key: str) -> int | None:
    raw = (row.get(key) or "").strip()
    if not raw:
        return None
    try:
        return int(float(raw))
    except ValueError:
        return None


def parse_results_csv(text: str, *, season: str, division: str) -> list[MatchResult]:
    """Parse one division CSV into results, tolerating the format's rough edges.

    Real files carry trailing blank lines, occasional rows with a date but no result
    (abandoned matches), and fewer stat columns in older seasons. Anything without a
    usable date and full-time score is skipped rather than allowed to corrupt the set.
    """
    reader = csv.DictReader(io.StringIO(text))
    results: list[MatchResult] = []
    skipped = 0

    for row in reader:
        home = (row.get("HomeTeam") or "").strip()
        away = (row.get("AwayTeam") or "").strip()
        match_date = _parse_date(row.get("Date") or "")
        fthg, ftag = _int(row, "FTHG"), _int(row, "FTAG")

        if not home or not away or match_date is None or fthg is None or ftag is None:
            skipped += 1
            continue

        close, book, early = _close_and_early(row)
        close_h, close_d, close_a = close or (None, None, None)
        early_h, early_d, early_a = early or (None, None, None)
        close_over, close_under = _best_close_over_under(row)
        results.append(
            MatchResult(
                season=season,
                division=division,
                match_date=match_date,
                home=home,
                away=away,
                home_norm=normalize_name(home),
                away_norm=normalize_name(away),
                fthg=fthg,
                ftag=ftag,
                ftr=(row.get("FTR") or "").strip() or _result_from_score(fthg, ftag),
                hthg=_int(row, "HTHG"),
                htag=_int(row, "HTAG"),
                home_shots=_int(row, "HS"),
                away_shots=_int(row, "AS"),
                home_shots_target=_int(row, "HST"),
                away_shots_target=_int(row, "AST"),
                home_corners=_int(row, "HC"),
                away_corners=_int(row, "AC"),
                home_yellows=_int(row, "HY"),
                away_yellows=_int(row, "AY"),
                home_reds=_int(row, "HR"),
                away_reds=_int(row, "AR"),
                referee=(row.get("Referee") or "").strip() or None,
                close_home_odds=close_h,
                close_draw_odds=close_d,
                close_away_odds=close_a,
                close_over25_odds=close_over,
                close_under25_odds=close_under,
                close_odds_book=book,
                early_home_odds=early_h,
                early_draw_odds=early_d,
                early_away_odds=early_a,
            )
        )

    if skipped:
        logger.info("Skipped %d unusable row(s) in %s/%s", skipped, season, division)
    return results


def _result_from_score(home: int, away: int) -> str:
    return "H" if home > away else "A" if away > home else "D"


# Clubs the source itself renamed part-way through a season: (division, old name) -> new name.
# Untreated, one club became two -- half a season each in the table, and a rating that
# restarted from nothing (Dinamo Bucuresti's 14 years of results sat under "Din. Bucuresti").
# Applied when a file is parsed; stored rows are migrated (AnalyticsDB, NAMES_VERSION 3).
# `soccer check` reports any new one ("renamed club"). Only add a pair that is certainly the
# same club: "U Craiova 1948" is a different one, and played in the same league.
CLUB_RENAMES: dict[tuple[str, str], str] = {
    ("ROU", "Din. Bucuresti"): "Dinamo Bucuresti",  # Mar 2026
    ("ROU", "U Craiova"): "Univ. Craiova",  # Feb 2021
    ("NOR", "Ham-Kam"): "HamKam",  # Sep 2023
    ("POL", "Gornik Z."): "Gornik Zabrze",  # Mar 2023
}


def _current_name(division: str | None, name: str) -> str:
    return CLUB_RENAMES.get((division or "", name), name)


def parse_new_league_csv(
    text: str, *, division: str, recent_seasons: int | None = None
) -> list[MatchResult]:
    """Parse a football-data.co.uk "new leagues" CSV (Brazil, Argentina, USA, ...).

    A different schema from the European division files: a single file holds every
    season, with columns Country/League/Season/Date/Home/Away/HG/AG/Res and betting odds
    -- but no shot, corner or card stats. `recent_seasons` keeps only the N most-recent
    seasons, so a decade-long file becomes a current, relevant model instead of loading
    years of stale rows (and the model is fit on the newest season regardless).
    """
    rows = list(csv.DictReader(io.StringIO(text)))
    seasons = sorted(
        {(r.get("Season") or "").strip() for r in rows if (r.get("Season") or "").strip()}
    )
    keep = set(seasons[-recent_seasons:]) if recent_seasons else set(seasons)

    results: list[MatchResult] = []
    skipped = 0
    for row in rows:
        season = (row.get("Season") or "").strip()
        home = _current_name(division, (row.get("Home") or "").strip())
        away = _current_name(division, (row.get("Away") or "").strip())
        match_date = _parse_date(row.get("Date") or "")
        hg, ag = _int(row, "HG"), _int(row, "AG")

        if season not in keep or not home or not away or match_date is None or hg is None:
            skipped += 1
            continue
        if ag is None:
            skipped += 1
            continue

        close, book, _early = _close_and_early(row)
        close_h, close_d, close_a = close or (None, None, None)
        results.append(
            MatchResult(
                season=season,
                division=division,
                match_date=match_date,
                home=home,
                away=away,
                home_norm=normalize_name(home),
                away_norm=normalize_name(away),
                fthg=hg,
                ftag=ag,
                ftr=(row.get("Res") or "").strip() or _result_from_score(hg, ag),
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
                close_home_odds=close_h,
                close_draw_odds=close_d,
                close_away_odds=close_a,
                close_odds_book=book,
            )
        )

    if skipped:
        logger.info("Skipped %d row(s) outside kept seasons / unusable in %s", skipped, division)
    return results


# football-data.co.uk's "new leagues" files hold one league per country, so the Country
# column of the upcoming-fixtures file identifies the division code.
NEW_LEAGUE_COUNTRIES = {
    "Argentina": "ARG",
    "Austria": "AUT",
    "Brazil": "BRA",
    "China": "CHN",
    "Denmark": "DNK",
    "Finland": "FIN",
    "Ireland": "IRL",
    "Japan": "JPN",
    "Mexico": "MEX",
    "Norway": "NOR",
    "Poland": "POL",
    "Romania": "ROU",
    "Sweden": "SWE",
    "USA": "USA",
}

# Pre-match 1X2 preference for upcoming fixtures: Pinnacle (sharpest, when present) ->
# market average (the consensus) -> Bet365. Same column names in both fixtures files.
_UPCOMING_KEYS = (
    ("PSH", "PSD", "PSA"),
    ("AvgH", "AvgD", "AvgA"),
    ("B365H", "B365D", "B365A"),
)
_UPCOMING_OU_KEYS = (("P>2.5", "P<2.5"), ("Avg>2.5", "Avg<2.5"), ("B365>2.5", "B365<2.5"))

UPCOMING_FILES = {
    "fixtures": "https://www.football-data.co.uk/fixtures.csv",
    "new_league_fixtures": "https://www.football-data.co.uk/new_league_fixtures.csv",
}


@dataclass(frozen=True)
class UpcomingOdds:
    """One bookmaker line for a match not yet played, from football-data.co.uk's
    fixtures files (published a few days before each round, refreshed as it nears)."""

    division: str
    match_date: date
    kickoff: str | None  # "HH:MM", UK time as published; None if blank
    home: str
    away: str
    home_norm: str
    away_norm: str
    book: str  # column prefix the triple came from: "PS", "Avg" or "B365"
    home_odds: float
    draw_odds: float
    away_odds: float
    over25_odds: float | None = None
    under25_odds: float | None = None


def parse_upcoming_csv(text: str) -> list[UpcomingOdds]:
    """Parse either fixtures file (European `Div` schema or new-league `Country` schema).

    Rows without a usable date, both team names and a full 1X2 triple are skipped: a
    fixture without a price is not an odds observation. Countries outside
    NEW_LEAGUE_COUNTRIES are skipped rather than guessed.
    """
    out: list[UpcomingOdds] = []
    skipped = 0
    for row in csv.DictReader(io.StringIO(text.lstrip("\ufeff"))):
        if "Div" in row:
            division: str | None = (row.get("Div") or "").strip() or None
            home = (row.get("HomeTeam") or "").strip()
            away = (row.get("AwayTeam") or "").strip()
        else:
            division = NEW_LEAGUE_COUNTRIES.get((row.get("Country") or "").strip())
            home = _current_name(division, (row.get("Home") or "").strip())
            away = _current_name(division, (row.get("Away") or "").strip())
        match_date = _parse_date(row.get("Date") or "")
        line, book = None, None
        for h_key, d_key, a_key in _UPCOMING_KEYS:
            line = _triple(row, h_key, d_key, a_key)
            if line:
                book = h_key[:-1]
                break
        if not division or not home or not away or match_date is None or not line or not book:
            skipped += 1
            continue
        over = under = None
        for o_key, u_key in _UPCOMING_OU_KEYS:
            o, u = _float(row, o_key), _float(row, u_key)
            if o and u and o > 1 and u > 1:
                over, under = o, u
                break
        out.append(
            UpcomingOdds(
                division=division,
                match_date=match_date,
                kickoff=(row.get("Time") or "").strip() or None,
                home=home,
                away=away,
                home_norm=normalize_name(home),
                away_norm=normalize_name(away),
                book=book,
                home_odds=line[0],
                draw_odds=line[1],
                away_odds=line[2],
                over25_odds=over,
                under25_odds=under,
            )
        )
    if skipped:
        logger.info("Skipped %d upcoming row(s) without a usable fixture and price", skipped)
    return out


class FootballDataCoUk:
    def __init__(
        self,
        raw_store: RawStore,
        *,
        timeout: float = 30.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._raw = raw_store
        self._client = client or httpx.Client(timeout=timeout, follow_redirects=True)

    def __enter__(self) -> FootballDataCoUk:
        return self

    def __exit__(self, *_: object) -> None:
        self._client.close()

    def fetch_division(self, season: str, division: str) -> list[MatchResult]:
        """Download and parse one (season, division). Stores the raw CSV as a snapshot.

        `season` is football-data.co.uk's 4-digit form, e.g. "2526" for 2025/26.
        Returns [] for an absent (season, division) rather than raising, since callers
        sweep many combinations of which some do not exist. The server answers a missing
        old-season file with either 404 or, for some, a bare 300 Multiple Choices; both
        mean "no such file". Genuine transient failures (5xx) still raise.
        """
        url = f"{BASE_URL}/{season}/{division}.csv"
        response = self._client.get(url)
        if response.status_code in (300, 404):
            logger.info("No data for %s/%s (HTTP %d)", season, division, response.status_code)
            return []
        response.raise_for_status()

        # Snapshot the CSV text verbatim so history can be re-parsed after a parser fix.
        self._raw.write(
            SourceId.FOOTBALL_DATA_CO_UK,
            f"{season}_{division}",
            response.text,
            request_meta={"url": url, "season": season, "division": division},
        )
        return parse_results_csv(response.text, season=season, division=division)

    def fetch_upcoming_odds(self) -> list[UpcomingOdds]:
        """Download both upcoming-fixtures files and parse their pre-match odds.

        Each file is snapshotted (an unchanged file dedupes to the existing snapshot), so
        the raw store doubles as the observation history. A failure on either file raises:
        an empty list must mean "no fixtures priced", never "the download broke".
        """
        out: list[UpcomingOdds] = []
        for endpoint, url in UPCOMING_FILES.items():
            response = self._client.get(url)
            response.raise_for_status()
            self._raw.write(
                SourceId.FOOTBALL_DATA_CO_UK,
                endpoint,
                response.text,
                request_meta={"url": url},
            )
            out.extend(parse_upcoming_csv(response.text))
        return out

    def fetch_new_league(
        self, code: str, *, division: str | None = None, recent_seasons: int | None = 3
    ) -> list[MatchResult]:
        """Download and parse a "new leagues" country file (e.g. "BRA" for Brazil).

        `code` is football-data.co.uk's country code; `division` is the code stored in the
        analytics DB (defaults to `code`). Keeps the `recent_seasons` most-recent seasons.
        Returns [] on a 404 so a sweep of several countries skips absent ones cleanly.
        """
        division = division or code
        url = f"{NEW_LEAGUE_BASE}/{code}.csv"
        response = self._client.get(url)
        if response.status_code == 404:
            logger.info("No new-league file for %s (404)", code)
            return []
        response.raise_for_status()

        self._raw.write(
            SourceId.FOOTBALL_DATA_CO_UK,
            f"new_{code}",
            response.text,
            request_meta={"url": url, "code": code, "division": division},
        )
        return parse_new_league_csv(response.text, division=division, recent_seasons=recent_seasons)
