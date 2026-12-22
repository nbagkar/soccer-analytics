"""A built-in, offline football assistant -- rule-based, no LLM, no network.

Maps a plain-language question to one of a fixed set of intents (match forecasts with
predicted scorelines, team dossiers, standings for any loaded league or past season, top
scorers, a player's stats and player comparisons, head-to-head records, current form,
over/under-performance vs xG, in-season and all-time records, title odds, model accuracy,
fixtures) and answers it from the local store. Deterministic and private: nothing leaves the
machine, and it says plainly what it can and cannot answer rather than guessing.

Kept free of Streamlit so the intent logic is unit-testable; the chat page is a thin
render over `answer()`.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from soccer.domain.availability import AvailabilityRow
from soccer.domain.names import normalize_name
from soccer.sources.football_data_co_uk import (
    CUP_DIVISIONS,
    division_name,
    relegation_places,
    season_label,
    season_sort_key,
)
from soccer.storage.analytics_db import AnalyticsDB, _position_rank
from soccer.storage.live_db import LiveDB


@dataclass(frozen=True)
class ConversationContext:
    """What the previous turn was about, so a bare follow-up resolves ("how's *their* form?",
    "and the table?"). The chat page carries it across turns; every `answer()` returns the
    updated one on its `Reply`. Deliberately small and serialisable -- just the entities a
    pronoun or an in-league follow-up would need to inherit."""

    teams: tuple[tuple[str, str, str], ...] = ()  # (display, division, season), question order
    division: str | None = None
    season: str | None = None


@dataclass
class Reply:
    text: str
    """Markdown answer."""
    table: list[dict[str, Any]] | None = None
    suggestions: list[str] = field(default_factory=list)
    chart: dict[str, Any] | None = None
    """Optional chart spec: {"kind": "xg_race"|"trajectory"|"percentiles"|"result_bar",
    "data": [...]}. Kept as plain data (no Streamlit/Altair here) so the chat page can
    render it and it survives session-state round-trips."""
    context: ConversationContext | None = None
    """The conversation state after this turn, for the page to feed into the next question."""
    intent: str | None = None
    """Which intent answered ("forecast", "standings", ..., or "fallback") -- for the local
    usage log (domain/usage.py), so unused intents and unmet questions are visible."""


# Plain-language league names/nicknames -> football-data.co.uk division codes (results
# data). Only divisions actually loaded are offered; the rest degrade to a friendly note.
_LEAGUE_ALIASES = {
    "premier league": "E0",
    "prem": "E0",
    "epl": "E0",
    "english": "E0",
    "championship": "E1",
    "league one": "E2",
    "league 1": "E2",
    "league two": "E3",
    "league 2": "E3",
    "la liga": "SP1",
    "laliga": "SP1",
    "spain": "SP1",
    "spanish": "SP1",
    "la liga 2": "SP2",
    "segunda": "SP2",
    "bundesliga": "D1",
    "germany": "D1",
    "german": "D1",
    "2 bundesliga": "D2",
    "bundesliga 2": "D2",
    "serie a": "I1",
    "italy": "I1",
    "italian": "I1",
    "serie b": "I2",
    "ligue 1": "F1",
    "france": "F1",
    "french": "F1",
    "ligue 2": "F2",
    "eredivisie": "N1",
    "netherlands": "N1",
    "dutch": "N1",
    "holland": "N1",
    "primeira liga": "P1",
    "liga portugal": "P1",
    "portugal": "P1",
    "portuguese": "P1",
    "belgian pro league": "B1",
    "pro league": "B1",
    "belgium": "B1",
    "belgian": "B1",
    "jupiler": "B1",
    "super lig": "T1",
    "turkey": "T1",
    "turkish": "T1",
    "super league greece": "G1",
    "greek super league": "G1",
    "greece": "G1",
    "greek": "G1",
    "scottish premiership": "SC0",
    "scotland": "SC0",
    "scottish": "SC0",
    "mls": "USA",
    "usa": "USA",
    "america": "USA",
    "major league soccer": "USA",
    "brazil": "BRA",
    "brazilian": "BRA",
    "brasileirao": "BRA",
    "argentina": "ARG",
    "argentine": "ARG",
    "liga mx": "MEX",
    "mexico": "MEX",
    "mexican": "MEX",
    "austrian bundesliga": "AUT",
    "austria": "AUT",
    "austrian": "AUT",
    "danish superliga": "DNK",
    "superliga": "DNK",
    "denmark": "DNK",
    "danish": "DNK",
    "eliteserien": "NOR",
    "norway": "NOR",
    "norwegian": "NOR",
    "allsvenskan": "SWE",
    "sweden": "SWE",
    "swedish": "SWE",
    "j1 league": "JPN",
    "j league": "JPN",
    "japan": "JPN",
    "japanese": "JPN",
    "ekstraklasa": "POL",
    "poland": "POL",
    "polish": "POL",
    "liga i": "ROU",
    "romania": "ROU",
    "romanian": "ROU",
    "veikkausliiga": "FIN",
    "finland": "FIN",
    "finnish": "FIN",
    "league of ireland": "IRL",
    "ireland": "IRL",
    "irish": "IRL",
    "chinese super league": "CHN",
    "china": "CHN",
    "chinese": "CHN",
    "champions league": "UCL",
    "champions league table": "UCL",
    "ucl": "UCL",
}

# Division -> its primary spoken name (the first alias that maps to it, which is the natural
# one). Used to carry a league across turns: "top scorers in la liga" then "and the table?"
# re-injects "la liga" so the follow-up stays in-league instead of snapping to the default.
_DIVISION_PRIMARY_ALIAS: dict[str, str] = {}
for _alias, _div in _LEAGUE_ALIASES.items():
    _DIVISION_PRIMARY_ALIAS.setdefault(_div, _alias)

# UEFA knockout competitions: stored as results so head-to-head and records use them, but
# they have no domestic-style league title, so they're kept out of team resolution and the
# title/honours projections (which would otherwise read a phase table as a trophy).
_CUP_DIVISIONS = CUP_DIVISIONS

# Common team nicknames -> the football-data.co.uk spelling, for name resolution. These are
# distinctive, so appending the canonical whenever the nickname appears is safe.
_TEAM_ALIASES = {
    "spurs": "tottenham",
    "man city": "man city",
    "man utd": "man united",
    "man u": "man united",
    "wolves": "wolves",
    "gunners": "arsenal",
    "reds": "liverpool",
    "toffees": "everton",
    "hammers": "west ham",
    "psg": "paris sg",
    # Everyday short names for clubs whose stored name is longer.
    "bayern": "bayern munich",
    "barca": "barcelona",
    "atletico": "ath madrid",
    "juve": "juventus",
    "inter milan": "inter",
    "ac milan": "milan",
}

# Named derbies -> their two clubs, joined with "and" (not "vs", which would read as a forecast
# request). Without this, "derby" matched Derby County: "the next north london derby" answered
# with Derby's fixtures.
_DERBIES = {
    "north london derby": "arsenal and tottenham",
    "manchester derby": "man city and man united",
    "merseyside derby": "liverpool and everton",
    "north west derby": "liverpool and man united",
    "tyne wear derby": "newcastle and sunderland",
    "old firm": "celtic and rangers",
    "el clasico": "real madrid and barcelona",
    "madrid derby": "real madrid and ath madrid",
    "der klassiker": "bayern munich and dortmund",
    "de klassieker": "ajax and feyenoord",
    "derby della madonnina": "inter and milan",
    "milan derby": "inter and milan",
}


def _expand_derbies(q: str) -> str:
    for phrase in sorted(_DERBIES, key=len, reverse=True):
        q = re.sub(rf"\b(the )?{phrase}\b", _DERBIES[phrase], q)
    return q


# Season qualifiers: a question scoped to a past season is about that season's record, not
# "the last few games".
_SEASON_QUALIFIER = re.compile(r"\blast season\b|\b(?:19|20)\d{2}\b|\b\d{2} \d{2}\b")


# Bare "United"/"City" colloquially mean the Manchester clubs -- but they're also the tail of
# a dozen other clubs (Sheffield/Leeds/Newcastle United, Leicester/Norwich City). Resolving
# these by blind substring made "Sheffield United" drag in Man United, so they get a guarded
# pass (see _resolve_teams): fire only when the word isn't part of a real club reference.
_AMBIGUOUS_ALIASES = {
    "united": "man united",
    "city": "man city",
}

# Words that may sit right before a bare "United"/"City" without making it a club's suffix
# ("vs United", "is City") -- as opposed to a club-name word ("Sheffield United").
# fmt: off
_ALIAS_STOPWORDS = frozenset(
    {
        "vs", "v", "versus", "against", "and", "or", "the", "a", "an", "is", "are",
        "was", "were", "how", "hows", "will", "for", "about", "of", "to", "beat",
        "play", "playing", "between", "with", "predicted", "score", "on", "at",
        "this", "that", "do", "does", "did", "who", "whos", "what", "whats",
    }
)
# fmt: on

_STOP = {"fc", "afc", "cf", "real", "the", "de", "city", "united", "town", "club"}

# Ordinary question words that are also surnames ("best young players" -> Ashley Young).
# They match a player only when the player's full name is typed, never as a bare surname.
_COMMON_WORDS = frozenset(
    {
        "young", "youngest", "older", "oldest", "rising", "stars", "talent", "future",
        "world", "great", "greatest", "goals", "scorer", "player", "players", "season",
        "league", "striker", "match", "games", "table", "early", "little", "about",
    }
)  # fmt: skip


def _norm(text: str) -> str:
    """Light normalization for both questions and names: lowercase, fold accents, drop
    punctuation -- but KEEP every word.

    The team-name normalizer is too aggressive here: it strips stopwords ("of", "the") and
    splits "who's" into "who s", which breaks keyword matching on a full sentence. This
    folds "Mbappé"->"mbappe" and "who's"->"whos" while leaving the sentence structure
    intact, so intent keywords survive and entity names still match.
    """
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))  # fold accents
    text = text.lower().replace("'", "").replace("\u2019", "")  # straight and smart apostrophes
    text = re.sub(r"[^a-z0-9 ]+", " ", text)  # other punctuation -> space
    return re.sub(r"\s+", " ", text).strip()


def answer(
    question: str,
    analytics_db: Path,
    live_db: Path | None = None,
    context: ConversationContext | None = None,
) -> Reply:
    """Route a question to an intent handler and answer it from the local store.

    `context` is the previous turn's state (from the last `Reply.context`); when given, a bare
    follow-up is expanded with the remembered team/league before routing, and the returned
    `Reply` carries the updated context for the next turn. Passing no context (the default)
    makes each call fully independent, as it was -- so every existing caller is unchanged.
    """
    q = _norm(question)
    if not q:
        reply = _help()
        reply.intent = "help"
        return reply
    if not Path(analytics_db).exists():
        return Reply(
            "I don't have any data loaded yet. Head to the **Home** page to download "
            "some — no terminal needed.",
            intent="no_data",
        )
    q = _expand_derbies(q)
    q = _augment_with_context(q, _relevant_context(q, analytics_db, context))
    reply = _route(q, analytics_db, live_db)
    reply.context = _capture_context(q, analytics_db, context)
    return reply


def _intent_handlers() -> tuple[Callable[[str, Path, Path | None], Reply | None], ...]:
    """Every intent handler, in routing priority order."""
    return (
        _intent_help,
        _intent_compare,
        _intent_team_compare,
        _intent_league_compare,
        _intent_season_compare,
        _intent_h2h,
        _intent_match_centre,
        _intent_live,
        _intent_recent_results,
        _intent_forecast,
        _intent_track_record,
        _intent_model,
        _intent_value,
        _intent_honours,
        _intent_scout,
        _intent_similar_players,
        _intent_match_log,
        _intent_availability,
        _intent_squad,
        _intent_scoring,
        _intent_top_scorers,
        _intent_player,
        _intent_title_odds,
        _intent_underlying,
        _intent_records,
        _intent_improvement,
        _intent_defence,
        _intent_form,
        _intent_standings,
        _intent_fixtures,
        _intent_team,
    )


def intent_names() -> list[str]:
    """Every intent `Reply.intent` can carry for an answered question, plus the fallback."""
    return [h.__name__.removeprefix("_intent_") for h in _intent_handlers()] + ["fallback"]


def _route(q: str, analytics_db: Path, live_db: Path | None) -> Reply:
    """Try each intent in priority order; the first that claims the question answers it."""
    for handler in _intent_handlers():
        reply = handler(q, analytics_db, live_db)
        if reply is not None:
            reply.intent = handler.__name__.removeprefix("_intent_")
            return reply
    reply = _fallback(q, analytics_db)
    reply.intent = "fallback"
    return reply


# --- conversation context ----------------------------------------------------

_TEAM_PRONOUN = re.compile(r"\b(they|them|their|theyre|it|its|that team|this team|same team)\b")


def _relevant_context(
    q: str, analytics_db: Path, context: ConversationContext | None
) -> ConversationContext | None:
    """The context without its league, when the question names a club that isn't in that
    league: after a Premier League question, "HamKam form" is about HamKam's own league. A
    league the club does play in still carries over (Arsenal, after a Champions League one)."""
    if context is None or context.division is None or _mentions_league(q):
        return context
    with AnalyticsDB(analytics_db) as adb:
        loaded = _loaded_divisions(adb)
        named = _resolve_teams(q, _team_index(adb, loaded))
        if not named or context.division not in loaded:
            return context
        played = adb.league_table(loaded[context.division], context.division)
    members = {_norm(row.team) for row in played}
    if any(_norm(display) in members for display, _div, _season in named):
        return context
    return replace(context, division=None)


def _augment_with_context(q: str, context: ConversationContext | None) -> str:
    """Expand a bare follow-up with the previous turn's entities before routing.

    Two conservative carries: a team pronoun ("their", "them", "they") pulls the last team(s)
    back in by name, and a question that names no league at all inherits the last one. Nothing
    is added when the follow-up already names its own team or league, so an explicitly named
    entity always wins over the remembered one.
    """
    if context is None:
        return q
    extra: list[str] = []
    if context.teams and _TEAM_PRONOUN.search(q):
        extra.extend(_norm(display) for display, _div, _season in context.teams)
    if context.division and not _mentions_league(q):
        alias = _DIVISION_PRIMARY_ALIAS.get(context.division)
        if alias:
            extra.append(alias)
    return f"{q} {' '.join(extra)}" if extra else q


def _mentions_league(q: str) -> bool:
    """Whether the question names any league by alias, so context won't override an explicit one."""
    return any(alias in q for alias in _LEAGUE_ALIASES)


def _capture_context(
    q: str, analytics_db: Path, prev: ConversationContext | None
) -> ConversationContext:
    """The conversation state after this turn: the team(s) and league it resolved, falling back
    to the previous turn's whenever this one named none -- so a chain of pronoun follow-ups keeps
    its subject. Never raises: context is a convenience, so a failure here just carries `prev`.
    """
    try:
        with AnalyticsDB(analytics_db) as adb:
            loaded = _loaded_divisions(adb)
            if not loaded:
                return prev or ConversationContext()
            teams = tuple(_resolve_teams(q, _team_index(adb, loaded)))
            named_div = _resolve_league(q, loaded)
            if named_div is not None:
                division: str | None = named_div
                seasons = [s for s, d, _n in adb.seasons_loaded() if d == named_div]
                season: str | None = _resolve_season(q, seasons) or loaded.get(named_div)
            elif teams:
                division, season = teams[0][1], teams[0][2]
            else:
                division = prev.division if prev else None
                season = prev.season if prev else None
    except Exception:
        return prev or ConversationContext()
    return ConversationContext(
        teams=teams or (prev.teams if prev else ()),
        division=division,
        season=season,
    )


# --- entity resolution -------------------------------------------------------


def _loaded_divisions(adb: AnalyticsDB) -> dict[str, str]:
    """{division: latest_season} for divisions with results, newest season each.

    Newest by chronology, not string order -- a 1990s code like "9900" is lexically larger
    than "2526" but chronologically older.
    """
    out: dict[str, str] = {}
    for season, division, _n in adb.seasons_loaded():
        if division not in out or season_sort_key(season) > season_sort_key(out[division]):
            out[division] = season
    return out


def _resolve_league(q: str, loaded: dict[str, str]) -> str | None:
    """A division mentioned in the question (by name or nickname), if it's loaded.

    Longest alias first, so 'bundesliga 2' resolves to D2 rather than matching 'bundesliga'.
    """
    for alias in sorted(_LEAGUE_ALIASES, key=len, reverse=True):
        division = _LEAGUE_ALIASES[alias]
        if alias in q and division in loaded:
            return division
    return None


def _default_league(loaded: dict[str, str]) -> str | None:
    for preferred in ("E0", "SP1", "D1", "I1", "F1", "E1", "USA"):
        if preferred in loaded:
            return preferred
    return next(iter(loaded), None)


def _season_years(code: str) -> tuple[int, int]:
    """(start_year, end_year) for a season code: European halves span two years, calendar one."""
    if len(code) == 4 and code.isdigit():
        first, second = int(code[:2]), int(code[2:])
        if (first + 1) % 100 == second:
            start = (1900 if first >= 90 else 2000) + first
            return start, start + 1
    try:
        return int(code), int(code)
    except ValueError:
        return 0, 0


def _resolve_season(q: str, seasons: list[str]) -> str | None:
    """A loaded season the question refers to (year, 'last season', ...), else None for default."""
    if not seasons:
        return None
    ordered = sorted(seasons, key=season_sort_key)  # oldest -> newest
    if re.search(r"\blast season\b", q):
        return ordered[-2] if len(ordered) >= 2 else ordered[-1]
    if re.search(r"\b(this season|current|currently|right now)\b", q):
        return ordered[-1]
    # explicit range e.g. 2003/04, 03/04 (normalisation turns the slash into a space)
    m = re.search(r"\b(\d{2}(?:\d{2})?)[\s/-]+(\d{2}(?:\d{2})?)\b", q)
    if m:
        a2, b2 = int(m.group(1)[-2:]), int(m.group(2)[-2:])
        if (a2 + 1) % 100 == b2:  # consecutive halves -> a European season range
            end = (1900 if b2 >= 90 else 2000) + b2
            for s in seasons:
                if _season_years(s)[1] == end:
                    return s
    # a bare year: prefer the season ENDING that year (when a title is awarded), then starting it
    for ym in re.findall(r"\b(?:19|20)\d{2}\b", q):
        year = int(ym)
        for s in seasons:
            if _season_years(s)[1] == year:
                return s
        for s in seasons:
            if _season_years(s)[0] == year:
                return s
    return None


def _league_and_season(q: str, adb: AnalyticsDB, loaded: dict[str, str]) -> tuple[str | None, str]:
    """Resolve both the division and the season the question asks about (default: latest).

    A league named in the question wins, then the league of the first club it names, and only
    then the default. Without the club step "HamKam form" answered with the Premier League's."""
    division = _resolve_league(q, loaded)
    if division is None:
        named = _resolve_teams(q, _team_index(adb, loaded))
        division = named[0][1] if named else _default_league(loaded)
    if division is None:
        return None, ""
    seasons = [s for s, d, _n in adb.seasons_loaded() if d == division]
    return division, (_resolve_season(q, seasons) or loaded[division])


def _team_index(adb: AnalyticsDB, loaded: dict[str, str]) -> dict[str, tuple[str, str, str]]:
    """{normalized team name: (display, division, season)} across each league's latest season.

    Domestic leagues are indexed before cup competitions, so a club that plays in both maps
    to its league (Real Madrid -> La Liga), never to a cup it also appeared in.
    """
    index: dict[str, tuple[str, str, str]] = {}
    for division, season in sorted(loaded.items(), key=lambda kv: kv[0] in _CUP_DIVISIONS):
        for outcome in adb.outcomes_for(season, division):
            for display in (outcome.home, outcome.away):
                index.setdefault(_norm(display), (display, division, season))
    return index


def _resolve_teams(q: str, index: dict[str, tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    """Teams named in the question, in the order they appear (so 'A vs B' keeps A, B)."""
    aliased = q
    for alias, canonical in _TEAM_ALIASES.items():
        if alias in q:
            aliased = f"{aliased} {canonical}"
    hits: dict[str, tuple[int, tuple[str, str, str]]] = {}
    consumed: list[tuple[int, int]] = []  # spans of real club names within the question
    for norm_name in sorted(index, key=len, reverse=True):  # longest first, so 'man city' wins
        if not norm_name:
            continue
        # Whole-word match, so a short club name never matches inside a longer word
        # ("Aris" must not fire on "Paris", "Inter" not on "Internacional"). The optional
        # trailing "s" keeps possessives working ("Arsenal's" normalises to "arsenals").
        m = re.search(rf"\b{re.escape(norm_name)}s?\b", aliased)
        display = index[norm_name][0]
        if m and display not in hits:
            hits[display] = (m.start(), index[norm_name])
            if m.start() < len(q):  # a literal club in the query, not an appended alias
                consumed.append((m.start(), m.end()))
    # Bare "United"/"City" -> the Manchester clubs, but only where the word isn't already
    # part of a real club: inside a resolved name ("Sheffield United"), directly after one
    # (a suffix the index omits, "Newcastle United" stored as "Newcastle"), or trailing a
    # club-name word even for an unloaded side. Otherwise it's the colloquial Manchester ref.
    for alias, canonical in _AMBIGUOUS_ALIASES.items():
        amb_entry = index.get(canonical)
        if amb_entry is None:
            continue
        amb_display = amb_entry[0]
        if amb_display in hits:
            continue
        for am in re.finditer(rf"\b{re.escape(alias)}\b", q):
            start = am.start()
            if any(s <= start < e or (e <= start and not q[e:start].strip()) for s, e in consumed):
                continue
            prev = q[:start].split()
            if prev and prev[-1] not in _ALIAS_STOPWORDS and len(prev[-1]) >= 5:
                continue
            hits[amb_display] = (start, index[canonical])
            break
    return [entry for _pos, entry in sorted(hits.values(), key=lambda pe: pe[0])]


def _team_tokens(adb: AnalyticsDB) -> frozenset[str]:
    """Distinctive words that name a loaded team (len>=5), to stop a club name matching a
    player. A club literally named after a player exists (e.g. a keeper 'Chelsea Ashurst'),
    so a lone 'chelsea' must resolve to the club, not her -- the full player name still wins.
    """
    loaded = _loaded_divisions(adb)
    tokens: set[str] = set()
    for norm in _team_index(adb, loaded):
        tokens.update(w for w in norm.split() if len(w) >= 5)
    return frozenset(tokens)


def _league_words(q: str) -> set[str]:
    """Every word of the question that is part of a league it names ("league of ireland").

    Those words are not a player's surname: "worst defence in League of Ireland" used to
    answer with Stephen Ireland's stats, and Brazil, Holland and German did the same."""
    words: set[str] = set()
    for alias in _LEAGUE_ALIASES:
        if re.search(rf"\b{re.escape(alias)}\b", q):
            words.update(alias.split())
    return words


def _names_in_full(name: str, q: str) -> bool:
    """Whether the question spells out a player's whole (multi-word) name, which beats any
    match on one word of it: "stephen ireland" is not the busiest player called Stephen."""
    return " " in name and f" {name} " in f" {q} "


def _resolve_player(
    q: str, adb: AnalyticsDB, team_tokens: frozenset[str] = frozenset()
) -> str | None:
    """The most prominent player (by minutes) whose name appears in the question.

    StatsBomb stores full legal names ("Lionel Andrés Messi Cuccittini"); users type
    "Messi". So match on the full name OR any distinctive whole-word token (a surname),
    and disambiguate common tokens by picking the player with the most minutes. Tokens that
    are also a loaded club name, or part of a league the question names, are skipped unless the
    full player name is present; a name given in full always wins.
    """
    if adb.player_stats_count() == 0:
        return None
    q_words = set(q.split()) - _league_words(q)
    best, best_rank = None, (False, -1)
    for player, mins in adb.player_minutes():
        name = _norm(player)
        tokens = [
            t
            for t in name.split()
            if len(t) >= 5 and t not in _STOP and t not in _COMMON_WORDS and t not in team_tokens
        ]
        rank = (_names_in_full(name, q), mins)
        if (name in q or any(t in q_words for t in tokens)) and rank > best_rank:
            best, best_rank = player, rank
    return best


def _resolve_players(
    q: str, adb: AnalyticsDB, team_tokens: frozenset[str], limit: int = 2
) -> list[str]:
    """Distinct players named in the question, in the order they appear -- for comparisons.

    Like `_resolve_player` but keeps every match, ordered by first mention (ties broken by
    minutes), so 'compare Messi and Ronaldo' yields both, Messi first.
    """
    if adb.player_stats_count() == 0:
        return []
    q_words = set(q.split()) - _league_words(q)
    # player -> (position, (named in full, minutes))
    found: dict[str, tuple[int, tuple[bool, int]]] = {}
    for player, mins in adb.player_minutes():
        name = _norm(player)
        pos = q.find(name) if name in q else -1
        if pos == -1:
            for t in name.split():
                if (
                    len(t) >= 5
                    and t not in _STOP
                    and t not in _COMMON_WORDS
                    and t not in team_tokens
                    and t in q_words
                ):
                    p = q.find(t)
                    if p != -1 and (pos == -1 or p < pos):
                        pos = p
        if pos != -1:
            found[player] = (pos, (_names_in_full(name, q), mins))
    # One player per mention: "salah" names Mohamed Salah (most minutes), not also Ibrahim
    # Salah -- otherwise one name could fill both sides of a comparison.
    per_mention: dict[int, tuple[str, tuple[bool, int]]] = {}
    for player, (pos, rank) in found.items():
        if pos not in per_mention or rank > per_mention[pos][1]:
            per_mention[pos] = (player, rank)
    return [per_mention[pos][0] for pos in sorted(per_mention)[:limit]]


# --- intents -----------------------------------------------------------------

_EXAMPLES = [
    "What's the predicted score for Arsenal vs Chelsea?",
    "Tell me about Liverpool",
    "Who's top of the Premier League?",
    "Who has won the most titles?",
    "Compare Messi and Ronaldo",
    "How accurate is your model?",
    "Top scorers in La Liga",
    "How is Man City's form?",
]


def _help() -> Reply:
    return Reply(
        "I'm your football assistant — I answer questions from the data you've loaded, "
        "no typing commands. Try one of these:\n\n" + "\n".join(f"- {e}" for e in _EXAMPLES),
        suggestions=_EXAMPLES[:4],
    )


def _intent_help(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    if re.search(r"\b(help|what can you|what do you|who are you|hello|hey|examples?)\b", q):
        return _help()
    return None


# Every match forecast says how it compares with the market. Walk-forward over ~95,000
# matches in 18 divisions (2026-10-06), this model's log loss is ~0.013 above the vig-free
# closing odds -- about 1% worse; see forecast-model-quality notes in data.py.
MARKET_CAVEAT = (
    "Bookmakers' closing odds are still sharper: across ~95,000 past matches this model "
    "scores about 1% worse than them, so treat it as a second opinion."
)


def _intent_forecast(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    triggers = re.search(
        r"\b(vs|versus|beat|predict|forecasts?|prediction|wins?|winner|odds"
        r"|scoreline|score|result|chances?)\b",
        q,
    )
    if not triggers and " v " not in f" {q} ":
        return None
    with AnalyticsDB(analytics_db) as adb:
        loaded = _loaded_divisions(adb)
        if not loaded:
            return None
        index = _team_index(adb, loaded)
    teams = _resolve_teams(q, index)
    by_div: dict[str, list[tuple[str, str]]] = {}
    for display, division, season in teams:
        by_div.setdefault(division, []).append((display, season))
    pair = next(((d, t) for d, t in by_div.items() if len(t) >= 2), None)
    if pair is None and len(teams) >= 2:
        return _cross_league_forecast(teams[0], teams[1], analytics_db)
    if pair is None and re.search(r"\b(winner|win the|title|champions?)\b", q):
        return None  # "predict the bundesliga winner" is a title question, not a match
    if pair is None:
        # A clear match-forecast ask ("match forecasts", "predict Arsenal") but not two
        # teams -> guide, rather than falling through to a blank "I'm not sure".
        if re.search(r"\b(predict|forecasts?|prediction|scoreline)\b", q) or " vs " in f" {q} ":
            return Reply(
                "To forecast a match, name two teams — e.g. **Arsenal vs Chelsea**. "
                "For upcoming real fixtures, ask for **fixtures**.",
                suggestions=["Arsenal vs Chelsea, who wins?", "Show upcoming fixtures"],
            )
        return None

    from soccer.dashboard.data import (
        availability_adjusted_slate,
        forecast_explanation,
        forecast_model_version,
        forecast_slate,
        format_missing,
        market_line,
    )

    division, (home_e, away_e) = pair[0], pair[1][:2]
    home, away = home_e[0], away_e[0]
    season = home_e[1]
    # PL only: when current team news materially moves the number, fold it in as a prior and
    # show it against the base model. Reuses the adjusted call's own raw slate, so the model is
    # fit once, not twice. Non-PL or nobody-flagged -> None, and we fall back to the plain slate.
    adjusted = (
        availability_adjusted_slate(analytics_db, live_db, season, division, home, away)
        if live_db is not None and Path(live_db).exists()
        else None
    )
    slate = (
        adjusted.raw
        if adjusted is not None
        else forecast_slate(analytics_db, season, division, home, away)
    )
    if slate is None:
        return None
    res = {m.name: m.probability for m in slate.result}
    x, y, p0 = slate.most_likely_score
    others = ", ".join(f"{a}-{b} ({p:.0%})" for a, b, p in slate.correct_scores[1:3])
    over = next(o for o in slate.over_under if o.line == 2.5).over
    btts = next(m.probability for m in slate.btts if m.name == "Yes")
    lead = max(res, key=lambda k: res[k])
    text = (
        f"**{home} vs {away}** ({division_name(division)})\n\n"
        f"- Expected goals: {home} **{slate.home_expected:.1f}**, "
        f"{away} **{slate.away_expected:.1f}**\n"
        f"- {home} win **{res[home]:.0%}** · draw **{res['Draw']:.0%}** · "
        f"{away} win **{res[away]:.0%}**\n"
        f"- Over 2.5 goals **{over:.0%}** · both teams score **{btts:.0%}**\n"
        f"- Likeliest scoreline {x}-{y} ({p0:.0%}), then {others} — but no single score is "
        "likely; the expected goals and win odds are the real read"
    )
    expl = forecast_explanation(analytics_db, season, division, home, away)
    if expl is not None:
        hf, af = expl.home_factor, expl.away_factor
        # The model is multiplicative, so the numbers below multiply out to the expected goals.
        text += (
            f"\n- Why: a home side here averages {expl.league_home_avg:.2f} goals; "
            f"{hf.name}'s attack ×{hf.attack:.2f} and {af.name}'s defence "
            f"×{1 / af.solidity:.2f} make **{expl.home_xg:.2f}**. Away sides average "
            f"{expl.league_away_avg:.2f}; {af.name}'s attack ×{af.attack:.2f} and "
            f"{hf.name}'s defence ×{1 / hf.solidity:.2f} make **{expl.away_xg:.2f}** "
            "(×1 = league average; a defence above 1 concedes more)"
        )
        text += f"\n\n{expl.summary} (confidence: {expl.confidence.lower()})"
    else:
        text += (
            f"\n\nModel leans **{lead if lead != 'Draw' else 'a draw'}**. Directional, not advice."
        )
    line = market_line(analytics_db, division, home, away)
    if line is not None:
        mh, md, ma = line.probs
        text += (
            f"\n\nBookmakers ({line.book}, {line.match_date:%d %b}): {home} **{mh:.0%}** · "
            f"draw **{md:.0%}** · {away} **{ma:.0%}** — where it differs from the model, the "
            "market has been the better guide"
        )
    text += f"\n\n_{MARKET_CAVEAT} Model {forecast_model_version()}._"
    if adjusted is not None:
        adj_res = {m.name: m.probability for m in adjusted.adjusted.result}
        # One more decimal than the headline numbers above: team-news nudges are individually
        # small (a handful of percentage points at most, per the bounded attack/leak factors),
        # and at the headline's whole-percent rounding the before/after often lands on the same
        # displayed number even though the underlying probability genuinely moved -- which reads
        # as "this feature does nothing" rather than as a real, if modest, adjustment.
        result_line = (
            f"- {home} win {res[home]:.1%} → **{adj_res[home]:.1%}** · "
            f"draw {res['Draw']:.1%} → **{adj_res['Draw']:.1%}** · "
            f"{away} win {res[away]:.1%} → **{adj_res[away]:.1%}**"
        )
        xg_line = (
            f"- Expected goals: {home} {slate.home_expected:.2f} → "
            f"**{adjusted.adjusted.home_expected:.2f}**, {away} {slate.away_expected:.2f} → "
            f"**{adjusted.adjusted.away_expected:.2f}**"
        )
        # Even at the extra decimal, a small enough nudge can still round away to nothing --
        # showing a "such-and-such player is out" block that then displays no visible change
        # at all is worse than not mentioning it, so skip the whole block rather than that.
        visibly_moved = (
            f"{res[home]:.1%}" != f"{adj_res[home]:.1%}"
            or f"{res['Draw']:.1%}" != f"{adj_res['Draw']:.1%}"
            or f"{res[away]:.1%}" != f"{adj_res[away]:.1%}"
            or f"{slate.home_expected:.2f}" != f"{adjusted.adjusted.home_expected:.2f}"
            or f"{slate.away_expected:.2f}" != f"{adjusted.adjusted.away_expected:.2f}"
        )
        if visibly_moved:
            news = [
                f"\n**Adjusted for team news** ({adjusted.news_label}) — a heuristic prior on "
                "injuries and suspensions, not a backtested edge:"
            ]
            if adjusted.home_adj.is_material:
                news.append(f"- {home} without {format_missing(adjusted.home_adj)}")
            if adjusted.away_adj.is_material:
                news.append(f"- {away} without {format_missing(adjusted.away_adj)}")
            news.append(result_line)
            news.append(xg_line)
            text += "\n" + "\n".join(news)
    with AnalyticsDB(analytics_db) as adb:
        through = adb.latest_result_date(division)
    if through is not None:
        text += f"\n\n_Based on results through {through.day} {through:%b %Y}._"
    return Reply(
        text,
        suggestions=[
            f"{home} vs {away} head to head",
            f"How is {home}'s form?",
        ],
        chart={
            "kind": "result_bar",
            "data": [
                {"outcome": home, "pct": round(100 * res[home])},
                {"outcome": "Draw", "pct": round(100 * res["Draw"])},
                {"outcome": away, "pct": round(100 * res[away])},
            ],
        },
    )


_AVAIL_KW = re.compile(
    r"\binjur(?:y|ies|ed)\b|\bfit(?:ness)?\b|\bunfit\b|\bavailab(?:le|ility)\b"
    r"|\bdoubt(?:ful)?\b|\bsuspen(?:ded|sion)\b|team news|injury news"
    r"|whos out\b|who is out\b|\bruled out\b|out injured|\bsidelined\b|\bknock\b"
)


def _short(text: str | None, limit: int = 72) -> str:
    """Trim a news blurb to one tidy line for a table cell."""
    if not text:
        return "—"
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _find_availability_for_player(rows: list[AvailabilityRow], q: str) -> AvailabilityRow | None:
    """The stored player a fitness question names, if any -- longest whole-word match wins."""
    best: AvailabilityRow | None = None
    best_len = 0
    for row in rows:
        for name in (row.full_name, row.player):
            n = _norm(name or "")
            if len(n) < 3 or len(n) <= best_len:
                continue
            # Whole-word (optional possessive 's'), so a short surname never matches mid-word.
            if re.search(rf"\b{re.escape(n)}s?\b", q):
                best, best_len = row, len(n)
    return best


def _flagged_names(live_db: Path | None, display: str) -> list[str]:
    """Injured / suspended / doubtful players for a club, for the dossier's team-news line.

    Empty when there's no live store, no availability loaded, or the club has none flagged.
    """
    if live_db is None or not Path(live_db).exists():
        return []
    from soccer.domain.availability import AvailabilityStore
    from soccer.storage.live_db import LiveDB

    with LiveDB(live_db) as db:
        store = AvailabilityStore(db)
        if store.count() == 0:
            return []
        return [r.player for r in store.flagged_for_team(normalize_name(display))]


def _intent_availability(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    """Injury / suspension / availability news: 'who's injured at Arsenal', 'is Saka fit',
    'Premier League injury news'. Premier League only (FPL), and honest about that scope.

    Reads the ephemeral availability the **Update injuries** action caches in the live store,
    keyed by the same reconciled club name every other intent resolves to.
    """
    if not _AVAIL_KW.search(q):
        return None

    _no_data = Reply(
        "I don't have injury data loaded. Go to **Home → Update injuries** to pull current "
        "team news (Premier League only, via FPL — off by default; see the note there).",
        suggestions=["Update injuries", "Who is in form?"],
    )
    if live_db is None or not Path(live_db).exists():
        return _no_data

    with AnalyticsDB(analytics_db) as adb:
        loaded = _loaded_divisions(adb)
        named = _resolve_teams(q, _team_index(adb, loaded)) if loaded else []

    from soccer.domain.availability import AvailabilityStore
    from soccer.storage.live_db import LiveDB

    with LiveDB(live_db) as db:
        store = AvailabilityStore(db)
        if store.count() == 0:
            return _no_data

        if named:  # a club is named -> that club's team news
            display = named[0][0]
            roster = store.for_team(normalize_name(display))
            if not roster:
                return Reply(
                    f"I only hold Premier League availability (from FPL), and I don't have team "
                    f"news for **{display}**.",
                    suggestions=["Premier League injury news", f"Tell me about {display}"],
                )
            flagged = [r for r in roster if r.is_flagged]
            if not flagged:
                return Reply(
                    f"**{display}** have a clean bill of health — no injuries, suspensions or "
                    f"doubts flagged.",
                    suggestions=[f"{display} squad", f"Tell me about {display}"],
                )
            rows = [
                {"Player": r.player, "Status": r.label, "News": _short(r.news)} for r in flagged
            ]
            worst = flagged[0]
            return Reply(
                f"**{display}** team news — **{len(flagged)}** flagged "
                f"({worst.player} {worst.label.lower()}).",
                table=rows,
                suggestions=[f"{display} squad", "Premier League injury news"],
            )

        player = _find_availability_for_player(store.for_source("fpl"), q)
        if player is not None:
            if not player.is_flagged:
                return Reply(
                    f"**{player.player}** ({player.team}) is **available** — no injury flag.",
                    suggestions=[f"{player.team} injuries", f"{player.team} squad"],
                )
            tail = f" — {_short(player.news)}" if player.news else ""
            return Reply(
                f"**{player.player}** ({player.team}) is **{player.label.lower()}**{tail}.",
                suggestions=[f"{player.team} injuries", f"{player.team} squad"],
            )

        flagged = store.flagged(limit=40)

    if not flagged:
        return Reply(
            "No injuries, suspensions or doubts are flagged across the Premier League right now.",
            suggestions=["Who is in form?", "Show all upcoming fixtures"],
        )
    rows = [
        {"Player": r.player, "Team": r.team, "Status": r.label, "News": _short(r.news, 56)}
        for r in flagged[:12]
    ]
    more = f" Showing the first 12 of {len(flagged)}." if len(flagged) > 12 else ""
    return Reply(
        f"**Premier League team news** — **{len(flagged)}** players flagged (injuries, "
        f"suspensions and doubts).{more}",
        table=rows,
        suggestions=["Arsenal injuries", "Who is in form?"],
    )


_SQUAD_KW = re.compile(
    r"\bsquad\b|\broster\b|\bline[- ]?up\b|who plays for|players (?:for|at|in|of)\b"
)
# Buckets align with analytics_db._position_rank: 0 keeper, 1 defence, 2 midfield, 3 forward.
_SQUAD_POS_LABELS = ("GK", "DEF", "MID", "FWD", "")


def _intent_squad(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    """A club's current roster: 'squad for Arsenal', 'who plays for Man City', 'Wolves squad'.

    Looks up by `normalize_name(display)` (not the assistant's lighter `_norm`), because that
    is the exact key `update_squads` stored the roster under -- the two normalizers diverge on
    punctuation ("Nott'm Forest"), so only this one joins.
    """
    if not _SQUAD_KW.search(q):
        return None
    with AnalyticsDB(analytics_db) as adb:
        loaded = _loaded_divisions(adb)
        if not loaded:
            return None
        named = _resolve_teams(q, _team_index(adb, loaded))
        if not named:
            return None
        display = named[0][0]
        squad = adb.squad_for(normalize_name(display))
        have_any = adb.squad_count() > 0
    if not squad:
        if not have_any:
            return Reply(
                "I don't have squads loaded yet. Go to **Home → Update squads** to pull "
                "every club's current roster (needs a free football-data.org token)."
            )
        return Reply(
            f"I don't have a squad loaded for **{display}** yet — try **Home → Update "
            f"squads**, or check the club name.",
            suggestions=[f"Tell me about {display}"],
        )
    counts = [0, 0, 0, 0, 0]
    for member in squad:
        counts[_position_rank(member.position)] += 1
    breakdown = ", ".join(f"{counts[i]} {_SQUAD_POS_LABELS[i]}" for i in range(4) if counts[i])
    rows = [
        {
            "Pos": member.position or "—",
            "Player": member.player,
            "Nat": member.nationality or "—",
            "Age": member.age if member.age is not None else "—",
        }
        for member in squad
    ]
    return Reply(
        f"**{display}** squad — **{len(squad)}** players ({breakdown}).",
        table=rows,
        suggestions=[f"Tell me about {display}", f"{display} fixtures"],
    )


def _intent_top_scorers(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    if not re.search(
        r"top scorer|scorers?|most goals|golden boot|leading scorer|goalscorer"
        r"|best (striker|forward|player|playmaker|passer|creator|midfielder)"
        r"|most assists|player of the (season|year)|goal contributions|most creative",
        q,
    ):
        return None
    if re.search(r"playmaker|assist|passer|creator|creative|key pass", q):
        order = "assists"
    elif re.search(r"best player|player of the|contribution|goals and assists", q):
        order = "contributions"
    else:
        order = "goals"
    if re.search(r"this season|current season|so far this (season|year)|right now", q):
        return _current_season_scoring(q, analytics_db)
    club = _named_club(q, analytics_db)
    with AnalyticsDB(analytics_db) as adb:
        if club is not None:
            # "Top scorer for Arsenal": only that club's players -- never the archive's
            # overall leader under a club's name.
            token = _norm(club).split()[0]
            mine = [
                p
                for p in adb.player_profiles(limit=200, min_minutes=1, order="goals")
                if token in _norm(p.team)
            ]
            if not mine:
                return Reply(
                    f"I have no player data for **{club}** — player stats come from "
                    "StatsBomb's free historical archive (selected competitions and seasons), "
                    "not the current season."
                )
            lead = mine[0]
            return Reply(
                f"**{club}'s top scorer** in the loaded historical archive: **{lead.player}** "
                f"with **{lead.goals}** goals ({lead.team}). Not the current season.",
                table=[
                    {"Player": p.player, "Team": p.team, "Goals": p.goals, "Assists": p.assists}
                    for p in mine[:8]
                ],
            )
        if adb.player_stats_count() == 0:
            return Reply(
                "I don't have per-player data loaded yet. Go to "
                "**Home → Add player data** to add some."
            )
        competition = _resolve_statsbomb_competition(q, adb)
        profiles = adb.player_profiles(
            limit=8, min_minutes=270, order=order, competition=competition
        )
    if not profiles:
        return None
    scope = f" in {competition}" if competition else ""
    rows = [
        {
            "Player": p.player,
            "Team": p.team,
            "Goals": p.goals,
            "Assists": p.assists,
            "xG": round(p.xg, 1),
        }
        for p in profiles
    ]
    lead = profiles[0]
    if order == "assists":
        headline = (
            f"**Top playmakers{scope}** — {lead.player} leads with "
            f"**{lead.assists} assists** (xA {lead.xa:.1f})."
        )
    elif order == "contributions":
        headline = (
            f"**Best players{scope}** by goal involvement — {lead.player} leads with "
            f"**{lead.goal_contributions}** ({lead.goals}G, {lead.assists}A)."
        )
    else:
        headline = (
            f"**Top scorers{scope}** — {lead.player} leads with "
            f"**{lead.goals} goals** (xG {lead.xg:.1f})."
        )
    # The free player-level data (StatsBomb) is a fixed historical archive, so this is always
    # pooled across every loaded season. "This season" questions never reach here -- see
    # _current_season_scoring.
    caveat = " All-time across every loaded historical season, not the current one."
    return Reply(
        headline + caveat,
        table=rows,
        suggestions=[f"Tell me about {lead.player}", "Who is the best playmaker?"],
    )


def _current_season_scoring(q: str, analytics_db: Path) -> Reply | None:
    """'Most goals this season': say plainly that per-player data can't answer it, then answer
    what the results can -- the highest-scoring teams this season. Leading with an all-time
    archive leader (and a caveat after) read as a confident wrong answer."""
    with AnalyticsDB(analytics_db) as adb:
        loaded = _loaded_divisions(adb)
        division, season = _league_and_season(q, adb, loaded)
        if division is None:
            return None
        table = adb.league_table(season, division)
    if not table:
        return None
    ranked = sorted(table, key=lambda r: (-r.goals_for, r.played))
    rows = [
        {
            "Team": r.team,
            "P": r.played,
            "Goals": r.goals_for,
            "Per game": round(r.goals_for / max(r.played, 1), 2),
        }
        for r in ranked[:8]
    ]
    top = ranked[0]
    return Reply(
        "I can't name this season's top **player** scorers — the free player-level data "
        "(StatsBomb) is a historical archive with no current-season coverage. What I can "
        f"tell you: the highest-scoring **team** in {division_name(division)} "
        f"{season_label(season)} is **{top.team}** with **{top.goals_for}** in {top.played}.",
        table=rows,
        suggestions=["All-time top scorers", f"{division_name(division)} table"],
    )


def _resolve_statsbomb_competition(q: str, adb: AnalyticsDB) -> str | None:
    comps = {c.lower(): c for c, _n in adb.competitions_loaded()}
    for low, display in comps.items():
        if low in q:
            return display
    # league nickname -> StatsBomb competition name
    for alias, comp in {
        "premier league": "Premier League",
        "prem": "Premier League",
        "la liga": "La Liga",
        "serie a": "Serie A",
        "bundesliga": "1. Bundesliga",
        "ligue 1": "Ligue 1",
        "world cup": "FIFA World Cup",
    }.items():
        if alias in q and comp.lower() in comps:
            return comps[comp.lower()]
    return None


def _intent_player(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    with AnalyticsDB(analytics_db) as adb:
        player = _resolve_player(q, adb, _team_tokens(adb))
        if player is None:
            return None
        profile = adb.player_profile(player)
    if profile is None:
        return None
    text = (
        f"**{profile.player}** — {profile.team}"
        f"{' · ' + profile.position if profile.position else ''}\n\n"
        f"- {profile.matches} matches, {profile.minutes} minutes\n"
        f"- **{profile.goals} goals** (xG {profile.xg:.1f}) · **{profile.assists} assists** "
        f"(xA {profile.xa:.1f})\n"
        f"- {profile.key_passes} key passes · {profile.pass_pct:.0f}% passing · "
        f"{profile.progressive_passes + profile.progressive_carries} progressive actions\n"
        f"- Defending: {profile.tackles} tackles, {profile.interceptions} interceptions"
    )
    if profile.xt:  # zero only when no event actions are loaded (see `soccer rebuild-xt`)
        text += (
            f"\n- Threat added (xT) **{profile.per90(profile.xt):.2f} per 90** — how much the "
            "player's passes and carries raise the chance of a goal"
        )
    from soccer.dashboard.data import player_percentiles

    # The comparison point: the player's rank among everyone with enough minutes loaded.
    ranks = player_percentiles(analytics_db, profile.player, min_minutes=PEER_MIN_MINUTES)
    if ranks:
        best = sorted(ranks, key=lambda m: -m.percentile)[:3]
        text += (
            f"\n- Best ranks against every player with {PEER_MIN_MINUTES}+ minutes: "
            + ", ".join(f"{m.label} ({_percentile_phrase(m.percentile)})" for m in best)
        )
    text += (
        "\n\n_Player stats come from StatsBomb's free historical archive (selected "
        "competitions and seasons), not the current season._"
    )
    return Reply(text, suggestions=["Top scorers", f"Who plays like {profile.player}?"])


PEER_MIN_MINUTES = 200  # the percentile pool, as on the Players page


def _percentile_phrase(percentile: float) -> str:
    """92.4 -> 'top 8%'; under the median reads as a plain percentile."""
    top = max(1, round(100 - percentile))
    return f"top {top}%" if percentile >= 50 else f"{percentile:.0f}th percentile"


def _vs_avg(multiplier: float) -> str:
    """A strength multiplier as a readable deviation: 1.2 -> '20% above average'."""
    d = multiplier - 1.0
    return f"{abs(d):.0%} {'above' if d >= 0 else 'below'} average"


def _intent_compare(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    if not re.search(r"\bcompare\b|\bvs\b|\bversus\b|\bbetter\b|compared to", q):
        return None
    with AnalyticsDB(analytics_db) as adb:
        if adb.player_stats_count() == 0:
            return None
        names = _resolve_players(q, adb, _team_tokens(adb), limit=2)
        maybe_profiles = [adb.player_profile(n) for n in names]
    profiles = [p for p in maybe_profiles if p is not None]
    if len(profiles) == 1:
        missing = _unresolved_name(q, profiles[0].player)
        if missing:
            return Reply(
                f"I have **{profiles[0].player}**, but no player matching **{missing}** in the "
                "loaded data — player stats come from StatsBomb's free historical archive, "
                "which covers selected competitions and seasons only.",
                suggestions=[f"Tell me about {profiles[0].player}", "Top scorers"],
            )
    if len(profiles) < 2:
        return None
    a, b = profiles[0], profiles[1]
    rows = [
        {"Metric": m, a.player: av, b.player: bv}
        for m, av, bv in (
            ("Matches", a.matches, b.matches),
            ("Goals", a.goals, b.goals),
            ("Assists", a.assists, b.assists),
            ("xG", round(a.xg, 1), round(b.xg, 1)),
            ("xA", round(a.xa, 1), round(b.xa, 1)),
            ("Key passes", a.key_passes, b.key_passes),
            ("Pass %", round(a.pass_pct), round(b.pass_pct)),
            ("xT per 90", round(a.per90(a.xt), 2), round(b.per90(b.xt), 2)),
        )
    ]
    return Reply(
        f"**{a.player}** vs **{b.player}** — {a.goals}G/{a.assists}A vs "
        f"{b.goals}G/{b.assists}A over {a.matches} and {b.matches} matches loaded.",
        table=rows,
        suggestions=[f"Tell me about {a.player}", f"Tell me about {b.player}"],
    )


_COMPARE_FILLER = frozenset(
    [
        "compare",
        "compared",
        "comparison",
        "to",
        "and",
        "with",
        "vs",
        "versus",
        "v",
        "or",
        "better",
        "than",
        "who",
        "is",
        "whos",
        "was",
        "between",
        "stats",
        "statistics",
        "the",
        "a",
        "me",
        "show",
        "player",
        "players",
    ]
)


def _unresolved_name(q: str, found: str) -> str:
    """The words of a comparison left once filler and the resolved player's name are removed --
    i.e. the other name the user typed that matched nobody ("" if nothing is left)."""
    known = set(_norm(found).split())
    rest = [w for w in q.split() if w not in _COMPARE_FILLER and w not in known]
    return " ".join(rest).title()


_TRACK_RECORD = re.compile(
    r"track record|live record|\bledger\b"
    r"|how (accurate|good|reliable|right) (have|has|were|was) (your|the|my|its) "
    r"(predictions?|forecasts?|picks?|tips?)( been)?"
    r"|how (have|did|has) (your|the) (predictions?|forecasts?|picks?) (done|do|gone|go|performed|"
    r"perform|fared)"
    r"|(predictions?|forecasts?) so far|how many (predictions?|forecasts?|games|matches) "
    r"(have you|did you) (got|get|called) right"
)


def _intent_track_record(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    """The live record from the forecast ledger -- what was published before kickoff, graded
    -- as distinct from `_intent_model`'s walk-forward backtest."""
    if not _TRACK_RECORD.search(q):
        return None
    from soccer.config import LEDGER_FILENAME
    from soccer.dashboard.data import live_record
    from soccer.domain.ledger import verdict

    record = live_record(Path(analytics_db).parent / LEDGER_FILENAME, analytics_db, live_db)
    s = record.summary
    lines = ["**Live record** — forecasts published before kickoff, graded on the result.", ""]
    table = None
    if s is not None:
        lines.append(
            f"- Graded: **{s.n}** (from {record.recorded} recorded; "
            f"{record.awaiting} awaiting a result, {record.upcoming} still to play)"
        )
        lines.append(
            f"- Model: log-loss **{s.model.log_loss:.3f}**, RPS **{s.model.rps:.3f}** · base "
            f"rates: log-loss **{s.baseline.log_loss:.3f}**"
        )
        if s.market is not None and s.model_on_odds is not None:
            lines.append(
                f"- On the {s.n_with_odds} with closing odds: model "
                f"**{s.model_on_odds.log_loss:.3f}** vs market **{s.market.log_loss:.3f}** "
                "(lower is better)"
            )
        lines.append("")
        table = [
            {
                "Date": f"{g.entry.kickoff_utc:%Y-%m-%d}",
                "Match": f"{g.entry.home} v {g.entry.away}",
                "Result": f"{g.result.home_goals}-{g.result.away_goals}",
                "Model gave it": f"{g.model[g.actual]:.0%}",
            }
            for g in record.graded[:10]
        ]
    lines.append(verdict(record))
    text = "\n".join(lines)
    if s is None or record.is_small:
        # Too little live history to answer on its own: add what the backtest says.
        backtest = _intent_model(q + " forecast accuracy", analytics_db, live_db)
        if backtest is not None:
            text += "\n\nMeanwhile, the walk-forward backtest:\n\n" + backtest.text
    return Reply(
        text,
        table=table or None,
        suggestions=["How accurate is your model?", "Who will win the league?"],
    )


def _intent_model(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    if not re.search(
        r"how (accurate|reliable)\b|how good (is|are) (your|the) (model|forecast|prediction)"
        r"|model'?s? (accuracy|accurate)|forecast accuracy|accuracy of (your|the)"
        r"|beat the (market|bookies?|book)|can you beat|do you beat|edge over"
        r"|how (do|does) (your|the) (model|forecast)|calibrat|log ?loss|brier|\brps\b|backtest",
        q,
    ):
        return None
    with AnalyticsDB(analytics_db) as adb:
        loaded = _loaded_divisions(adb)
        if not loaded:
            return None
        division, _season = _league_and_season(q, adb, loaded)
        if division is None:
            return None

    from soccer.dashboard.data import forecast_report

    report = forecast_report(analytics_db, division)
    if report is None:
        return Reply(
            "I can only score forecast accuracy where bookmaker odds are loaded, and I don't "
            f"have any for {division_name(division)} yet."
        )
    m, mk = report.model, report.market
    if report.best_weight >= 0.10 and report.blend_beats_market:
        blendline = (
            f"a **{report.best_weight:.0%}** model blend beats the closing line by a hair, "
            "but not enough to clear the bookmaker's margin"
        )
    else:
        blendline = "mixing the model into the market barely moves the needle"
    return Reply(
        f"**Forecast accuracy — {division_name(division)}** "
        f"(walk-forward over {report.n} matches):\n\n"
        f"- Model: RPS **{m.rps:.3f}**, log-loss **{m.log_loss:.3f}**\n"
        f"- Market close: RPS **{mk.rps:.3f}**, log-loss **{mk.log_loss:.3f}** (lower is better)\n"
        f"- Best blend weight on the model: **{report.best_weight:.0%}**\n\n"
        f"Honest read: the market is sharper — {blendline}. There's no exploitable edge on free "
        "public data, so these forecasts are for insight, not betting.",
        suggestions=["Arsenal vs Chelsea, who wins?", "Who will win the league?"],
    )


def _intent_honours(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    if not re.search(
        r"most (league )?titles?|won the most|most successful|most champions|most trophies"
        r"|record (points|for points)|all[ -]?time|hall of fame|how many titles"
        r"|biggest (ever|ever win|win in history)|record (win|victory)",
        q,
    ):
        return None
    with AnalyticsDB(analytics_db) as adb:
        loaded = _loaded_divisions(adb)
        division, _season = _league_and_season(q, adb, loaded)
        if division is None:
            return None

    if division in _CUP_DIVISIONS:
        return _cup_note(division)

    from soccer.dashboard.data import league_history

    hist = league_history(analytics_db, division)
    if hist is None or not hist.title_counts:
        return None
    rows = [{"Team": t, "Titles": n} for t, n in hist.title_counts[:8]]
    leader, count = hist.title_counts[0]
    text = (
        f"**{division_name(division)} — all-time** (loaded {hist.oldest} to {hist.newest}, "
        f"{hist.seasons} seasons)\n\n"
        f"- Most titles: **{leader}** with **{count}**\n"
    )
    if hist.record_points:
        rt, rs, rp = hist.record_points
        text += f"- Record points haul: **{rt}, {rp} pts** ({rs})\n"
    if hist.biggest_wins:
        w = hist.biggest_wins[0]
        text += f"- Biggest win on record: {w['Result']} ({w['Season']})"
    return Reply(
        text,
        table=rows,
        suggestions=["Who will win the league?", "Who is in form?"],
    )


def _intent_team(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    venue = re.search(r"\b(home|away)\b", q)
    if venue and re.search(r"\b(record|form|results?)\b", q):
        reply = _venue_record(q, venue.group(1), analytics_db)
        if reply is not None:
            return reply
    kw = re.search(
        r"tell me about|how (are|is|good|s)\b|hows\b|what about|whats up with|profile of"
        r"|overview|report on|scout|any good|doing|season so far|rate\b|breakdown|dossier",
        q,
    )
    with AnalyticsDB(analytics_db) as adb:
        loaded = _loaded_divisions(adb)
        if not loaded:
            return None
        index = _team_index(adb, loaded)
        named = _resolve_teams(q, index)
        if not named:
            return None
        display, division, season = named[0]
        # A bare club name, or one more word ("Arsenal results"), is a fine "everything about
        # X" ask. Measured against the club's own name: a flat three-word limit turned away
        # "New York Red Bulls" and every other club with a long one.
        if not kw and len(q.split()) > max(3, len(_norm(display).split()) + 1):
            return None
        squad_size = len(adb.squad_for(normalize_name(display)))

    injured = _flagged_names(live_db, display)

    from soccer.dashboard.data import team_dossier

    d = team_dossier(analytics_db, division, season, display)
    if d is None:
        return None
    trend = "rising" if d.trend > 0.15 else "sliding" if d.trend < -0.15 else "steady"
    lines = [
        f"**{d.team}** — {division_name(division)} {season_label(season)}",
        "",
        f"- **{_ordinal(d.position)}** on {d.points} pts "
        f"({d.won}W {d.drawn}D {d.lost}L), GD {d.goal_difference:+d}",
        f"- Last 5: **{d.recent_form or 'n/a'}** ({d.recent_ppg:.2f} ppg vs "
        f"{d.season_ppg:.2f} season, {trend})",
    ]
    if d.xpoints is not None:
        diff = d.points - d.xpoints
        read = "overperforming" if diff > 1.5 else "underperforming" if diff < -1.5 else "about par"
        lines.append(
            f"- Underlying: **{d.xpoints:.1f} xP** ({diff:+.1f}, {read}); "
            f"xGF {d.xgf:.1f} / xGA {d.xga:.1f}"
        )
    lines.append(f"- Attack {_vs_avg(d.attack)}; defence {_vs_avg(d.solidity)}")
    if d.winning >= 3:
        lines.append(f"- On a **{d.winning}-game winning run**")
    elif d.unbeaten >= 4:
        lines.append(f"- **Unbeaten in {d.unbeaten}**")
    if squad_size:
        lines.append(f"- Squad: **{squad_size}** players — ask '{d.team} squad' for the roster")
    if injured:
        preview = ", ".join(injured[:3])
        extra = f" (+{len(injured) - 3} more)" if len(injured) > 3 else ""
        lines.append(f"- Team news: **{len(injured)}** out/doubtful — {preview}{extra}")
    rows = [
        {"Opponent": r["opponent"], "H/A": r["venue"], "Score": r["score"], "Res": r["result"]}
        for r in d.recent
    ]
    suggestions = [f"Is {d.team} overperforming their xG?", f"How is {d.team}'s form?"]
    if squad_size:
        suggestions.append(f"{d.team} squad")
    if injured:
        suggestions.append(f"{d.team} injuries")
    return Reply(
        "\n".join(lines),
        table=rows,
        suggestions=suggestions,
        chart={"kind": "trajectory", "data": d.trajectory} if d.trajectory else None,
    )


def _cup_note(division: str) -> Reply:
    """Honest deflection for a knockout competition: no league title / roll of honour."""
    name = division_name(division)
    return Reply(
        f"The {name} is a knockout competition, so I don't hold a league title race or a roll "
        f"of honour for it — only the match results. I can show its **standings** (the league "
        f"or group phase), **records** (biggest wins, highest-scoring), or a **head-to-head** "
        f"between two clubs.",
        suggestions=[f"{name} standings", f"{name} records"],
    )


def _intent_title_odds(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    if not re.search(
        r"win the (league|title|season)|winning the (league|title|season)"
        r"|chances? (of|to) win|chance to win|odds (of|to) win|likely to win"
        r"|who will win|who wins|\btitle\b|champions?\b(?! league)|relegat|top four|top 4"
        r"|finish|title race|win it\b|winner|going down",
        q,
    ):
        return None
    if re.search(r"relegation zone|drop zone|bottom (three|3)", q):
        return None  # the table as it stands -> standings
    with AnalyticsDB(analytics_db) as adb:
        loaded = _loaded_divisions(adb)
        if not loaded:
            return None
        index = _team_index(adb, loaded)
        named = _resolve_teams(q, index)
        division: str | None
        if named:  # a club is named -> use its own league
            _display, division, season = named[0]
        else:
            division, season = _league_and_season(q, adb, loaded)
        if division is None:
            return None

    if division in _CUP_DIVISIONS:
        return _cup_note(division)

    from soccer.dashboard.data import season_briefing, upcoming_season_briefing

    # Prefer the upcoming-season projection (the real new-season line-up from fixtures) when
    # fixtures are loaded; otherwise fall back to the latest loaded season.
    upcoming = (
        upcoming_season_briefing(live_db, analytics_db, division, n_sims=4000) if live_db else None
    )
    briefing = (
        upcoming[0] if upcoming else season_briefing(analytics_db, season, division, n_sims=4000)
    )
    if briefing is None:
        return None
    names = briefing.names
    finished = briefing.total > 0 and briefing.played >= briefing.total
    if finished:
        basis = "The season is complete, so these are the final standings."
    else:
        start = (
            f"from the current table ({briefing.played} of {briefing.total} matches played)"
            if briefing.played
            else "before a ball is kicked"
        )
        basis = (
            f"A Monte-Carlo sim {start} off recent strengths, blind to transfers; "
            "points ranges cover 80% of simulated seasons."
        )

    if named:
        target = _norm(named[0][0])
        proj = next(
            (p for p in briefing.projections if _norm(names.get(p.team, p.team)) == target), None
        )
        if proj is not None:
            name = names.get(proj.team, proj.team)
            by_points = sorted(briefing.projections, key=lambda p: -p.expected_points)
            leader = by_points[0]
            # the points it takes: the expected total of the side projected 4th
            fourth = by_points[min(briefing.top_n, len(by_points)) - 1]
            if proj is leader:
                gap = "the most of any side"
            else:
                behind = leader.expected_points - proj.expected_points
                gap = f"{behind:.0f} behind {names.get(leader.team, leader.team)}"
            rank = by_points.index(proj) + 1
            drop = f", **{proj.relegation_pct:.0%}** relegation" if briefing.relegation else ""
            return Reply(
                f"**{name}** — {division_name(division)} "
                f"{season_label(briefing.season)}: **{proj.title_pct:.0%}** to win the title, "
                f"**{proj.top_pct:.0%}** top four{drop}.\n\n"
                f"- Projected **{proj.expected_points:.0f} pts** (range "
                f"{proj.points_low:.0f}–{proj.points_high:.0f}), {_ordinal(rank)} — {gap}\n"
                f"- Top four looks like about {fourth.expected_points:.0f} pts\n\n{basis}",
                suggestions=["Who are the favourites?", f"How is {name}'s form?"],
            )

    # Rank and headline by what was actually asked -- a relegation question answered with the
    # title favourites is a confident wrong answer, worse than none.
    if re.search(r"relegat|go(ing)? down|drop(ped)? down|bottom (three|3)|the drop", q):
        if not briefing.relegation:
            return Reply(f"There's no relegation from the {division_name(division)}.")
        focus, label = "relegation_pct", "relegation"
    elif re.search(r"top (four|4)|champions league (places|spots)", q):
        focus, label = "top_pct", "a top-four finish"
    else:
        focus, label = "title_pct", "the title"
    projs = sorted(briefing.projections, key=lambda p: -getattr(p, focus))[:6]
    rows = [
        {
            "Team": names.get(p.team, p.team),
            "Pts": round(p.expected_points),
            "Pts range": f"{p.points_low:.0f}–{p.points_high:.0f}",
            "Title %": round(100 * p.title_pct, 1),
            "Top 4 %": round(100 * p.top_pct),
        }
        | ({"Relegation %": round(100 * p.relegation_pct)} if briefing.relegation else {})
        for p in projs
    ]
    lead = ", ".join(
        f"**{names.get(p.team, p.team)}** ({getattr(p, focus):.0%})" for p in projs[:3]
    )
    if finished:
        # Answer what was asked from the final table: champions, top four, or who went down.
        settled = [p for p in projs if getattr(p, focus) >= 0.5]
        outcome = {
            "title_pct": "champions",
            "top_pct": f"top {briefing.top_n}",
            "relegation_pct": "finished in the relegation places",
        }[focus]
        headline = (
            f"**{division_name(division)} {season_label(briefing.season)}** is complete — "
            f"{outcome}: " + ", ".join(f"**{names.get(p.team, p.team)}**" for p in settled) + "."
        )
    else:
        headline = (
            f"**{division_name(division)} {season_label(briefing.season)} projection** — most "
            f"likely for {label}: {lead}. {basis}"
        )
    return Reply(
        headline,
        table=rows,
        suggestions=["Who is in form?", "Show upcoming fixtures"],
    )


def _intent_records(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    if not re.search(r"\b(unbeaten|streak|biggest win|highest scoring|records?|thrash)\b", q):
        return None
    if re.search(r"\b(home|away)\b", q) and _names_a_team(q, analytics_db):
        return None  # "Man City's home record" -> the team intent
    with AnalyticsDB(analytics_db) as adb:
        loaded = _loaded_divisions(adb)
        division, season = _league_and_season(q, adb, loaded)
        if division is None:
            return None
        streaks = adb.team_streaks(season, division)
        wins = adb.biggest_wins(season, division, limit=3)
        scoring = adb.highest_scoring(season, division, limit=3)
        named = _resolve_teams(q, _team_index(adb, loaded))
    if not streaks:
        return None
    own = next((s for s in streaks if named and _norm(s.team) == _norm(named[0][0])), None)
    if own and re.search(r"\b(unbeaten|streak)\b", q):
        return Reply(
            f"**{own.team}** — {division_name(division)} {season_label(season)}: unbeaten in "
            f"their last **{own.unbeaten}**, winning run **{own.winning}**, winless run "
            f"**{own.winless}**. Longest unbeaten run this season: {own.longest_unbeaten}.",
            suggestions=[f"{own.team} form", f"Longest unbeaten run in {division_name(division)}"],
        )
    unbeaten = streaks[0]
    text = (
        f"**{division_name(division)} {season_label(season)} records**\n\n"
        f"- Longest active unbeaten run: **{unbeaten.team}, {unbeaten.unbeaten} games**\n"
        f"- Biggest win: {wins[0].home} {wins[0].score} {wins[0].away}\n"
        f"- Highest scoring: {scoring[0].home} {scoring[0].score} {scoring[0].away} "
        f"({scoring[0].total} goals)"
    )
    return Reply(text, suggestions=["Who is in form?", "Who will win the league?"])


def _intent_form(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    if not re.search(r"\b(form|in form|hot|cold|struggling|slump|rising|momentum)\b", q):
        return None
    with AnalyticsDB(analytics_db) as adb:
        loaded = _loaded_divisions(adb)
        division, season = _league_and_season(q, adb, loaded)
        if division is None:
            return None
        forms = adb.team_form(season, division, last_n=5)
    if not forms:
        return None
    index = None
    # If a specific team is named, answer about it.
    with AnalyticsDB(analytics_db) as adb:
        index = _team_index(adb, loaded)
    named = _resolve_teams(q, index)
    if named:
        target = next((f for f in forms if _norm(f.team) == _norm(named[0][0])), None)
        if target:
            arrow = (
                "rising" if target.trend > 0.15 else "sliding" if target.trend < -0.15 else "steady"
            )
            return Reply(
                f"**{target.team}** — last 5 in {division_name(division)}: "
                f"**{target.recent_form}** "
                f"({target.recent_ppg:.2f} ppg vs {target.ppg:.2f} season, {arrow}). "
                f"Over 2.5 goals in {target.over25_rate:.0%} of games."
            )
    hot, cold = forms[0], forms[-1]
    rows = [
        {"Team": f.team, "Last 5": f.recent_form, "Recent ppg": round(f.recent_ppg, 2)}
        for f in forms[:6]
    ]
    return Reply(
        f"**{division_name(division)} form** — hottest is **{hot.team}** ({hot.recent_form}), "
        f"coldest **{cold.team}** ({cold.recent_form}).",
        table=rows,
        suggestions=["Longest unbeaten run", "Who will win the league?"],
    )


def _intent_standings(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    if not re.search(
        r"\b(table|standings?|top of|leading|who is top|whos top|position|rank|where are"
        r"|who won|who lifted|who topped|winners?|points|goal difference|gd|sit"
        r"|relegation zone|drop zone|bottom (three|3)|how did \w+( \w+)? do)\b",
        q,
    ):
        return None
    with AnalyticsDB(analytics_db) as adb:
        loaded = _loaded_divisions(adb)
        division, season = _league_and_season(q, adb, loaded)
        if division is None:
            return None
        table = adb.league_table(season, division)
        index = _team_index(adb, loaded)
    if not table:
        return None
    named = _resolve_teams(q, index)
    if not named and re.search(r"relegation zone|drop zone|bottom (three|3)", q):
        places = relegation_places(division)
        if places == 0:
            return Reply(f"There's no relegation from the {division_name(division)}.")
        bottom = table[-places:]
        return Reply(
            f"**{division_name(division)} {season_label(season)} relegation zone** "
            f"(bottom {places}): "
            + ", ".join(f"**{r.team}** ({r.points} pts)" for r in bottom)
            + ". That's the table as it stands; ask *who is going down?* for projected odds.",
            table=[
                {
                    "#": r.position,
                    "Team": r.team,
                    "P": r.played,
                    "GD": r.goal_difference,
                    "Pts": r.points,
                }
                for r in bottom
            ],
        )
    if named and re.search(r"\b(where|position|rank|sit|points|goal difference|gd|how did)\b", q):
        display = named[0][0]
        row = next((r for r in table if _norm(r.team) == _norm(display)), None)
        if row:
            return Reply(
                f"**{row.team}** are **{_ordinal(row.position)}** in "
                f"{division_name(division)} {season_label(season)} — {row.points} points, "
                f"{row.won}W {row.drawn}D {row.lost}L, GD {row.goal_difference:+d}."
            )
    rows = [
        {
            "#": r.position,
            "Team": r.team,
            "P": r.played,
            "W": r.won,
            "D": r.drawn,
            "L": r.lost,
            "GD": r.goal_difference,
            "Pts": r.points,
        }
        for r in table[:8]
    ]
    leader = table[0]
    if division in _CUP_DIVISIONS:
        headline = (
            f"**{division_name(division)} {season_label(season)}** — **{leader.team}** top the "
            f"table on {leader.points} pts. Note: combined league-phase and knockout points, "
            "not the trophy winner."
        )
        suggestions = [f"Biggest {division_name(division)} wins", "Who is in form?"]
    else:
        headline = (
            f"**{division_name(division)} {season_label(season)}** — "
            f"**{leader.team}** lead on {leader.points} points."
        )
        suggestions = [f"Who is in form in {division_name(division)}?", "Who will win the league?"]
    return Reply(headline, table=rows, suggestions=suggestions)


def _intent_live(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    """Live scores -- what's in play now, or the last week's full-time results if nothing is."""
    if not re.search(r"\b(live|in play|livescores?|scores? (right )?now|scores? today)\b", q):
        return None
    if live_db is None or not Path(live_db).exists():
        return Reply("No live data yet. Go to **Home → Refresh live scores**.")
    from soccer.dashboard.data import live_snapshot

    with LiveDB(live_db) as db:
        snap = live_snapshot(db)
    if not snap.matches:
        return Reply(
            "Nothing live and no results in the last week — try **Home → Refresh live scores**."
        )
    rows = [
        {
            "Competition": m.competition,
            "Match": f"{m.home} v {m.away}",
            "Score": m.score,
            "Status": m.minute or m.status.value.replace("_", " ").lower(),
        }
        for m in snap.matches[:12]
    ]
    if snap.mode == "live":
        head = f"**{snap.kpis.in_play} match(es) in play**:"
    else:
        head = "Nothing is live right now — here are **full-time results from the last 7 days**:"
    aging = (
        " Scores this old may have moved on — **Home → Refresh live scores** for the latest."
        if snap.kpis.is_aging
        else ""
    )
    return Reply(
        f"{head} (last refreshed {snap.kpis.freshness_label}).{aging}",
        table=rows,
        suggestions=["Show upcoming fixtures", "Who is top of the Premier League?"],
    )


def _intent_recent_results(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    """The latest results -- a named club's last few games, else the league's latest round."""
    if not re.search(
        r"\b(last (game|match|result|fixture)s?|latest results?|recent results?|what happened"
        r"|how did \w+( \w+)? (get on|do)|did \w+( \w+)? (win|lose|draw)"
        r"|last time|played \w+( \w+)? last|result of the last|last (\w+ ){1,2}(game|match))\b",
        q,
    ):
        return None
    if _SEASON_QUALIFIER.search(q):
        return None  # "how did X do last season" -> that season's record (standings)
    meeting = _last_meeting(q, analytics_db)
    if meeting is not None:
        return meeting
    reply = _latest_results(q, analytics_db)
    if reply is not None and re.search(r"\bscored?\b|\bscorers?\b", q):
        reply.text += "\n\n_I don't have goalscorers for league results — only the score._"
    return reply


def _latest_results(q: str, analytics_db: Path) -> Reply | None:
    with AnalyticsDB(analytics_db) as adb:
        loaded = _loaded_divisions(adb)
        named = _resolve_teams(q, _team_index(adb, loaded))
        display = ""
        if named:
            display, division, season = named[0]
        else:
            league, season = _league_and_season(q, adb, loaded)
            if league is None:
                return None
            division = league
        outcomes = adb.outcomes_for(season, division)
    if not outcomes:
        return None
    if named:
        tnorm = _norm(display)
        games = [o for o in outcomes if tnorm in (_norm(o.home), _norm(o.away))][-5:][::-1]
        if not games:
            return None
        rows = []
        for o in games:
            home_is = _norm(o.home) == tnorm
            us, them = (o.fthg, o.ftag) if home_is else (o.ftag, o.fthg)
            rows.append(
                {
                    "Date": o.match_date.strftime("%b %d"),
                    "Opponent": o.away if home_is else o.home,
                    "H/A": "H" if home_is else "A",
                    "Score": f"{us}-{them}",
                    "Result": "W" if us > them else "D" if us == them else "L",
                }
            )
        last = rows[0]
        word = {"W": "beat", "D": "drew with", "L": "lost to"}[last["Result"]]
        return Reply(
            f"**{display}** {word} **{last['Opponent']}** {last['Score']} on {last['Date']} "
            f"({division_name(division)}). Their last {len(rows)}:",
            table=rows,
            suggestions=[f"When do {display} play next?", f"How is {display}'s form?"],
        )
    latest = outcomes[-1].match_date
    recent = [o for o in outcomes if (latest - o.match_date).days <= 3][::-1]
    rows = [
        {"Date": o.match_date.strftime("%b %d"), "Match": f"{o.home} {o.fthg}-{o.ftag} {o.away}"}
        for o in recent[:12]
    ]
    return Reply(
        f"**Latest {division_name(division)} results** (up to {latest.day} {latest:%b %Y}):",
        table=rows,
        suggestions=["Show live scores", f"{division_name(division)} table"],
    )


def _intent_defence(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    """Best (or worst) defence: goals conceded per game, plus clean sheets."""
    if not re.search(
        r"\b((best|meanest|tightest|strongest|worst|leakiest|weakest) (defen[cs]es?|defensive)"
        r"|clean sheets?|conceded (the )?(fewest|least|most)|(fewest|most) goals conceded"
        r"|concedes? (the )?(most|fewest|least)|leakiest)\b",
        q,
    ):
        return None
    with AnalyticsDB(analytics_db) as adb:
        loaded = _loaded_divisions(adb)
        division, season = _league_and_season(q, adb, loaded)
        if division is None:
            return None
        table = adb.league_table(season, division)
        outcomes = adb.outcomes_for(season, division, league_only=True)
        named = _resolve_teams(q, _team_index(adb, loaded))
    if not table:
        return None
    venue_m = re.search(r"\b(home|away)\b", q)
    venue = venue_m.group(1) if venue_m else None
    stats = _team_stats(outcomes, venue)
    worst = bool(
        re.search(
            r"\b(worst|leakiest|weakest|most goals conceded|concedes? (the )?most"
            r"|conceded (the )?most)\b",
            q,
        )
    )
    by_clean = "clean sheet" in q

    def key(team: str) -> tuple[float, ...]:
        st = stats[team]
        per_game = st["against"] / max(st["played"], 1)
        if by_clean:
            return (-st["clean"], per_game)
        return (-per_game, st["clean"]) if worst else (per_game, -st["clean"])

    names = {_norm(r.team): r.team for r in table}
    ranked = sorted(stats, key=key)
    rows = [
        {
            "Team": names.get(t, stats[t]["name"]),
            "P": stats[t]["played"],
            "Conceded": stats[t]["against"],
            "Per game": round(stats[t]["against"] / max(stats[t]["played"], 1), 2),
            "Clean sheets": stats[t]["clean"],
        }
        for t in ranked[:8]
    ]
    top = rows[0]
    where = f" at {venue}" if venue else ""
    league = f"{division_name(division)} {season_label(season)}"
    club = _norm(named[0][0]) if named else None
    if by_clean and club in stats:
        own = stats[club]
        # Level clubs share a rank, so nobody is called 6th on the same count as the 5th.
        rank = 1 + sum(st["clean"] > own["clean"] for st in stats.values())
        place = "the most" if rank == 1 else f"{_ordinal(rank)} most"
        return Reply(
            f"**{names.get(club, own['name'])}** have **{own['clean']} clean sheets**{where} in "
            f"{league} ({own['against']} conceded in {own['played']}) — {place} in the "
            "league.",
            table=rows,
            suggestions=[
                f"{names.get(club, own['name'])} form",
                f"{division_name(division)} table",
            ],
        )
    if by_clean:
        claim = f"the most clean sheets{where} in {league}: **{top['Clean sheets']}**"
    else:
        quality = "leakiest" if worst else "best"
        claim = f"the {quality} defence{where} in {league}: **{top['Per game']}** conceded a game"
    return Reply(
        f"**{top['Team']}** have {claim} ({top['Conceded']} in {top['P']}, "
        f"{top['Clean sheets']} clean sheets).",
        table=rows,
        suggestions=[f"{division_name(division)} table", "Which teams are overperforming?"],
    )


def _team_stats(outcomes: list[Any], venue: str | None = None) -> dict[str, dict[str, Any]]:
    """Per-team played/for/against/clean sheets/points, optionally home- or away-only."""
    stats: dict[str, dict[str, Any]] = {}
    for o in outcomes:
        for side in ("home", "away"):
            if venue and side != venue:
                continue
            team = o.home if side == "home" else o.away
            gf, ga = (o.fthg, o.ftag) if side == "home" else (o.ftag, o.fthg)
            st = stats.setdefault(
                _norm(team),
                {
                    "name": team,
                    "played": 0,
                    "for": 0,
                    "against": 0,
                    "clean": 0,
                    "w": 0,
                    "d": 0,
                    "l": 0,
                },
            )
            st["played"] += 1
            st["for"] += gf
            st["against"] += ga
            st["clean"] += ga == 0
            st["w" if gf > ga else "d" if gf == ga else "l"] += 1
    return stats


def _named_club(q: str, analytics_db: Path) -> str | None:
    with AnalyticsDB(analytics_db) as adb:
        named = _resolve_teams(q, _team_index(adb, _loaded_divisions(adb)))
    return named[0][0] if named else None


def _names_a_team(q: str, analytics_db: Path) -> bool:
    with AnalyticsDB(analytics_db) as adb:
        return bool(_resolve_teams(q, _team_index(adb, _loaded_divisions(adb))))


def _venue_record(q: str, venue: str, analytics_db: Path) -> Reply | None:
    """A club's home or away record this season (or the season asked about)."""
    with AnalyticsDB(analytics_db) as adb:
        loaded = _loaded_divisions(adb)
        named = _resolve_teams(q, _team_index(adb, loaded))
        if not named:
            return None
        display, division, season = named[0]
        seasons = [s for s, d, _n in adb.seasons_loaded() if d == division]
        season = _resolve_season(q, seasons) or season
        outcomes = adb.outcomes_for(season, division, league_only=True)
    st = _team_stats(outcomes, venue).get(_norm(display))
    if st is None:
        return None
    pts = 3 * st["w"] + st["d"]
    return Reply(
        f"**{display}'s {venue} record** — {division_name(division)} {season_label(season)}: "
        f"**{st['w']}W {st['d']}D {st['l']}L** in {st['played']}, {pts} pts "
        f"({pts / max(st['played'], 1):.2f} per game), goals {st['for']}-{st['against']}, "
        f"{st['clean']} clean sheets.",
        suggestions=[
            f"{display} {'away' if venue == 'home' else 'home'} record",
            f"Tell me about {display}",
        ],
    )


def _last_meeting(q: str, analytics_db: Path) -> Reply | None:
    """'Last time A played B' -> their most recent meeting in the loaded results."""
    from soccer.sources.football_data_co_uk import season_sort_key

    with AnalyticsDB(analytics_db) as adb:
        loaded = _loaded_divisions(adb)
        named = _resolve_teams(q, _team_index(adb, loaded))
        if len(named) < 2:
            return None
        (a, division, _s), (b, _d2, _s2) = named[0], named[1]
        na, nb = _norm(a), _norm(b)
        seasons = sorted(
            {s for s, d, _n in adb.seasons_loaded() if d == division},
            key=season_sort_key,
            reverse=True,
        )
        for season in seasons:
            games = [
                o
                for o in adb.outcomes_for(season, division)
                if {_norm(o.home), _norm(o.away)} == {na, nb}
            ]
            if games:
                o = games[-1]
                return Reply(
                    f"Last meeting: **{o.home} {o.fthg}-{o.ftag} {o.away}** on "
                    f"{o.match_date:%d %b %Y} ({division_name(division)} {season_label(season)}).",
                    suggestions=[f"{a} vs {b} head to head", f"{a} vs {b}, who wins next?"],
                )
    return None


def _cross_league_forecast(
    first: tuple[str, str, str], second: tuple[str, str, str], analytics_db: Path
) -> Reply:
    """Two clubs from different leagues: the cross-league cup model if it can, else say why."""
    from soccer.dashboard.data import CUP_MODEL_NOTE, _cup_norm, cup_model
    from soccer.models.markets import compute_markets
    from soccer.models.poisson import DEFAULT_RHO

    (home, hdiv, _hs), (away, adiv, _as) = first, second
    fitted = cup_model(Path(analytics_db))
    if fitted is not None:
        model, ratings = fitted
        hr, ar = ratings.get(_cup_norm(_norm(home))), ratings.get(_cup_norm(_norm(away)))
        if hr is not None and ar is not None:
            lam, mu = model.expected_goals(hr, ar)
            slate = compute_markets(home, away, lam, mu, DEFAULT_RHO)
            res = {m.name: m.probability for m in slate.result}
            return Reply(
                f"**{home} vs {away}** (cross-league)\n\n"
                f"- Expected goals: {home} **{lam:.1f}**, {away} **{mu:.1f}**\n"
                f"- {home} win **{res[home]:.0%}** · draw **{res['Draw']:.0%}** · "
                f"{away} win **{res[away]:.0%}**\n\n_{CUP_MODEL_NOTE}_"
            )
    return Reply(
        f"**{home}** ({division_name(hdiv)}) and **{away}** ({division_name(adiv)}) play in "
        "different leagues, so no domestic model covers this match — and cross-league "
        "forecasts need Champions League history that isn't loaded yet."
    )


def _intent_team_compare(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    """'Compare Arsenal and Spurs' -> the two clubs side by side this season."""
    if not re.search(r"\b(compare|compared|comparison|better|stronger|side by side)\b", q):
        return None
    with AnalyticsDB(analytics_db) as adb:
        loaded = _loaded_divisions(adb)
        named = _resolve_teams(q, _team_index(adb, loaded))
        if len(named) < 2:
            return None
        picks = named[:2]
        rows_by: dict[str, Any] = {}
        for display, division, season in picks:
            table = adb.league_table(season, division)
            row = next((r for r in table if _norm(r.team) == _norm(display)), None)
            if row is None:
                return None
            rows_by[display] = (row, division, season)
    (a, (ra, da, sa)), (b, (rb, db_, sb)) = rows_by.items()
    metrics = [
        (
            "League",
            f"{division_name(da)} {season_label(sa)}",
            f"{division_name(db_)} {season_label(sb)}",
        ),
        ("Position", _ordinal(ra.position), _ordinal(rb.position)),
        ("Points", ra.points, rb.points),
        ("Played", ra.played, rb.played),
        ("W-D-L", f"{ra.won}-{ra.drawn}-{ra.lost}", f"{rb.won}-{rb.drawn}-{rb.lost}"),
        ("Goals for", ra.goals_for, rb.goals_for),
        ("Goals against", ra.goals_against, rb.goals_against),
        ("Goal difference", f"{ra.goal_difference:+d}", f"{rb.goal_difference:+d}"),
    ]
    ppg_a, ppg_b = ra.points / max(ra.played, 1), rb.points / max(rb.played, 1)
    ahead = a if ppg_a >= ppg_b else b
    return Reply(
        f"**{a}** vs **{b}** — **{ahead}** have the better season so far "
        f"({max(ppg_a, ppg_b):.2f} vs {min(ppg_a, ppg_b):.2f} points per game).",
        table=[{"": m, a: x, b: y} for m, x, y in metrics],
        suggestions=[f"{a} vs {b}, who wins?", f"{a} vs {b} head to head"],
    )


def _intent_scoring(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    """Team scoring: best/worst attack, highest/lowest scoring sides -- not player scorers."""
    if not re.search(
        r"\b((best|worst|strongest|weakest|deadliest|most potent) attack"
        r"|(highest|lowest|top|most|least|fewest)[ -]scoring (team|side|club)s?"
        r"|(team|side|club)s? (that )?(score|scores|scored|scoring) (the )?(most|fewest|least)"
        r"|which (team|side|club)s? scores?|scores? the (most|fewest|least) goals"
        r"|most goals scored)\b",
        q,
    ):
        return None
    with AnalyticsDB(analytics_db) as adb:
        loaded = _loaded_divisions(adb)
        division, season = _league_and_season(q, adb, loaded)
        if division is None:
            return None
        table = adb.league_table(season, division)
    if not table:
        return None
    low = bool(re.search(r"\b(worst|weakest|lowest|least|fewest)\b", q))
    ranked = sorted(table, key=lambda r: (r.goals_for / max(r.played, 1)) * (1 if low else -1))
    rows = [
        {
            "Team": r.team,
            "P": r.played,
            "Scored": r.goals_for,
            "Per game": round(r.goals_for / max(r.played, 1), 2),
        }
        for r in ranked[:8]
    ]
    top = rows[0]
    label = "lowest-scoring" if low else "highest-scoring"
    return Reply(
        f"**{top['Team']}** are the {label} team in {division_name(division)} "
        f"{season_label(season)}: **{top['Scored']}** in {top['P']} "
        f"({top['Per game']} a game).",
        table=rows,
        suggestions=["Which team has the best defence?", f"{division_name(division)} table"],
    )


def _intent_improvement(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    """Most improved (or declined) clubs: points per game this season vs last."""
    if not re.search(
        r"\b(most improved|improved|improvement|biggest (rise|risers|jump)|gone backwards"
        r"|declined|gone downhill|better than last season|worse than last season)\b",
        q,
    ):
        return None
    from soccer.sources.football_data_co_uk import season_sort_key

    with AnalyticsDB(analytics_db) as adb:
        loaded = _loaded_divisions(adb)
        division, season = _league_and_season(q, adb, loaded)
        if division is None:
            return None
        seasons = sorted(
            {s for s, d, _n in adb.seasons_loaded() if d == division}, key=season_sort_key
        )
        if season not in seasons or seasons.index(season) == 0:
            return None
        previous = seasons[seasons.index(season) - 1]
        now = {_norm(r.team): r for r in adb.league_table(season, division)}
        before = {_norm(r.team): r for r in adb.league_table(previous, division)}
    common = [t for t in now if t in before]
    if not common:
        return None

    def ppg(r: Any) -> float:
        return float(r.points / max(r.played, 1))

    worse = bool(re.search(r"\b(declined|backwards|downhill|worse)\b", q))
    ranked = sorted(common, key=lambda t: (ppg(now[t]) - ppg(before[t])) * (1 if worse else -1))
    rows = [
        {
            "Team": now[t].team,
            f"{season_label(previous)} ppg": round(ppg(before[t]), 2),
            f"{season_label(season)} ppg": round(ppg(now[t]), 2),
            "Change": f"{ppg(now[t]) - ppg(before[t]):+.2f}",
        }
        for t in ranked[:8]
    ]
    top = now[ranked[0]]
    word = "declined most" if worse else "improved most"
    return Reply(
        f"**{top.team}** have {word} in {division_name(division)}: "
        f"{ppg(before[ranked[0]]):.2f} → **{ppg(top):.2f}** points per game "
        f"({season_label(previous)} → {season_label(season)}). Promoted/relegated clubs aren't "
        "compared.",
        table=rows,
    )


def _intent_fixtures(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    if not re.search(
        r"\b(fixtures?|upcoming|next (game|match|fixture|up)|who ?s playing|this weekends?"
        r"|tonight|today|playing next|plays? next|who plays"
        r"|schedule|play next|playing next)\b|when (do|does|will|are|is) \w+",
        q,
    ):
        return None
    if live_db is None or not Path(live_db).exists():
        return Reply("No fixtures loaded yet. Go to **Home → Update fixtures**.")

    from soccer.dashboard.data import fixture_forecasts

    with AnalyticsDB(analytics_db) as adb:
        index = _team_index(adb, _loaded_divisions(adb))
    named = _resolve_teams(q, index)
    competition = _fixture_competition(q)
    # A named club's (or competition's) next match can be weeks out, past the first slice by
    # kickoff, so pull a wide window when filtering; stay cheap for the all-competitions view.
    # Slates are computed per fixture, so keep this bounded.
    # Two named clubs: their meeting can be months out, so search the whole loaded schedule
    # (the same call the Predictions page warms, so it is a cache hit).
    limit = 5000 if len(named) >= 2 else 500 if named or competition else 60
    every = fixture_forecasts(live_db, analytics_db, limit=limit)
    if competition:
        every = [f for f in every if f.competition == competition]
    if re.search(r"\b(tonight|today|this evening)\b", q):
        # "Today/tonight" = the next 24 hours: robust across midnight and time zones.
        horizon = datetime.now(UTC) + timedelta(hours=24)
        every = [f for f in every if f.kickoff_utc <= horizon]
        if not every:
            return Reply("No fixtures in the next 24 hours in the loaded schedule.")
    fixtures = [f for f in every if f.headline is not None]
    if competition and not fixtures:
        if not every:
            return Reply(f"No upcoming **{competition}** fixtures are loaded.")
        # Loaded but unforecastable (no league model covers a cross-league cup): still list
        # them -- "none loaded" would be false.
        listed: list[dict[str, Any]] = [
            {"Date": f.kickoff_utc.strftime("%b %d"), "Match": f"{f.home} v {f.away}"}
            for f in every[:10]
        ]
        return Reply(
            f"**{len(every)} upcoming {competition} matches.** No forecasts for these — the "
            "model is fitted per domestic league, and cup ties mix clubs across leagues.",
            table=listed,
        )
    if not fixtures:
        return Reply("No upcoming fixtures with a forecast yet — try **Home → Update fixtures**.")

    if len(named) >= 2:  # two clubs (or a named derby) -> their next meeting
        a, b = _norm(named[0][0]), _norm(named[1][0])
        meet = [
            f
            for f in fixtures
            if {a, b} <= {_norm(f.home), _norm(f.away)}
            or (a in _norm(f.home + " " + f.away) and b in _norm(f.home + " " + f.away))
        ]
        if not meet:
            return Reply(f"No upcoming **{named[0][0]} v {named[1][0]}** in the loaded schedule.")
        f = meet[0]
        assert f.headline is not None
        res = [m.probability for m in f.headline.result]
        return Reply(
            f"Next meeting: **{f.home} v {f.away}** on {f.kickoff_utc.strftime('%a %b %d')} "
            f"({f.competition}) — {f.home} **{res[0]:.0%}** · draw **{res[1]:.0%}** · "
            f"{f.away} **{res[2]:.0%}**.{_odds_note([f])}",
            suggestions=[f"{f.home} vs {f.away} head to head", f"{f.home} vs {f.away}, who wins?"],
        )
    if named:  # a club is named -> that club's own schedule, team-first
        tnorm = _norm(named[0][0])
        mine = [f for f in fixtures if tnorm in _norm(f.home) or tnorm in _norm(f.away)]
        if not mine:
            return Reply(
                f"I don't see an upcoming fixture for **{named[0][0]}** in the loaded schedule."
            )
        rows = []
        for f in mine[:6]:
            assert f.headline is not None  # `fixtures` was already filtered to headline is not None
            hx, ax, _ = f.headline.most_likely_score
            res = [m.probability for m in f.headline.result]
            home_is = tnorm in _norm(f.home)
            rows.append(
                {
                    "Date": f.kickoff_utc.strftime("%b %d"),
                    "Opponent": f.away if home_is else f.home,
                    "H/A": "H" if home_is else "A",
                    "Pred": f"{hx}-{ax}" if home_is else f"{ax}-{hx}",
                    "Win %": round(100 * (res[0] if home_is else res[2])),
                }
            )
        nxt = mine[0]
        assert nxt.headline is not None
        home_is = tnorm in _norm(nxt.home)
        opp = nxt.away if home_is else nxt.home
        res = [m.probability for m in nxt.headline.result]
        hx, ax, _ = nxt.headline.most_likely_score
        pred = f"{hx}-{ax}" if home_is else f"{ax}-{hx}"
        return Reply(
            f"**{named[0][0]}'s next match** — {'home to' if home_is else 'away to'} "
            f"**{opp}** on {nxt.kickoff_utc.strftime('%a %b %d')}: predicted **{pred}**, "
            f"{named[0][0]} win **{(res[0] if home_is else res[2]):.0%}**."
            f"{_odds_note(mine[:6])}",
            table=rows,
            suggestions=[f"Tell me about {named[0][0]}", "Show all upcoming fixtures"],
        )

    rows = []
    for f in fixtures[:8]:
        assert f.headline is not None  # `fixtures` was already filtered to headline is not None
        x, y, _ = f.headline.most_likely_score
        res = [m.probability for m in f.headline.result]
        rows.append(
            {
                "Date": f.kickoff_utc.strftime("%m-%d"),
                "Match": f"{f.home} v {f.away}",
                "Pred": f"{x}-{y}",
                "Home %": round(100 * res[0]),
                "Away %": round(100 * res[2]),
            }
        )
    scope = f" in the **{competition}**" if competition else ""
    note = ""
    if any(f.experimental for f in fixtures[:8]):
        from soccer.dashboard.data import CUP_MODEL_NOTE

        note = f"\n\n_{CUP_MODEL_NOTE}_"
    note += _odds_note(fixtures[:8])
    return Reply(
        f"**{len(fixtures)} upcoming matches**{scope} with forecasts. The next few:{note}",
        table=rows,
        suggestions=["Who will win the league?", "Who is in form?"],
    )


def _odds_note(shown: Sequence[Any]) -> str:
    """Says so when any forecast shown comes from the bookmakers' line, not the model."""
    if not any(f.from_odds for f in shown):
        return ""
    if not all(f.from_odds for f in shown):
        return (
            "\n\n_Where a match has the bookmakers' pre-match line, the numbers are that line "
            "(margin removed) — the stronger forecast; the rest are the model's._"
        )
    which = "These come" if len(shown) > 1 else "This comes"
    return (
        f"\n\n_{which} from the bookmakers' pre-match line (margin removed) — measurably "
        "stronger than the model, whose own forecast is on the Predictions page._"
    )


# Question phrases -> the competition names football-data.org gives fixtures. Longest phrase
# wins, and "serie a" is Italy's: Brazil's top flight needs "brazil"/"brasileirao".
_FIXTURE_COMPETITIONS = {
    "champions league": "UEFA Champions League",
    "ucl": "UEFA Champions League",
    "premier league": "Premier League",
    "prem": "Premier League",
    "epl": "Premier League",
    "championship": "Championship",
    "la liga": "Primera Division",
    "laliga": "Primera Division",
    "bundesliga": "Bundesliga",
    "serie a": "Serie A",
    "ligue 1": "Ligue 1",
    "eredivisie": "Eredivisie",
    "primeira liga": "Primeira Liga",
    "portuguese league": "Primeira Liga",
    "brasileirao": "Campeonato Brasileiro Série A",
    "brazil": "Campeonato Brasileiro Série A",
    "libertadores": "Copa Libertadores",
}


def _fixture_competition(q: str) -> str | None:
    for phrase in sorted(_FIXTURE_COMPETITIONS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(phrase)}\b", q):
            return _FIXTURE_COMPETITIONS[phrase]
    return None


def _intent_h2h(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    if not re.search(
        r"head ?to ?head|\bh2h\b|record against|\bmeetings?\b|\bagainst\b|"
        r"history (with|against|between)",
        q,
    ):
        return None
    with AnalyticsDB(analytics_db) as adb:
        loaded = _loaded_divisions(adb)
        if not loaded:
            return None
        index = _team_index(adb, loaded)
        teams = _resolve_teams(q, index)
        if len(teams) < 2:
            return None
        a, b = teams[0], teams[1]
        rows = adb.head_to_head(_norm(a[0]), _norm(b[0]), limit=200)
    if not rows:
        return Reply(f"No meetings between **{a[0]}** and **{b[0]}** in the loaded data.")
    a_wins = b_wins = draws = 0
    for _s, _d, _date, home, away, hg, ag in rows:
        if hg == ag:
            draws += 1
        elif _norm(home if hg > ag else away) == _norm(a[0]):
            a_wins += 1
        else:
            b_wins += 1
    recent = [
        {
            "Date": md.strftime("%Y-%m-%d") if hasattr(md, "strftime") else str(md)[:10],
            "Competition": division_name(div),
            "Result": f"{home} {hg}-{ag} {away}",
        }
        for _s, div, md, home, away, hg, ag in rows[:6]
    ]
    return Reply(
        f"**{a[0]} vs {b[0]} — head to head** ({len(rows)} meetings in the loaded data)\n\n"
        f"- **{a[0]} {a_wins}** · **{draws} draws** · **{b[0]} {b_wins}**",
        table=recent,
        suggestions=[f"{a[0]} vs {b[0]}, who wins?", f"How is {a[0]}'s form?"],
    )


def _intent_underlying(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    if not re.search(
        r"overperform\w*|underperform\w*|over ?achiev\w*|under ?achiev\w*|\blucky\b|unlucky|"
        r"deserv\w*|expected points|\bxp\b|xg table|regress\w*|flatter\w*|riding .*luck|"
        r"punching above",
        q,
    ):
        return None
    with AnalyticsDB(analytics_db) as adb:
        loaded = _loaded_divisions(adb)
        division, season = _league_and_season(q, adb, loaded)
        if division is None:
            return None
        index = _team_index(adb, loaded)

    from soccer.dashboard.data import underlying_table

    table = underlying_table(analytics_db, season, division)
    if not table:
        return Reply(
            f"I don't have shot data for {division_name(division)} {season_label(season)}, so I "
            "can't work out expected points there — try a recent season of a major league."
        )
    named = _resolve_teams(q, index)
    if named:
        row = next((r for r in table if _norm(r.team) == _norm(named[0][0])), None)
        if row:
            if row.points_diff > 1.5:
                verdict = "**overperforming** their underlying play (running hot, prone to cool)"
            elif row.points_diff < -1.5:
                verdict = "**underperforming** — creating more than the table shows (unlucky)"
            else:
                verdict = "roughly in line with their underlying numbers"
            return Reply(
                f"**{row.team}** ({division_name(division)} {season_label(season)}) — "
                f"{row.points} pts vs **{row.xpoints:.1f} expected** ({row.points_diff:+.1f}). "
                f"They're {verdict}. Goals {row.goals_for} vs {row.xgf:.1f} xG."
            )
    over = max(table, key=lambda r: r.points_diff)
    under = min(table, key=lambda r: r.points_diff)
    rows = [
        {
            "Team": r.team,
            "Pts": r.points,
            "xP": round(r.xpoints, 1),
            "Diff": round(r.points_diff, 1),
        }
        for r in table[:8]
    ]
    return Reply(
        f"**{division_name(division)} {season_label(season)} — over/under-performance.** "
        f"Running hottest: **{over.team}** ({over.points_diff:+.1f} vs expected). "
        f"Unluckiest: **{under.team}** ({under.points_diff:+.1f}).",
        table=rows,
        suggestions=["Who is in form?", "Who will win the league?"],
    )


_SB_STOP = {"real", "club", "borussia", "olympique", "deportivo", "sporting", "racing"}


def _covered_tokens(name: str, q_words: set[str]) -> set[str]:
    """Distinctive club-name tokens (len>=4) from `name` that appear in the question."""
    return {w for w in _norm(name).split() if len(w) >= 4 and w not in _SB_STOP} & q_words


def _find_shot_match(
    q: str, matches: list[tuple[int, str, str, str]]
) -> tuple[int, str, str] | None:
    """The loaded StatsBomb match whose two clubs are both named in the question.

    Scores every "Home v Away" label by how many distinctive name tokens the question covers
    on each side; a valid match needs both sides covered by different clubs. Ties go to the
    newest StatsBomb id (~ most recent meeting). None if no match is clearly identified. This
    matches whole games rather than picking two club names, so "Bayer Leverkusen" and the
    alias "TSV Bayer 04 Leverkusen" can't be mistaken for two different sides.
    """
    q_words = set(q.split())
    best: tuple[int, int, str, str] | None = None  # (score, mid, home, away)
    for mid, label, _comp, _season in matches:
        if " v " not in label:
            continue
        home, away = (x.strip() for x in label.split(" v ", 1))
        ch, ca = _covered_tokens(home, q_words), _covered_tokens(away, q_words)
        if ch and ca and _norm(home) != _norm(away):
            score = len(ch) + len(ca)
            if best is None or (score, mid) > (best[0], best[1]):
                best = (score, mid, home, away)
    return (best[1], best[2], best[3]) if best else None


def _intent_match_centre(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    if not re.search(
        r"shot map|shot log|shots? (in|from|for|by|chart)|match (centre|center|report)"
        r"|xg (timeline|race|map|breakdown)|chances (created|in the (game|match))"
        r"|how many shots|xg (in|for) (the )?(game|match)",
        q,
    ):
        return None

    from soccer.dashboard.data import shot_map, shot_matches

    matches = shot_matches(analytics_db)
    found = _find_shot_match(q, matches) if matches else None
    if found is None:
        return None
    mid, home, away = found
    data = shot_map(analytics_db, mid)
    if data is None:
        return None
    xg = sorted(data.team_xg, key=lambda r: -r.xg)
    xg_line = " · ".join(f"{r.name} **{r.xg:.1f} xG** ({r.goals}g, {r.shots} sh)" for r in xg)
    top = sorted(data.shots, key=lambda s: -s["xg"])[:8]
    rows = [
        {
            "Min": s["minute"],
            "Player": s["player"],
            "Team": s["team"],
            "xG": round(s["xg"], 2),
            "Outcome": s.get("outcome", ""),
        }
        for s in top
    ]
    return Reply(
        f"**{data.label}**\n\n- xG race: {xg_line}\n- Biggest chances below.",
        table=rows,
        suggestions=[f"Tell me about {home}", f"How is {away}'s form?"],
        chart={"kind": "xg_race", "data": data.timeline},
    )


def _intent_scout(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    if not re.search(
        r"scout|scouting|percentiles?|\bradar\b|fingerprint|strengths and weakness"
        r"|how does .* (rank|compare)|rank among|percentile rank",
        q,
    ):
        return None
    with AnalyticsDB(analytics_db) as adb:
        if adb.player_stats_count() == 0:
            return None
        player = _resolve_player(q, adb, _team_tokens(adb))
    if player is None:
        return None

    from soccer.dashboard.data import player_percentiles

    pcts = player_percentiles(analytics_db, player)
    if not pcts:
        return None
    best = max(pcts, key=lambda m: m.percentile)
    worst = min(pcts, key=lambda m: m.percentile)
    rows = [{"Metric": m.label, "Per 90": m.value, "Pctl": round(m.percentile)} for m in pcts]
    return Reply(
        f"**{player} — scouting profile** (percentile vs all loaded players, 200+ mins)\n\n"
        f"- Elite: **{best.label}** — {round(best.percentile)}th pct ({best.value} per 90)\n"
        f"- Weakest: {worst.label} — {round(worst.percentile)}th pct\n\n"
        "Percentiles pool every loaded competition and era together, so read them as a rough "
        "shape rather than a single-league rank.",
        table=rows,
        suggestions=["Top scorers", "Who is the best playmaker?"],
        chart={
            "kind": "percentiles",
            "data": [
                {
                    "metric": m.label,
                    "category": m.category,
                    "percentile": m.percentile,
                    "value": m.value,
                }
                for m in pcts
            ],
        },
    )


def _intent_similar_players(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    if not re.search(
        r"similar to|players? like|who plays like|closest (match|style) to"
        r"|statistically similar|find (players?|someone) like|comparable to",
        q,
    ):
        return None
    with AnalyticsDB(analytics_db) as adb:
        if adb.player_stats_count() == 0:
            return None
        player = _resolve_player(q, adb, _team_tokens(adb))
    if player is None:
        return None

    from soccer.dashboard.data import player_similarity

    matches = player_similarity(analytics_db, player)
    if not matches:
        return None
    top = ", ".join(f"{m.player} ({m.similarity:.0f})" for m in matches[:3])
    rows = [
        {
            "Player": m.player,
            "Team": m.team,
            "Position": m.position or "—",
            "Similarity": m.similarity,
        }
        for m in matches
    ]
    return Reply(
        f"**Players statistically similar to {player}**: {top}\n\n"
        "Similarity compares standardized per-90 rates across attacking, possession and "
        "defending metrics — a statistical match, not a scouting judgement. 100 would be an "
        "identical profile.",
        table=rows,
        suggestions=[
            f"Tell me about {matches[0].player}",
            f"Compare {player} and {matches[0].player}",
        ],
    )


def _intent_match_log(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    if not re.search(
        r"match log|match.by.match|game.by.game|match history"
        r"|(last|recent) \d+ (matches|games)|recent matches for|recent games for"
        r"|every match (he|she|they)?.?s? (played|played this season)",
        q,
    ):
        return None
    with AnalyticsDB(analytics_db) as adb:
        if adb.player_stats_count() == 0:
            return None
        player = _resolve_player(q, adb, _team_tokens(adb))
    if player is None:
        return None

    from soccer.dashboard.data import player_match_log

    log = player_match_log(analytics_db, player)
    if not log:
        return None
    shown = log[:10]
    rows = []
    for r in shown:
        venue = "H" if r.is_home else "A" if r.is_home is False else ""
        opponent = f"{r.opponent} ({venue})" if r.opponent else "—"
        rows.append(
            {
                "Date": r.match_date or "—",
                "Competition": r.competition or "—",
                "Opponent": opponent,
                "Min": r.minutes,
                "G": r.goals,
                "A": r.assists,
            }
        )
    return Reply(
        f"**{player}** — {len(log)} matches loaded, most recent first "
        f"(showing the last {len(shown)}).",
        table=rows,
        suggestions=[f"Tell me about {player}", f"Players similar to {player}"],
    )


def _intent_value(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    if not re.search(
        r"value bets?|betting|make money|profitable|\broi\b|\byield\b|closing line"
        r"|\bclv\b|worth (a )?bet|bet on|against the odds|expected value|\bev\b"
        r"|beat the bookie|bookmaker|value on|any value",
        q,
    ):
        return None
    with AnalyticsDB(analytics_db) as adb:
        loaded = _loaded_divisions(adb)
        if not loaded:
            return None
        division, season = _league_and_season(q, adb, loaded)
        if division is None:
            return None

    from soccer.dashboard.data import market_edge

    report = market_edge(analytics_db, season, division)
    if report is None:
        return Reply(
            "I can only backtest betting value where bookmaker odds are loaded, and I don't "
            f"have any for {division_name(division)} {season_label(season)} yet."
        )
    if report.beats_market and report.yield_pct > 0:
        read = (
            "a flattering result on this one slice, but it does not hold up across leagues and "
            "seasons once the margin is paid"
        )
    else:
        read = "the model neither beats the closing line nor turns a profit"
    return Reply(
        f"**Betting backtest — {division_name(division)} {season_label(season)}** "
        f"({report.n_matches} matches with odds)\n\n"
        f"- Flat-staking the model's value picks: **{report.n_bets} bets**, "
        f"yield **{report.yield_pct:+.1f}%** (profit {report.profit:+.1f} on "
        f"{report.staked:.0f} staked)\n"
        f"- Model log-loss {report.model_log_loss:.3f} vs vig-free market "
        f"{report.market_log_loss:.3f}\n\n"
        f"Honest read: {read}. A near-zero or negative yield after the bookmaker's margin is "
        "the expected outcome on free public data — there's no exploitable edge.",
        suggestions=["How accurate is your model?", "Arsenal vs Chelsea, who wins?"],
    )


def _intent_league_compare(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    with AnalyticsDB(analytics_db) as adb:
        loaded = _loaded_divisions(adb)
    if not loaded:
        return None
    named: list[str] = []
    # Longest name first, each taken out once matched: "scottish premiership" is one league,
    # not also the "prem", and "la liga 2" is not also "la liga".
    rest = q
    for alias in sorted(_LEAGUE_ALIASES, key=len, reverse=True):
        d = _LEAGUE_ALIASES[alias]
        if d not in loaded:
            continue
        rest, hits = re.subn(rf"\b{re.escape(alias)}s?\b", "|", rest)
        if hits and d not in named:
            named.append(d)
    which = re.search(r"\b(which|what) (league|division|country)\b", q)
    metric_kw = re.search(
        r"goals|scoring|attacking|entertaining|draws?|home advantage|competitiv|defensive|tight",
        q,
    )
    if len(named) < 2 and not (which and metric_kw):
        return None

    from soccer.dashboard.data import LeagueProfile, league_profile

    divs = named[:4] if len(named) >= 2 else [d for d in loaded if d not in _CUP_DIVISIONS]
    profiles = [p for p in (league_profile(analytics_db, loaded[d], d) for d in divs) if p]
    if len(profiles) < 2:
        return None

    if re.search(r"draw|competitiv|unpredictable|\beven\b|tight", q):
        metric, label = "draws", "draw rate"
    elif re.search(r"home advantage|\bhome\b", q):
        metric, label = "home", "home advantage"
    elif re.search(r"defensive|low[- ]?scoring|fewe(r|st) goals", q):
        metric, label = "fewest", "fewest goals"
    else:
        metric, label = "goals", "goals per game"

    def metric_value(p: LeagueProfile) -> float:
        if metric == "draws":
            return p.draw_pct
        if metric == "home":
            return p.home_win_pct - p.away_win_pct
        if metric == "fewest":
            return -p.goals_per_game
        return p.goals_per_game

    profiles.sort(key=metric_value, reverse=True)
    rows = [
        {
            "League": division_name(p.division),
            "Season": season_label(p.season),
            "Goals/g": round(p.goals_per_game, 2),
            "Home %": round(p.home_win_pct),
            "Draw %": round(p.draw_pct),
            "Away %": round(p.away_win_pct),
            "O2.5 %": round(p.over25_pct),
            "BTTS %": round(p.btts_pct),
        }
        for p in profiles
    ]
    top = profiles[0]
    if metric == "home":
        detail = f"a {top.home_win_pct - top.away_win_pct:.0f}-point home-win edge"
    elif metric == "draws":
        detail = f"{top.draw_pct:.0f}% draws"
    else:
        detail = f"{top.goals_per_game:.2f} goals per game"
    return Reply(
        f"**League styles compared** — highest {label}: **{division_name(top.division)}** "
        f"({detail}).",
        table=rows,
        suggestions=["Top scorers in La Liga", "Who will win the league?"],
    )


def _intent_season_compare(q: str, analytics_db: Path, live_db: Path | None) -> Reply | None:
    if not re.search(
        r"(this season|form) (vs|versus|against|compared? to|and) [\w ]*(last|previous)"
        r"|(vs|versus|compared? to|better than|worse than|improved (on|from|since)) "
        r"(last|previous) (season|year|campaign)"
        r"|season on season|season by season|year on year|last season vs this",
        q,
    ):
        return None
    with AnalyticsDB(analytics_db) as adb:
        loaded = _loaded_divisions(adb)
        if not loaded:
            return None
        index = _team_index(adb, loaded)
        named = _resolve_teams(q, index)
        if not named:
            return None
        display, division, _s = named[0]
        seasons = sorted(
            [s for s, d, _n in adb.seasons_loaded() if d == division], key=season_sort_key
        )
    if len(seasons) < 2:
        return None
    s_old, s_new = seasons[-2], seasons[-1]
    years = [int(y) for y in re.findall(r"\b(19|20)\d{2}\b", q)]
    if years:
        matched = [
            s for s in seasons if _season_years(s)[1] in years or _season_years(s)[0] in years
        ]
        if len(matched) >= 2:
            s_old, s_new = matched[-2], matched[-1]

    from soccer.dashboard.data import TeamDossier, team_dossier

    d_new = team_dossier(analytics_db, division, s_new, display)
    d_old = team_dossier(analytics_db, division, s_old, display)
    if d_new is None or d_old is None:
        return None

    def row(d: TeamDossier) -> dict[str, Any]:
        return {
            "Season": season_label(d.season),
            "Pos": d.position,
            "P": d.played,
            "W-D-L": f"{d.won}-{d.drawn}-{d.lost}",
            "GF": d.goals_for,
            "GA": d.goals_against,
            "GD": d.goal_difference,
            "Pts": d.points,
            "PPG": round(d.points / d.played, 2) if d.played else 0.0,
        }

    delta = d_new.points - d_old.points
    verb = "up" if delta > 0 else "down" if delta < 0 else "level with"
    return Reply(
        f"**{d_new.team} — {season_label(d_old.season)} to {season_label(d_new.season)}**\n\n"
        f"- {season_label(d_new.season)}: **{d_new.points} pts** ({_ordinal(d_new.position)}), "
        f"vs {d_old.points} pts ({_ordinal(d_old.position)}) in {season_label(d_old.season)}\n"
        f"- That's **{verb} {abs(delta)} points** on the season "
        f"({d_new.points / d_new.played:.2f} vs {d_old.points / d_old.played:.2f} ppg)",
        table=[row(d_old), row(d_new)],
        suggestions=[f"Tell me about {d_new.team}", f"Is {d_new.team} overperforming their xG?"],
        chart=(
            {
                "kind": "trajectory",
                "data": d_new.trajectory,
                "previous": d_old.trajectory,
                "previous_label": season_label(d_old.season),
            }
            if d_new.trajectory and d_old.trajectory
            else None
        ),
    )


def _ordinal(n: int) -> str:
    suffix = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def _fallback(q: str, analytics_db: Path) -> Reply:
    return Reply(
        "I'm not sure how to answer that yet. I can help with match forecasts and predicted "
        "scores, team reports, league tables (any loaded league or past season), top scorers "
        "and player comparisons, scouting profiles, head-to-head records, form, "
        "over/under-performance (xG), all-time records and titles, league style comparisons, "
        "model accuracy and betting backtests, fixtures, live scores and latest results, "
        "and best defences and clean sheets.",
        suggestions=_EXAMPLES[:4],
    )
