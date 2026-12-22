"""A question about a club is answered from that club's league, not the default one."""

from __future__ import annotations

from pathlib import Path

import pytest

from soccer.dashboard.assistant import Reply, answer
from tests.assistant_bank import build_store


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    return build_store(tmp_path_factory.mktemp("club_league"))


def ask(store: tuple[Path, Path], q: str, previous: Reply | None = None) -> Reply:
    analytics, live = store
    return answer(q, analytics, live, previous.context if previous else None)


@pytest.mark.parametrize(
    ("question", "intent"),
    [
        ("Celtic form", "form"),
        ("is Celtic in form?", "form"),
        ("where are Celtic in the table", "standings"),
        ("Celtic clean sheets", "defence"),
        ("Celtic unbeaten run", "records"),
        ("Arsenal clean sheets", "defence"),  # used to name the league's leader instead
        ("Arsenal unbeaten run", "records"),
    ],
)
def test_the_club_asked_about_is_the_one_answered(
    store: tuple[Path, Path], question: str, intent: str
) -> None:
    club = "Arsenal" if "Arsenal" in question else "Celtic"
    reply = ask(store, question)
    assert reply.intent == intent
    assert reply.text.startswith(f"**{club}**"), reply.text


def test_a_chat_about_one_league_does_not_capture_a_club_from_another(
    store: tuple[Path, Path],
) -> None:
    first = ask(store, "who's top of the Premier League?")
    second = ask(store, "Celtic form", first)
    assert second.text.startswith("**Celtic**"), second.text
    # ...and the conversation has moved to that club's league.
    assert "Scottish Premiership" in ask(store, "and the table?", second).text


def test_questions_without_a_club_keep_their_league(store: tuple[Path, Path]) -> None:
    assert "Premier League form" in ask(store, "who is in form?").text
    scotland = ask(store, "Scottish Premiership table")
    assert "Scottish Premiership form" in ask(store, "who is in form?", scotland).text
    assert "Scottish Premiership" in ask(store, "most clean sheets in Scotland").text


@pytest.mark.parametrize(
    ("question", "intent"),
    [
        ("who is in form in the Scottish Premiership", "form"),  # not also the "prem"
        ("Scottish Premiership vs Premier League, more goals?", "league_compare"),
        ("compare the prem and la liga", "league_compare"),
    ],
)
def test_one_league_name_is_not_read_as_two(
    store: tuple[Path, Path], question: str, intent: str
) -> None:
    assert ask(store, question).intent == intent


def test_a_long_club_name_does_not_use_up_the_question(tmp_path: Path) -> None:
    from tests.test_dashboard_data import seed_results

    path = tmp_path / "analytics.duckdb"
    clubs = ["New York Red Bulls", "Go Ahead Eagles", "Chicago", "Dallas"]
    seed_results(path, division="USA", teams=clubs)
    for club in clubs:
        for question in (club, f"{club} results", f"{club} xg"):
            reply = answer(question, path)
            assert reply.intent == "team", question
            assert reply.text.startswith(f"**{club}**"), question
    # A longer question the data can't answer still gets an honest "not sure".
    assert answer("New York Red Bulls ticket prices next month", path).intent == "fallback"
