"""Which player, if any, a question names -- and which words are a league instead."""

from __future__ import annotations

from typing import cast

import pytest

from soccer.dashboard.assistant import _resolve_player, _resolve_players
from soccer.storage.analytics_db import AnalyticsDB


class _Archive:
    """Just the two lookups player resolution makes."""

    def player_stats_count(self) -> int:
        return 5

    def player_minutes(self) -> list[tuple[str, int]]:
        return [
            ("Stephen Ireland", 292),
            ("Stephen Antunes Eustáquio", 2000),
            ("Ellie Brazil", 900),
            ("Matt Holland", 500),
            ("Lionel Andrés Messi Cuccittini", 9000),
        ]


ADB = cast(AnalyticsDB, _Archive())


@pytest.mark.parametrize(
    "question",
    [
        "worst defence in league of ireland",
        "ireland table",
        "best defence in brazil",
        "top scorers in holland",
    ],
)
def test_a_league_name_is_not_a_player(question: str) -> None:
    assert _resolve_player(question, ADB) is None
    assert _resolve_players(question, ADB, frozenset()) == []


def test_a_full_name_beats_a_busier_player_sharing_one_word() -> None:
    assert _resolve_player("stephen ireland stats", ADB) == "Stephen Ireland"
    assert _resolve_player("how good is ellie brazil", ADB) == "Ellie Brazil"
    assert _resolve_players("compare messi and stephen ireland", ADB, frozenset()) == [
        "Lionel Andrés Messi Cuccittini",
        "Stephen Ireland",
    ]


def test_a_surname_still_works_beside_a_league() -> None:
    messi = "Lionel Andrés Messi Cuccittini"
    assert _resolve_player("messi goals in la liga", ADB) == messi
