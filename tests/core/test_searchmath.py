"""Catalogue MTH-09, MTH-11, MTH-14 and MUL-10."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from personal_assistant.agent import quickmath, websearch

NOW = datetime(2026, 12, 25, 11, 30, tzinfo=ZoneInfo("Asia/Kolkata"))


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("how many ml in 2 cups", "2 US cups is about 473 ml. With 250 ml metric cups it is 500 ml."),
        ("convert 5 km to miles", "5 km is about 3.11 miles."),
        ("what is 100 f in c?", "100 °F is about 37.8 °C."),
        ("how many grams in half a kg", "0.5 kg is about 500 grams."),
        (
            "what time is it in San Francisco",
            "It is 10:00 PM on Thursday 24 December in San Francisco (13 h 30 min behind you).",
        ),
        ("what's the date 45 days from today", "Monday 8 February 2027 (45 days from today)."),
        ("what day was it 1 week ago", "Friday 18 December 2026 (1 week ago)."),
        ("date in 2 months", "Thursday 25 February 2027 (2 months from today)."),
    ],
)
def test_computed_replies(text: str, want: str) -> None:
    assert quickmath.reply(text, NOW) == want


@pytest.mark.parametrize(
    "text",
    [
        "convert 5 km to kg",
        "how many ml in 2 cups and add a task to buy milk",
        "how many mg of paracetamol in 2 tablets",
        "what time is it",
        "what time is it in the morning",
        "when is the board deck due, and how many days from now",
        "remind me 3 days from now to call Sam",
        "2 weeks ago",
        "3 days from now",
        "10 days later",
    ],
)
def test_other_messages_keep_their_path(text: str) -> None:
    assert quickmath.reply(text, NOW) is None


@pytest.mark.parametrize("text", ["search for standing desks", "google pitch deck templates", "look up ONDC"])
def test_a_plain_search_ask_is_recognised(text: str) -> None:
    assert websearch.search_ask(text)


@pytest.mark.parametrize(
    "text",
    ["search for meditation in my notes", "look up the gym task", "don't search for it", "find my keys"],
)
def test_own_things_and_refusals_are_not_a_search_ask(text: str) -> None:
    assert not websearch.search_ask(text)
