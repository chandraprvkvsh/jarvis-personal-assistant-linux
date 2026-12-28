"""Joined answers (a sleep question also asks Vitalis) and (a career decision names Momentum)."""

from __future__ import annotations

import asyncio
import sqlite3
from types import SimpleNamespace
from uuid import uuid4

import pytest

from personal_assistant.agent.routing import dispatch as rd
from personal_assistant.contracts.events import Crisis, CrisisCard, TextDelta, TurnDone


def _db(content: str, sources: tuple[str, ...]) -> SimpleNamespace:
    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, content TEXT, source TEXT)")
    conn.execute("CREATE TABLE message_context (message_id INTEGER, source TEXT, included INTEGER)")
    conn.execute("INSERT INTO messages VALUES (1, ?, 'text')", (content,))
    conn.executemany("INSERT INTO message_context VALUES (1, ?, 1)", [(s,) for s in sources])
    return SimpleNamespace(conn=conn)


@pytest.mark.parametrize(
    ("content", "sources", "want"),
    [
        ("You have 19 open tasks. Which matters more to you?", ("momentum",), "\n\nAsked: Momentum"),
        ("You have 19 open tasks. Which matters more to you?", (), ""),  # not built from Momentum's data
        ("Which offer do you mean?", ("momentum",), ""),  # only a question back
        ("Got it. Which offer do you mean?", ("momentum",), ""),  # says nothing from the app
        ("1. Which offer do you mean?", ("momentum",), ""),  # a list number is not a figure
    ],
)
def test_advice_ending_in_a_question_is_attributed_only_when_built_from_the_app(content, sources, want):
    st = rd.TurnRoute(decision=rd.Decision(("productivity",), "rules", 1.0, body="x"), asked=["Momentum"])
    assert rd._attribution(_db(content, sources), st, [], 1, "text") == want


async def _collect(events):
    return [ev async for ev in events]


def _sleep(monkeypatch, text: str, source: str = "text", verdict: str = "pass") -> str:
    async def check(a, t):
        return verdict, None

    async def today(a):
        return {}

    monkeypatch.setenv("PA_ROUTING", "1")
    monkeypatch.setattr(rd, "_vitalis_check", check)
    monkeypatch.setattr(rd, "_vitalis_today", today)
    monkeypatch.setattr(rd, "_amend", lambda *a, **k: None)
    turn = uuid4()
    events = [TextDelta(turn_id=turn, text="6 h 30 min."), TurnDone(turn_id=turn, message_id=1)]
    out = asyncio.run(_collect(rd.vitalis_for_sleep(SimpleNamespace(), text, source, events)))
    assert isinstance(out[-1], TurnDone)
    return "".join(e.text for e in out if isinstance(e, TextDelta))


def test_a_sleep_question_also_asks_vitalis(monkeypatch):
    out = _sleep(monkeypatch, "how did I sleep this week")
    assert out.startswith("6 h 30 min.") and out.endswith("Asked: Vitalis")


@pytest.mark.parametrize(
    ("text", "source", "verdict"),
    [
        ("how did I sleep this week", "voice", "pass"),
        ("how did I sleep this week", "text", "blocked"),
        ("how did I sleep this week", "text", "down"),
        ("how many coffees did I have", "text", "pass"),
    ],
)
def test_vitalis_is_not_named_otherwise(monkeypatch, text, source, verdict):
    assert _sleep(monkeypatch, text, source, verdict) == "6 h 30 min."


def test_nothing_is_added_after_a_crisis_card(monkeypatch):
    async def never(*a):
        raise AssertionError("Vitalis must not be asked")

    monkeypatch.setenv("PA_ROUTING", "1")
    monkeypatch.setattr(rd, "_vitalis_check", never)
    events = [Crisis(card=CrisisCard(title="t", body="b")), TurnDone(turn_id=uuid4(), message_id=1)]
    out = asyncio.run(
        _collect(rd.vitalis_for_sleep(SimpleNamespace(), "how did I sleep this week", "text", events))
    )
    assert out == events


def test_the_life_log_answer_does_not_wait_for_vitalis(monkeypatch):
    asked = []

    async def check(a, t):
        asked.append(t)
        return "down", None

    async def first():
        turn = uuid4()
        events = [TextDelta(turn_id=turn, text="6 h."), TurnDone(turn_id=turn, message_id=1)]
        gen = rd.vitalis_for_sleep(SimpleNamespace(), "how did I sleep this week", "text", events)
        ev = await gen.__anext__()
        await gen.aclose()
        return ev

    monkeypatch.setenv("PA_ROUTING", "1")
    monkeypatch.setattr(rd, "_vitalis_check", check)
    assert asyncio.run(first()).text == "6 h."
    assert asked == []
