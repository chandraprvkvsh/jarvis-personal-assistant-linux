# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
""" "how many runs did I do this week?" got "I could not look that up just now" (d3.05): the
model has no tool that reads Vitalis entries back (by design: health entries are not read out in chat), tried to
answer anyway, and the invented-items guard blocked it. The turn now gets a fixed, honest reason, with no model call
and no tool call. Nothing about reading health back is loosened."""

from __future__ import annotations

import pytest

from personal_assistant.agent import health_readback

from .helpers import Model, Searx, make_rt, reply, turn

pytestmark = pytest.mark.anyio

ASKS = [
    "how many runs did I do this week?",
    "How many runs have I done this month",
    "how many km did I run this week",
    "how many workouts did I do this week",
    "how many walks did I go on yesterday",
    "how many steps did I walk today",
    "what did I eat today?",
    "what have I eaten this week",
    "show my runs this week",
    "list my workouts",
    "is hafte kitne runs kiye",
]
NOT_ASKS = [
    "how many runs did India score",
    "log a 5 km run this morning",
    "I was thinking about running a marathon next year",
    "how many tasks did I finish this week?",
    "how many hours of deep work did I do this week",
    "what should I eat for dinner",
    "how many times did I go to the gym this week",
]


@pytest.mark.parametrize("text", ASKS)
def test_matches(text):
    assert health_readback.reply(text) == health_readback.READBACK


@pytest.mark.parametrize("text", NOT_ASKS)
def test_does_not_match(text):
    assert health_readback.reply(text) is None


async def test_turn_answers_with_the_reason_and_no_model(tmp_path):
    model = Model("You did 3 runs.")
    rt = make_rt(tmp_path, model, Searx())
    evs = await turn(rt, "how many runs did I do this week?")
    assert reply(evs) == health_readback.READBACK
    assert model.calls == 0
    assert not [e for e in evs if e.type in {"tool_started", "approval_required"}]
    assert rt.conn.execute("SELECT COUNT(*) FROM actions").fetchone()[0] == 0
