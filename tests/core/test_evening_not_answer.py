# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""After "let's do my evening review" the next three things said were
"how is my work-life balance this week?", "log two hours of deep work on the pitch deck" and "I spent 400 rupees on lunch
today". Each was taken as the answer to the review's open question ("Save that for what went well today?").

A request the fast path knows as a command, and a question, are not answers: they are handled as usual and the review's
question stays open. Everything else is still an answer."""

from __future__ import annotations

import time

import pytest

from .helpers import collect, make_runtime, types

pytestmark = pytest.mark.anyio
Q = [("well", "What went well today?"), ("open", "What is still open, and where does it go tomorrow?")]


def _open_review(rt, cid="c"):
    rt.assistant._evening_wait[cid] = (list(Q), time.monotonic())


def _evening_cards(rt):
    return rt.conn.execute("SELECT count(*) FROM actions WHERE tool='rituals.evening_answer'").fetchone()[0]


@pytest.mark.parametrize(
    "said",
    [
        "log two hours of deep work on the pitch deck",
        "what time is it?",
        "remind me to call the bank tomorrow at 11",
        "add a task to send the invoice",
        "what is on my plate today?",
    ],
)
async def test_a_command_is_not_an_evening_answer(tmp_path, said):
    rt = make_runtime(tmp_path, None)
    _open_review(rt)
    evs = await collect(rt, said)
    assert _evening_cards(rt) == 0, [getattr(e, "text", "") for e in evs]
    assert not any("Save that for" in getattr(e, "text", "") for e in evs)
    assert rt.assistant._evening_wait["c"][0] == Q  # the question is still open


async def test_a_question_is_not_an_evening_answer(tmp_path):
    rt = make_runtime(tmp_path, None)  # no model: the question gets the offline line, never an answer card
    _open_review(rt)
    evs = await collect(rt, "how is my work-life balance this week?")
    assert _evening_cards(rt) == 0
    assert not any("Save that for" in getattr(e, "text", "") for e in evs)
    assert rt.assistant._evening_wait["c"][0] == Q


@pytest.mark.parametrize(
    "said",
    [
        "I closed the Acme pilot and finished the deck",
        "the investor call went well",
        "Honestly not much, but I did call the bank",
        "pricing page copy, moving it to Friday",
    ],
)
async def test_an_answer_is_still_an_answer(tmp_path, said):
    rt = make_runtime(tmp_path, None)
    _open_review(rt)
    evs = await collect(rt, said)
    assert "approval_required" in types(evs) and _evening_cards(rt) == 1
    assert rt.assistant._evening_wait["c"][0] == Q[1:]


async def test_the_answer_can_follow_the_command(tmp_path):
    rt = make_runtime(tmp_path, None)
    _open_review(rt)
    await collect(rt, "what time is it?")
    await collect(rt, "I closed the Acme pilot")
    assert _evening_cards(rt) == 1


# "I'm wiped out after this week" was answered with a card to save it as tonight's answer
@pytest.mark.parametrize(
    "said",
    [
        "I'm wiped out after this week",
        "I\u2019m so exhausted.",
        "I am completely worn out from the investor calls",
        "I'm burnt out this week",
    ],
)
async def test_saying_you_are_worn_out_is_not_an_evening_answer(tmp_path, said):
    rt = make_runtime(tmp_path, None)
    _open_review(rt)
    evs = await collect(rt, said)
    assert _evening_cards(rt) == 0, [getattr(e, "text", "") for e in evs]
    assert not any("Save that for" in getattr(e, "text", "") for e in evs)
    assert rt.assistant._evening_wait["c"][0] == Q


@pytest.mark.parametrize(
    "said", ["the team was wiped out but we shipped", "I am drained of ideas but the demo went well"]
)
async def test_a_longer_answer_that_mentions_tiredness_is_still_an_answer(tmp_path, said):
    rt = make_runtime(tmp_path, None)
    _open_review(rt)
    await collect(rt, said)
    assert _evening_cards(rt) == 1
