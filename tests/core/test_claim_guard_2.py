# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""A reply that claims a change (a proposal held, a task moved, saved, scheduled, created) while no
write tool ran this turn is never shown as it is.

Live miss: "Move the pricing page copy task to Monday" -> no tool call -> "Momentum is holding a proposal to move
'Finish pricing page copy' from Thu, Dec 24 to Mon, Dec 28. Open the Momentum UI to accept it."
`momentum.set_task_date` exists (needs approval; momentum then holds a proposal), so the honest line offers to queue it.
"""

from __future__ import annotations

import json
import re
import time

import pytest

from personal_assistant.agent import loop
from personal_assistant.agent.loop import CLAIMS_CHANGE, claims_action, honest_line

from .helpers import FakeModel, call_chunks, collect, make_runtime, text_chunks, types

pytestmark = pytest.mark.anyio
LIVE = (
    "Momentum is holding a proposal to move “Finish pricing page copy” from Thu, Dec 24 to Mon, Dec 28. "
    "Open the Momentum UI to accept it."
)


def text_of(evs):
    return "".join(e.text for e in evs if e.type == "text_delta")


@pytest.mark.parametrize(
    "said",
    [
        LIVE,
        "I've moved the pricing page copy task to Monday.",
        "The pricing page copy task has been moved to Monday.",
        "Done: it is now due Monday.",
        "I rescheduled it for Monday.",
        "Moved “Finish pricing page copy” to Mon, Dec 28.",
        "I created a proposal for Monday.",
        "Pricing copy wala task Monday pe shift kar diya.",
        "Task ko Monday pe move kar diya hai.",
        "Theek hai, date badal di.",
    ],
)
def test_change_claims_are_claims_when_a_change_was_asked(said):
    assert claims_action(said, True), said


@pytest.mark.parametrize(
    "said",
    [
        "Which task do you mean: the pricing page copy or the board deck?",
        "I can't move tasks from here.",
        "The pricing page copy is due Thursday.",
        "You have three tasks due this week.",
        "Should I move it to Monday or Tuesday?",
        "Kaunsa task move karna hai?",
    ],
)
def test_questions_and_facts_are_not_claims(said):
    assert not claims_action(said, True), said


def test_a_recap_is_not_a_change_claim_when_no_change_was_asked():
    assert not claims_action("Last week the board deck was moved to Friday.", False)


def test_honest_line_follows_tool_capability():
    assert (
        honest_line("Move the pricing page copy task to Monday", {"momentum.set_task_date"})
        == loop.NOTHING_MOVED
    )
    assert honest_line("Move the pricing page copy task to Monday", set()) == loop.CANNOT_MOVE
    assert honest_line("pricing wala task Monday pe shift kar do", set()) == loop.CANNOT_MOVE
    assert honest_line("add a task to call the bank", set()) == loop.NOTHING_DONE
    assert "not done" in loop.NOTHING_MOVED and "Planner" in loop.CANNOT_MOVE


def test_change_claims_are_linear():
    for s in ("the " * 40_000, "moved the " + "x " * 50_000, "“" + "a" * 100_000, "is now " * 20_000):
        t = time.perf_counter()
        CLAIMS_CHANGE.search(s)
        assert time.perf_counter() - t < 0.2, s[:20]


async def test_the_live_claim_is_sent_back_and_never_shown(tmp_path):
    m = FakeModel(text_chunks(LIVE), text_chunks(LIVE))
    rt = make_runtime(tmp_path, m)
    evs = await collect(rt, "Move the pricing page copy task to Monday")
    said = text_of(evs)
    assert "holding a proposal" not in said
    assert "No tool was called" in m.requests[1]["messages"][-1]["content"]
    assert said.strip().endswith((loop.NOTHING_MOVED, loop.CANNOT_MOVE))
    assert "approval_required" not in types(evs)
    rows = rt.conn.execute(
        "SELECT outcome, detail_json FROM audit_log WHERE event='claim_guard' ORDER BY id"
    ).fetchall()
    assert [r[0] for r in rows] == ["sent_back", "replaced"]
    assert all(json.loads(r[1]) == {"reason": "claim_without_call"} for r in rows)


async def test_a_hinglish_claim_is_sent_back(tmp_path):
    m = FakeModel(
        text_chunks("Pricing copy wala task Monday pe shift kar diya."),
        text_chunks("Kaunsa task, pricing copy?"),
    )
    rt = make_runtime(tmp_path, m)
    evs = await collect(rt, "pricing copy wala task Monday pe shift kar do")
    assert "shift kar diya" not in text_of(evs)
    assert len(m.requests) == 2 and "No tool was called" in m.requests[1]["messages"][-1]["content"]


async def test_a_real_set_task_date_call_is_not_touched(tmp_path):
    m = FakeModel(
        call_chunks("momentum__set_task_date", ['{"task_id": 4, "due_date": "2026-12-28"}']),
        text_chunks("Waiting for your approval to move it to Monday."),
    )
    rt = make_runtime(tmp_path, m)
    evs = await collect(rt, "Move the pricing page copy task to Monday")
    assert not re.search(r"have not done", text_of(evs))
    assert rt.conn.execute("SELECT count(*) FROM audit_log WHERE event='claim_guard'").fetchone()[0] == 0


# With the life logger's read-backs in the history, the model copied their shape for a sentence the
# logger did not take ("slpet 7 hrs last nite"): "I'll log for today, Wednesday: sleep duration 7. Say yes." with no
# proposal behind it, so a yes had nothing to approve.
FAKE_READBACKS = (
    "I'll log for today, Wednesday: sleep duration 7. Say yes.",
    "I'll log for today, Wednesday: yoga 45 min. Say yes.",
    "I'll log, health, needs one tap: slept 7 h. Approve it on the screen.",
    # after the first guard: the same promise in other words (live, second run)
    "Log 7 hours' sleep last night for you in health, needs one tap: sleep 7 h last night. Approve it on the screen.",
    "No gym today, logged for you in health, needs one tap: no gym today. Approve it on the screen.",
)


@pytest.mark.parametrize("said", FAKE_READBACKS)
def test_a_copied_log_read_back_is_a_claim_even_when_no_change_was_asked(said):
    assert claims_action(said, False), said


@pytest.mark.parametrize(
    "said",
    [
        "If they offer you the role, say yes.",
        "I'll log off now.",
        "You can approve it in the Planner.",
        "Should I log that, or give you advice on it?",
    ],
)
def test_ordinary_sentences_with_those_words_are_not_claims(said):
    assert not claims_action(said, False), said


async def test_a_copied_log_read_back_is_sent_back_and_never_shown(tmp_path):
    m = FakeModel(text_chunks(FAKE_READBACKS[1]), text_chunks(FAKE_READBACKS[1]))
    rt = make_runtime(tmp_path, m)
    # a real read-back was given a moment ago
    rt.assistant._daybook_batches["c"] = ("b", time.monotonic(), [])
    evs = await collect(rt, "plyd chess with the neighbour for like 45 mins")
    said = text_of(evs)
    assert "Say yes" not in said and said.strip() == loop.NOT_LOGGED, said
    assert "approval_required" not in types(evs)


def test_the_read_back_claim_pattern_is_linear():
    for s in ("I'll log " * 30_000, "I'll log " + "x " * 60_000, "say yes " * 30_000, "!" * 100_000):
        t = time.perf_counter()
        loop.copies_readback(s)
        assert time.perf_counter() - t < 0.3, s[:20]
