# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""With two reminders waiting for approval, "what reminders do I have?" was
answered "You have one reminder: call Priya tonight. The two others you added are still waiting for your approval." and
then "I have not done that yet. Please say it again." The claim guard read the true recap as a claim of a new change.

A recap of cards that really are waiting, in a turn that asked for no change, is not a claim. Everything else is."""

from __future__ import annotations

import pytest

from personal_assistant.agent import loop

from .helpers import FakeModel, call_chunks, collect, make_runtime, text_chunks, types

pytestmark = pytest.mark.anyio
RECAP = (
    "You have one reminder: call Priya tonight. The other one you added is still waiting for your approval."
)


def text_of(evs):
    return "".join(e.text for e in evs if e.type == "text_delta")


async def _queue_one(rt) -> None:
    evs = await collect(rt, "remind me to call the bank tomorrow at 11")
    assert "approval_required" in types(evs)


async def test_a_true_recap_of_waiting_cards_is_left_alone(tmp_path):
    m = FakeModel(call_chunks("momentum__reminders", ["{}"]), text_chunks(RECAP))
    rt = make_runtime(tmp_path, m)
    await _queue_one(rt)
    said = text_of(await collect(rt, "what reminders do I have?"))
    assert "waiting for your approval" in said
    assert loop.NOTHING_DONE not in said and "have not done" not in said
    assert rt.conn.execute("SELECT count(*) FROM audit_log WHERE event='claim_guard'").fetchone()[0] == 0


async def test_the_same_words_with_nothing_waiting_are_still_a_claim(tmp_path):
    m = FakeModel(
        text_chunks("Your reminder is waiting for your approval."),
        text_chunks("It is waiting for your approval."),
    )
    rt = make_runtime(tmp_path, m)
    await collect(rt, "what reminders do I have?")
    assert rt.conn.execute("SELECT count(*) FROM audit_log WHERE event='claim_guard'").fetchone()[0] >= 1


async def test_a_new_claim_beside_the_recap_is_still_caught(tmp_path):
    said = "I've added the dentist reminder too; it is waiting for your approval."
    m = FakeModel(text_chunks(said), text_chunks(said))
    rt = make_runtime(tmp_path, m)
    await _queue_one(rt)
    await collect(rt, "what reminders do I have?")
    assert rt.conn.execute("SELECT count(*) FROM audit_log WHERE event='claim_guard'").fetchone()[0] >= 1


async def test_a_write_request_keeps_the_full_guard(tmp_path):
    said = "The dentist reminder is waiting for your approval."
    m = FakeModel(text_chunks(said), text_chunks(said))
    rt = make_runtime(tmp_path, m)
    await _queue_one(rt)
    out = text_of(await collect(rt, "also set one for the dentist at some point next week please"))
    assert "waiting for your approval" not in out


def test_helper_only_drops_the_waiting_phrase():
    assert (
        loop.claim_text("It is still waiting for your approval.", pending=True, write_wanted=False).count(
            "approval"
        )
        == 0
    )
    assert "queued" in loop.claim_text(
        "I queued it; awaiting your approval.", pending=True, write_wanted=False
    )
    same = "It is still waiting for your approval."
    assert loop.claim_text(same, pending=False, write_wanted=False) == same
    assert loop.claim_text(same, pending=True, write_wanted=True) == same
