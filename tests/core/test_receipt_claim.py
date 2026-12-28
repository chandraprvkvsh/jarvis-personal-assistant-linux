# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""A reply that copies the tools' own receipt lines with no tool call is never shown.

Live miss (twice in one run): "i need to finish the pitch deck by friday" and "ad a taks to renew passport" were
answered "Added momentum task: finish the pitch deck (due 2027-01-01) (no undo)" and "Added momentum task: renew
passport (no undo)" with NO tool call: the model copied the router's earlier receipts from the conversation, and the
Planner had neither task. The claim guard only counted a bare "Added ..." as a claim when the sentence had an "add /
remind / mark" word, and neither of these has one ("ad" is a typo, "I need to" is a statement).

A receipt line is something only a tool writes. A NEW one (not already in the conversation: a recap repeats real
receipts) with no write call behind it is a false claim whatever the user said. When the user did not ask for a change
in so many words it is replaced by one honest line and the model is NOT sent back (a nudge could push it into a write
nobody asked for); when a change was asked, the existing claim guard sends it back once, as before.
"""

from __future__ import annotations

import time

import pytest

from personal_assistant.agent import loop
from personal_assistant.agent.loop import CLAIMS_RECEIPT, claims_action, new_receipts

from .helpers import FakeModel, collect, make_runtime, text_chunks

pytestmark = pytest.mark.anyio
LIVE_A = "Added momentum task: finish the pitch deck (due 2027-01-01) (no undo)"
LIVE_B = "Added momentum task: renew passport (no undo)"


def seeded(tmp_path, m):
    """A runtime whose conversation already holds a real router receipt (what the model copies from)."""
    rt = make_runtime(tmp_path, m)
    rt.assistant._ensure_conv("c", "tasks")
    rt.assistant._save("c", "user", "add a task to send the investor update")
    rt.assistant._save(
        "c", "assistant", "Added momentum task: send the investor update (no undo)", source="router"
    )
    return rt


def text_of(evs):
    return "".join(e.text for e in evs if e.type == "text_delta")


@pytest.mark.parametrize(
    "said",
    [
        LIVE_A,
        LIVE_B,
        "Added business-hub task: call the investor (no undo)",
        "Reminder set in the Planner for 2026-12-24 at 06:00.",
        "Repeating reminder set in the Planner: every Monday at 9:00 am, first on 2026-12-28.",
        "Marked momentum task 4 done.",
        "Due date set to 2026-12-28 in momentum.",
        "Snoozed the reminder. [stretch]",
        "Okay.\nAdded momentum task: renew passport (no undo)",
    ],
)
def test_a_copied_receipt_is_a_claim_even_when_no_write_word_was_said(said):
    assert new_receipts(said, []), said
    assert new_receipts(said, ["Added momentum task: send the investor update (no undo)"]), said
    assert claims_action(said, True), said


def test_a_recap_of_receipts_that_exist_is_not_a_new_claim():
    earlier = [
        "Added momentum task: send the investor update (no undo)",
        "Reminder set in the Planner for 2026-12-24 at 06:00.",
    ]
    recap = "Here is what we did:\n- Added momentum task: send the investor update (no undo)\n- Reminder set in the Planner for 2026-12-24 at 06:00."
    assert not new_receipts(recap, earlier)
    assert new_receipts(recap + "\n- Added momentum task: renew passport (no undo)", earlier)


@pytest.mark.parametrize(
    "said",
    [
        "You added three tasks yesterday.",
        "The pitch deck is due Friday.",
        "Which task do you mean?",
        "I can't delete tasks from here.",
        "Reminders are set on the Planner's Reminders page.",
        "There is no undo for a finished task.",
    ],
)
def test_ordinary_sentences_are_not_receipts(said):
    assert not new_receipts(said, []), said
    assert not claims_action(said, False), said


def test_receipt_pattern_is_linear():
    for s in ("added " * 40_000, "(no " * 50_000, "\n" * 100_000, "reminder set in the " * 20_000):
        t = time.perf_counter()
        CLAIMS_RECEIPT.search(s)
        assert time.perf_counter() - t < 0.2, s[:20]


@pytest.mark.parametrize(
    ("said_by_user", "copied"),
    # the first live sentence ("i need to finish the pitch deck by friday") is now proposed on a card with
    # no model call (tests/core/test_plain_tasks.py), so the model's copy is tested with wording the rules skip
    [("the pitch deck has to be finished by friday", LIVE_A), ("ad a taks to renew passport", LIVE_B)],
)
async def test_the_live_copy_is_never_shown_and_the_owner_reads_the_honest_line(
    tmp_path, said_by_user, copied
):
    m = FakeModel(text_chunks(copied))
    rt = seeded(tmp_path, m)
    evs = await collect(rt, said_by_user)
    said = text_of(evs)
    assert "Added momentum task" not in said and "2027-01-01" not in said
    assert said.strip() == loop.RECEIPT_COPIED
    assert len(m.requests) == 1  # not sent back: nothing pushes the model into a write nobody asked for
    assert not any(e.type in ("tool_started", "approval_required") for e in evs)
    row = rt.conn.execute("SELECT outcome, detail_json FROM audit_log WHERE event='claim_guard'").fetchone()
    assert row[0] == "replaced" and "receipt_without_call" in row[1]


async def test_a_copy_with_no_receipt_in_the_conversation_is_corrected_too(tmp_path):
    m = FakeModel(text_chunks(LIVE_B))
    rt = make_runtime(tmp_path, m)
    said = text_of(await collect(rt, "ad a taks to renew passport"))
    assert said.rstrip().endswith(loop.RECEIPT_COPIED)


async def test_when_a_change_was_asked_the_copy_is_sent_back_once_then_replaced(tmp_path):
    copied = "Reminder set in the Planner for 2026-12-24 at 06:00."
    m = FakeModel(text_chunks(copied), text_chunks(copied))
    rt = seeded(tmp_path, m)
    said = text_of(await collect(rt, "could you schedule an early start for me"))
    assert "Reminder set" not in said and loop.NOTHING_DONE in said
    assert len(m.requests) == 2 and "No tool was called" in m.requests[1]["messages"][-1]["content"]


async def test_a_recap_of_real_receipts_is_shown_as_it_is(tmp_path):
    recap = "So far:\n- Added momentum task: send the investor update (no undo)"
    m = FakeModel(text_chunks(recap))
    rt = seeded(tmp_path, m)
    said = text_of(await collect(rt, "recap this conversation for me"))
    # Not taken for a copied receipt (this file's rule). Main's own rule (voice E2E, the same day) reads any
    # "(no undo)" line with no call as a claim and asks the model once more; both rules are kept.
    assert loop.RECEIPT_COPIED not in said
    assert len(m.requests) == 2 and "No tool was called" in m.requests[1]["messages"][-1]["content"]


async def test_a_question_after_a_receipt_still_streams_and_is_not_held(tmp_path):
    m = FakeModel(text_chunks("Hello there. ", "Nothing else to add."))
    rt = seeded(tmp_path, m)
    evs = await collect(rt, "how are you doing?")
    assert text_of(evs).startswith("Hello there.")
    assert rt.conn.execute("SELECT count(*) FROM audit_log WHERE event='claim_guard'").fetchone()[0] == 0


# ---- review pass: a recap of real receipts, however old or reworded, is not a copied receipt ----
def test_a_recap_that_drops_the_undo_note_is_not_new():
    from personal_assistant.agent.loop import new_receipts

    earlier = ["Added momentum task: send the investor update (no undo)", "Sure, anything else?"]
    assert not new_receipts("So far:\n- Added momentum task: send the investor update", earlier)
    assert not new_receipts("Added momentum task: send the investor update (no undo).", earlier)
    assert new_receipts("Added momentum task: finish the pitch deck (no undo)", earlier)


async def test_a_recap_of_a_receipt_older_than_the_model_window_is_shown(tmp_path):
    recap = "So far today:\n- Added momentum task: send the investor update (no undo)"
    rt = seeded(tmp_path, FakeModel(text_chunks(recap)))
    for i in range(15):  # 30 more messages: the receipt is far outside the 14 the model is shown
        rt.assistant._save("c", "user", f"chat line {i}")
        rt.assistant._save("c", "assistant", f"reply line {i}")
    said = text_of(await collect(rt, "tell me everything we put on my list so far"))
    assert "send the investor update" in said and loop.RECEIPT_COPIED not in said
