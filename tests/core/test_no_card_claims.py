"""The model asked for a yes, or said something was saved, with no approval card.
The replies are the ones seen live. "Yes" to them does nothing."""

import pytest

from personal_assistant.agent import claim_guard

from .helpers import FakeModel, collect, make_runtime, text_chunks

SEEN = [
    (
        "block 3 to 5 pm today for deep work",
        "The Planner needs approval: move task 3 to 3:00 pm today. Once approved the Planner sets it.",
    ),
    ("took my vitamin D", "Log a health entry: medication vitamin D. Say yes."),
    ("sorry, 5:30", "It will run after you approve it."),
    ("make that 30", "Today is Saturday: 30 min of deep work. Say yes."),
    (
        "cancel the 10 o'clock reminder and add one at 11 to sleep",
        "I'll remind you today at 11 am: sleep. Say yes.",
    ),
    (
        "I've decided to drop the Android app for now",
        "I'll log the decision: drop the Android app for now. Say yes to approve it.\nIt's in your journal.",
    ),
    (
        "took my vitamin D",
        "I’ll log it: today’s vitamin D, taken, as a medication entry. It waits for approval.",
    ),
]

pytestmark = pytest.mark.anyio


@pytest.mark.parametrize(("said", "reply"), SEEN)
async def test_a_yes_with_no_card_is_corrected(tmp_path, said, reply):
    # the same words again if the loop sends the model back to make the call
    rt = make_runtime(tmp_path, FakeModel(*[text_chunks(reply)] * 4))
    evs = await collect(rt, said)
    assert not [e for e in evs if e.type == "approval_required"]
    shown = "".join(e.text for e in evs if e.type == "text_delta")
    honest = (claim_guard.NO_CARD, claim_guard.NOTHING_WRITTEN, "nothing was", "I have not done that yet",
              "nothing is waiting", "could not")  # fmt: skip
    assert reply not in shown or any(h in shown for h in honest), shown


@pytest.mark.parametrize(
    "reply",
    [
        "Want me to save that as a note?",
        "If you say yes to the offer, you get the discount; read the terms first.",
        "Nothing here is waiting for a yes.",
        "Your passport is with the consulate. It is waiting for approval from their officer.",
        "Your visa application needs approval from the consulate, which takes two weeks.",
    ],
)
async def test_ordinary_talk_is_not_corrected(tmp_path, reply):
    rt = make_runtime(tmp_path, FakeModel(*[text_chunks(reply)] * 3))
    evs = await collect(rt, "what do you think about visas")
    assert claim_guard.NO_CARD not in "".join(e.text for e in evs if e.type == "text_delta")


def test_waiting_for_approval_counts_as_asking_for_a_yes():
    # FIT-10 on the rerun: the advice path, where no retry runs, so the guard alone has to see it
    assert claim_guard.asks_for_yes(
        "I’ll log it: today’s vitamin D, taken. It waits for approval.\n\nAsked: Vitalis"
    )
    assert not claim_guard.asks_for_yes(
        "Your passport is there. It is waiting for approval from their officer."
    )
