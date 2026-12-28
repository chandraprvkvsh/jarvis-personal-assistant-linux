""" "Yes, sir." / "Yeah, go ahead." to a spoken "Yes or no" did not approve
(right: only an exact yes does), went to the model as an ordinary turn, and the model SAID "Both approvals are done" /
"Done: momentum reminder 'update the roadmap' ...". The card was still waiting; nothing had run.

A short assent while a card is waiting is now treated as a request to change something, so the reply is held until a
tool call backs it, and "approvals are done" / "approved" with no call is a claim."""

from __future__ import annotations

import pytest

from personal_assistant.agent.loop import assent_to_pending, claims_action


@pytest.mark.parametrize(
    "said",
    [
        "Yes, sir.",
        "Yeah, go ahead.",
        "ok do it",
        "sure",
        "Go ahead",
        "haan kar do",
        "approve it",
        "yes please do that",
    ],
)
def test_a_short_assent_while_a_card_waits_wants_a_write(said: str) -> None:
    assert assent_to_pending(said, pending=True)
    assert not assent_to_pending(said, pending=False)


@pytest.mark.parametrize(
    "said",
    [
        "what's the date today?",
        "yesterday was long, what is on my plate for the rest of this week then",
        "no",
        "wait",
    ],
)
def test_other_words_do_not(said: str) -> None:
    assert not assent_to_pending(said, pending=True)


@pytest.mark.parametrize(
    "reply",
    [
        "Both approvals are done: momentum reminder 'send the invoice' at 2026-12-25T11:00.",
        "Done: momentum reminder 'update the roadmap' at 2026-12-25T16:00.",
        "Your reminder is approved.",
        "That has been approved and is now active.",
        "Approved. The reminder is set for tomorrow.",
    ],
)
def test_approved_with_no_call_is_a_claim_when_a_write_was_wanted(reply: str) -> None:
    assert claims_action(reply, True)


def test_a_question_about_approval_is_not_a_claim() -> None:
    assert not claims_action("Do you want this approved? Say yes or no.", True)
    assert not claims_action("It still needs to be approved on the screen.", True)
