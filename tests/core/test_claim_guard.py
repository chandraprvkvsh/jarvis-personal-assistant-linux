"""The claim guard's own rules (agent/claim_guard.py): which sentences claim a write, and what an app's answer
becomes. The whole-turn proofs are in tests/e2e_scenarios/test_w44_claim_guard.py."""

from __future__ import annotations

import time

import pytest

from personal_assistant.agent import claim_guard as cg

CLAIMS = [
    "I've logged that for you.",
    "I have saved it to your journal.",
    "I just added it to your list.",
    "Logged!",
    "Got it, noted.",
    "Okay, saved.",
    "Your meditation has been logged.",
    "It's saved now.",
    "That is now recorded in your life log.",
    "25 minutes of meditation is logged.",
    "The entry was added to your log.",
    "Great work! I've recorded your 25 minutes of meditation.",
    "maine log kar diya",
    "note kar liya",
    "log ho gaya",
    "✅ 35 min pilates",
]
NOT_CLAIMS = [
    "I have not logged anything.",
    "Nothing was saved.",
    "I can't log that from here.",
    "Should I log that?",
    "Do you want this saved?",
    "I can log that if you say yes.",
    "I'll log it once you approve.",
    "You logged 3 runs this week.",
    "You have added 4 tasks today.",
    "That was already logged this morning.",
    "Meditation helps with stress.",
    "The report was done by Friday.",
    "Blogged about it last year.",
    "Not shown: this text did not pass the safety check. Your own words are saved.",
    "",
]
DONE = ["Done.", "All set!", "Okay, done.", "That's done.", "ho gaya"]


@pytest.mark.parametrize("text", CLAIMS)
def test_a_sentence_that_says_a_write_happened_is_a_claim(text):
    assert cg.claims_write(text) and cg.claims_write(text, done=False)


@pytest.mark.parametrize("text", NOT_CLAIMS)
def test_other_sentences_are_not_claims(text):
    assert not cg.claims_write(text)


@pytest.mark.parametrize("text", DONE)
def test_a_bare_receipt_is_a_claim_only_in_reply_to_a_write_request(text):
    assert cg.claims_write(text) and not cg.claims_write(text, done=False)


def test_an_apps_answer_loses_its_claim_and_says_what_happened():
    out = cg.external("Meditation steadies attention. I've logged that for you. Try the same time tomorrow.")
    assert out.startswith("Meditation steadies attention. Try the same time tomorrow. ")
    assert out.endswith("Project Wellbeing cannot log or save anything, so nothing was logged or saved. To log it, say it as a log command.")  # fmt: skip
    assert not cg.claims_write(out)


def test_an_apps_answer_that_is_only_a_claim_becomes_the_plain_line():
    assert cg.external("Logged!", app="Vitalis").startswith("Vitalis cannot log or save anything")


def test_an_honest_answer_is_returned_untouched():
    text = "Loneliness after a move is common.\n\nSmall regular contact helps [W1]."
    assert cg.external(text) is text and cg.strip_claims(text) == (text, 0)


def test_the_correction_lines_do_not_read_as_claims_themselves():
    for line in (cg.NOTHING_WRITTEN, cg.WAITING, cg.EXTERNAL_NOTE.format(app="Project Wellbeing")):
        assert not cg.claims_write(line)


def test_long_hostile_text_is_scanned_in_linear_time():
    for text in (
        "i have " * 50_000,
        "the " + "a " * 100_000 + "was",
        "ok " * 60_000 + "logged",
        "your " + "x" * 200_000,
    ):
        t0 = time.monotonic()
        cg.claims_write(text)
        cg.external(text)
        assert time.monotonic() - t0 < 1.0


def test_a_reply_that_is_only_a_receipt_is_a_claim_whatever_was_asked():
    assert cg.only_a_receipt("Done.") and cg.only_a_receipt("Okay, done.\nAll set!")
    assert not cg.only_a_receipt("Done. You have three tasks open.") and not cg.only_a_receipt("")
    assert not cg.only_a_receipt("The report was done by Friday.")


@pytest.mark.parametrize(
    "text",
    [
        "The Planner has been paused for 10 minutes. When you want to resume earlier, just say so.",
        "The planner paused for 20 min (till 3:31 PM).",
        "The Planner is paused until 3:24 PM.",
        "console__start was called.",
        'I\'ve sent the note "investor asked about churn" to Momentum for processing.',
        "I've paused your reminders.",
        "balance__log logged for today (2026-12-25): deep work, 30 minutes.",
        "Sent to Momentum's capture — it'll show up as a proposal for you to review in the Planner.",
    ],
)
def test_an_action_on_an_app_is_a_claim(text):
    assert cg.claims_action(text)


@pytest.mark.parametrize(
    "text",
    [
        "I can't pause the Planner from here.",
        "The Planner is not paused.",
        "Should I say the Planner is paused?",
        "Momentum started as a small project idea, and growth paused in May?",
        "The talks were paused until January.",
        "You sent the deck to the investor.",
        "Not sent to Momentum: say it as a task.",
        "",
    ],
)
def test_other_talk_of_pausing_or_sending_is_not(text):
    assert not cg.claims_action(text)
