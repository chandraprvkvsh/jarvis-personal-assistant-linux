"""a mis-heard command verb at the start of a spoken request is repaired only when the repair makes the router
match and the words as heard did not (acceptance "at a task ..."), plus two measured content mishearings."""

from __future__ import annotations

import pytest

from personal_assistant.agent import router
from personal_assistant.voice.speak.command_fuzz import repair_command
from personal_assistant.voice.speak.disfluency import clean_transcript


@pytest.mark.parametrize(
    ("heard", "want"),
    [
        ("at a task to renew the office lease.", "add a task to renew the office lease."),
        ("And a task to buy milk", "add a task to buy milk"),
        ("Ad task: call the bank", "add task: call the bank"),
        ("Had a task to send the deck", "add a task to send the deck"),
        ("Lock 30 minutes of YouTube", "log 30 minutes of YouTube"),
        ("Look 20 minutes of Twitter.", "log 20 minutes of Twitter."),
        ("Rewind me to call Priya", "remind me to call Priya"),
    ],
)
def test_verb_is_repaired_when_that_makes_a_command(heard: str, want: str) -> None:
    out = repair_command(heard)
    assert out == want
    assert router.route(out) is not None and router.route(heard) is None


@pytest.mark.parametrize(
    "text",
    [
        "at the meeting I said we would ship",  # not a command either way
        "and then what happened",
        "add a task to renew the office lease",  # already a command: unchanged
        "look at my calendar",
        "lock the door at night",
        "had lunch with Asha",
        "at a time like this nothing works",  # the repair would not route either
        "",
    ],
)
def test_other_speech_is_left_alone(text: str) -> None:
    assert repair_command(text) == text


def test_clean_transcript_applies_it() -> None:
    assert clean_transcript("at a task to renew the office lease.").startswith("add a task")


@pytest.mark.parametrize(
    ("heard", "want"),
    [
        (
            "Add a task to email the liar about the term sheet.",
            "Add a task to email the lawyer about the term sheet.",
        ),
        ("call the liar tomorrow", "call the lawyer tomorrow"),
        ("For lunch I had Del Rice and salad.", "For lunch I had dal Rice and salad."),
        ("dinner was del makhani", "dinner was dal makhani"),
    ],
)
def test_measured_content_mishearings(heard: str, want: str) -> None:
    assert clean_transcript(heard) == want


@pytest.mark.parametrize(
    "text", ["he is a liar", "the liar paradox", "Del Monte ketchup", "delete the del key"]
)
def test_content_rules_need_their_context(text: str) -> None:
    assert clean_transcript(text) == text
