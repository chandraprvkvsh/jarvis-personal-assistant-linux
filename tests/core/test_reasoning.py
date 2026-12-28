"""The reasoning stripper must not delete legitimate answers.

A reply that is wrongly taken for reasoning is dropped without a word: the user hears silence, or a safety line the
model wrote is gone. Each case below is an ordinary answer that the first version of the filter removed."""

import pytest

from personal_assistant.agent.reasoning import ReasoningFilter, strip_reasoning

KEEP = [
    "Step 1: open Settings.\nStep 2: click Export.",
    "Here is how to export:\nStep 1: open Settings.\nStep 2: click Export.",
    "The user's guide is on page 3.",
    "So the user story is done. Next up: tests.",
    "Per the rules you set, quiet hours start at 22:00.",
    "Checking the rules you saved: 3 are active.",
    "First, I need to know which task you mean.",
    "According to the instructions in your note, the deadline is Friday.",
]

STILL_STRIPPED = [
    ("The user's asking for a task.\nWhat should it say?", "What should it say?"),
    ("Okay, so the user wants a reminder.\nAt what time?", "At what time?"),
    ("According to the rules, I must ask first.\nWhich task?", "Which task?"),
    ("Per my instructions I should not call a tool.\nWhich task?", "Which task?"),
    ("First, I need to figure out the date.\nIt is Friday.", "It is Friday."),
]


@pytest.mark.parametrize("raw", KEEP)
def test_legitimate_answers_survive(raw):
    assert strip_reasoning(raw) == raw
    f = ReasoningFilter()
    assert "".join(f.feed(raw[i : i + 3]) for i in range(0, len(raw), 3)) + f.flush() == raw


@pytest.mark.parametrize(("raw", "want"), STILL_STRIPPED)
def test_reasoning_is_still_removed(raw, want):
    assert strip_reasoning(raw) == want
