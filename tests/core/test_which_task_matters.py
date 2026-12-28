# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
""" "which of my overdue tasks actually matters this week?" read out the list."""

from __future__ import annotations

from datetime import date

import pytest

from personal_assistant.agent import intent
from personal_assistant.agent.quality import data_intents

TODAY = date(2026, 12, 28)


@pytest.mark.parametrize(
    "text",
    [
        "which of my overdue tasks actually matters this week?",
        "What is overdue, and which one matters most?",
        "Which of my open tasks is most important today, and why?",
    ],
)
def test_a_choice_is_not_a_list(text):
    assert data_intents.detect(text, TODAY) is None


@pytest.mark.parametrize(
    "text", ["what is overdue?", "What do I have due this week?", "which tasks are overdue"]
)
def test_a_plain_list_still_is(text):
    assert data_intents.detect(text, TODAY) is not None


@pytest.mark.parametrize(
    "text",
    [
        "Which of my overdue tasks actually matters this week?",
        "Which of my open tasks is most important today?",
    ],
)
def test_the_choice_is_advice(text):
    """The general path took 43 seconds and counted six overdue tasks of twenty-one."""
    assert intent.decide_rules(text).kind == "ADVISE"
