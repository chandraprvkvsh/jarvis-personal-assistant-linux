# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Asking for a task list is a read, never a console command and never "I will leave it as it is".

The fresh-install re-test typed "Summarize all my open tasks, including ones without a date" and got the console rule's
"Okay, I will leave it as it is. Nothing was done." with no model call: "open" was read as the verb OPEN and "without" as a
negation. Each phrasing below (English and Hinglish) must either be left to the model (None) or go to a read-only tool.
"""

from __future__ import annotations

from datetime import date, datetime

import pytest

from personal_assistant.agent import console_nl, router
from personal_assistant.contracts.tools import RiskTier
from personal_assistant.tools.definitions import build_registry

TODAY = date(2026, 12, 23)
NOW = datetime(2026, 12, 23, 10, 0)

PHRASINGS = [
    "Summarize all my open tasks, including ones without a date",
    "summarize all my open tasks",
    "summarise my open tasks including the ones without a due date",
    "list my open tasks",
    "list all open tasks",
    "list all my open tasks, even the undated ones",
    "show my open tasks",
    "show me all open tasks",
    "show open tasks without a due date",
    "show me the open tasks that have no date",
    "what are my open tasks",
    "what are all my open tasks right now",
    "which tasks are still open",
    "which of my tasks are open",
    "what tasks do I have open",
    "what's still open on my list",
    "give me a summary of my open tasks",
    "give me all my open tasks, dated or not",
    "tell me my open tasks",
    "tell me all open tasks including ones with no deadline",
    "read me my open tasks",
    "read out all open tasks",
    "recap my open tasks",
    "how many open tasks do I have",
    "how many tasks are open",
    "count my open tasks",
    "any open tasks without a date?",
    "do I have open tasks with no due date",
    "do I have any open tasks",
    "my open tasks, dated and undated",
    "my open tasks please",
    "all my open tasks, also the ones without dates",
    "summarize my open to-dos",
    "list my open todos without a deadline",
    "show my open items",
    "what open items do I have",
    "what open loops do I have",
    "list my open loops",
    "summarize all open tasks without due dates",
    "tasks without a date",
    "which tasks have no due date",
    "show tasks that don't have a date",
    "list everything on my task list",
    "list all my tasks",
    "summarize my tasks",
    "what's on my plate",
    "what is pending on my list",
    "list pending tasks",
    "mere open tasks dikhao",
    "mere saare open tasks batao",
    "mere pending tasks kya hain",
    "kaunse tasks abhi open hain",
    "kitne tasks pending hain",
    "saare tasks ki list do",
    "open tasks ki list bana do",
    "bina date wale tasks dikhao",
    "jo tasks bina date ke hain woh bhi batao",
    "mere sab kaam ki list batao",
    "abhi kya kya pending hai",
    "pending kaam batao, date wale aur bina date wale dono",
    "open tasks summary do",
    "tasks ka summary do including bina date wale",
]
assert len(PHRASINGS) >= 60


@pytest.fixture(autouse=True)
def _no_legacy(monkeypatch):
    monkeypatch.setattr(console_nl, "LEGACY_ENABLED", lambda: frozenset())


@pytest.mark.parametrize("text", PHRASINGS)
def test_task_listing_is_a_read(text):
    m = router.route(text, today=TODAY, now=NOW)
    if m is None:
        return
    assert not isinstance(m, router.Reply), f"{text!r} answered by a fixed reply: {m.text!r}"
    assert not m.tool.startswith(("console.", "desk.")), f"{text!r} -> {m.tool}"
    spec = build_registry().get(m.tool)
    assert spec is not None and spec.spec.tier == RiskTier.READ, f"{text!r} -> {m.tool} (not read-only)"


@pytest.mark.parametrize(
    "text,tool",
    [
        ("open my tasks", "console.open"),
        ("open the planner", "console.open"),
        ("tasks dikhao", "console.open"),
    ],
)
def test_open_as_a_command_still_opens(text, tool):
    m = router.route(text, today=TODAY, now=NOW)
    assert isinstance(m, router.Match) and m.tool == tool


def test_negated_console_command_still_does_nothing():
    m = router.route("don't open the planner", today=TODAY, now=NOW)
    assert isinstance(m, router.Reply) and m.kind == "no_action"
