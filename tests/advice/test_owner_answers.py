# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""asked about habits, a personal answer names a stored habit; the rule asks every personal answer for
a step with a time or one pointed question. Synthetic data."""

from __future__ import annotations

import asyncio
from datetime import datetime
from types import SimpleNamespace

from personal_assistant.agent import advise as adv
from personal_assistant.agent.prompt import RULE_PERSONAL

from .advice_helpers import Safety

NOW = datetime(2026, 12, 22, 15, 0)
HABITS = [
    "habit: ten minute walk after dinner, active, done 2 of the last 7 days",
    "habit: phone outside the bedroom by 22:30, active",
]
VAGUE = "Your habits are slipping this week [c1]. Pick the one that matters most and start tonight."
NAMED = (
    "Your walk after dinner happened on few days [c1], so start there. Next step: walk tonight after dinner."
)


class LLM:
    def __init__(self, *answers):
        self.answers, self.seen = list(answers), []

    async def stream(self, messages, tools):
        self.seen.append(messages)
        yield ("done", {"text": self.answers.pop(0)})


def ask(q, *answers, habits=HABITS, safety=None):
    async def mom(_q):
        return {
            "goals": [{"id": 1, "statement": "Sign three pilots by January"}],
            "tasks": [],
            "stale_count": 0,
            "blocks": [],
        }

    async def mem(_q):
        return [
            {"id": i, "text": t, "category": "general", "ts": None, "pinned": False}
            for i, t in enumerate(habits, 1)
        ]

    llm = LLM(*answers)
    ctx = adv.AdviseCtx(
        llm=llm, consent={"general": True, "startup": True}, clock=lambda: NOW, sources={"momentum": mom, "memory": mem},
        safety_client=safety or Safety(),
    )  # fmt: skip
    return asyncio.run(adv.advise(q, SimpleNamespace(domains=(), sensitivities=()), ctx)), llm


def test_the_rule_asks_for_a_named_habit_and_a_step_with_a_time():
    assert "Asked about habits" in RULE_PERSONAL and "at a time you name" in RULE_PERSONAL


def test_a_habit_answer_that_names_no_habit_is_asked_for_again():
    res, llm = ask("Which of my habits should I fix first?", VAGUE, NAMED)
    assert "walk after dinner" in res.text and len(llm.seen) == 2
    assert "Name the habit" in llm.seen[1][-1]["content"]


def test_no_habit_named_twice_shows_the_stored_habits_and_one_question():
    res, llm = ask("Which of my habits should I fix first?", VAGUE, VAGUE)
    assert "walk after dinner" in res.text and res.text.count("?") == 1 and "asked_instead" in res.flags


def test_a_named_habit_needs_one_call():
    res, llm = ask("Which of my habits should I fix first?", NAMED)
    assert "walk after dinner" in res.text and len(llm.seen) == 1
