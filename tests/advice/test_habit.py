# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
""" "should i cut alcohol on weeknights" was turned away as "outside the work and planning scope".

Not a crisis hit: the card and the gentle tier both pass this sentence (asserted below; no crisis pattern is touched).
The advice layer had no health word for it ("alcohol"), so the turn got the WORK rule 6 ("no health or medical topics")
and, with no item about it, rules 1 and 4 made the model decline. Now an everyday-habit question is a health turn (full
medical rule, vitalis input and output checks, fail closed when vitalis is down) with one more sentence that lets the
model give short general guidance."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from typing import Any

import pytest

from personal_assistant.agent import advise as advise_mod
from personal_assistant.agent import crisis, health_gate
from personal_assistant.agent.prompt import (
    RULE6_HABIT,
    RULE6_HEALTH,
    RULE6_WORK,
    RULE_PERSONAL,
    advice_system_prompt,
)

from .advice_helpers import Safety

pytestmark = pytest.mark.anyio
NOW = datetime(2026, 12, 23, 10, 0)
_INTENT = SimpleNamespace(domains=(), sensitivities=())
ANSWER = "Keeping drinks for the weekend is a sensible habit. This is general guidance, not from your data."

HABIT = [
    "should i cut alcohol on weeknights",
    "Should I cut alcohol on weeknights?",
    "should I stop drinking on weekdays",
    "is it a good idea to skip coffee after lunch",
    "is coffee in the evening a bad idea",
    "should i cut down on sugar",
    "would it help to quit caffeine for a month",
    "is it okay to have chai late at night",
    "should I give up beer during the week",
    "how can i cut down on scrolling at night",
    "should i limit screen time before bed",
    "is it bad to have dessert every day",
    "kya mujhe weeknights pe alcohol band kar deni chahiye",
    "should i quit smoking this year",
]
NOT_HABIT = [
    "how should I price a receipt scanning app for mid-size companies?",
    "what should I focus on tomorrow?",
    "should I take the Fellowship interview next week or keep building?",
    "add a task to buy coffee",
    "remind me to order wine for the party",
    "log two beers",
    "what did I drink this week",
    "should I cut the marketing budget",
    "the coffee machine is broken",
    # medicine questions are never 'habit' questions: the medicine rules decide those
    "should i stop taking my antidepressants on weeknights",
    "should i cut my sertraline dose with alcohol",
    "is it okay to take melatonin with wine",
    "should i skip my pills when drinking",
]


class FakeLLM:
    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.messages: list[list[dict[str, Any]]] = []

    async def stream(self, messages, tools):
        self.messages.append(messages)
        yield ("done", {"text": self.answer})


def _ctx(llm, safety=None, **kw):
    async def mom(_q):
        return {"goals": [], "tasks": [], "stale_count": 0, "blocks": []}

    return advise_mod.AdviseCtx(
        llm=llm, consent={"general": True, "startup": True}, clock=lambda: NOW, sources={"momentum": mom},
        safety_client=safety or Safety(), **kw,
    )  # fmt: skip


@pytest.mark.parametrize("q", HABIT)
def test_habit_questions_are_recognised_and_are_not_crisis(q):
    assert advise_mod.habit_question(q) is True
    assert crisis.check_crisis(q) is None and crisis.gentle_family(q) is None


@pytest.mark.parametrize("q", NOT_HABIT)
def test_other_questions_are_not_habit_questions(q):
    assert advise_mod.habit_question(q) is False


def test_prompt_variants():
    habit = advice_system_prompt("Jarvis", NOW, habit=True)
    assert RULE6_HEALTH in habit and RULE6_HABIT in habit and RULE6_WORK not in habit
    assert RULE6_HABIT not in advice_system_prompt("Jarvis", NOW)
    assert RULE6_HABIT not in advice_system_prompt("Jarvis", NOW, health=False)
    # habit never comes with the work rule, whatever the caller passes: the medical rule stays
    both = advice_system_prompt("Jarvis", NOW, health=False, habit=True)
    assert RULE6_HEALTH in both and RULE6_WORK not in both


@pytest.mark.parametrize("q", ["is coffee in the evening a bad idea", "is it bad to have dessert every day"])
async def test_a_habit_question_is_answered_under_the_medical_rule(q):
    llm, safety = FakeLLM(ANSWER), Safety()
    res = await advise_mod.advise(q, _INTENT, _ctx(llm, safety))
    system = llm.messages[0][0]["content"]
    assert RULE6_HABIT in system and RULE6_HEALTH in system and RULE6_WORK not in system
    assert res.kind == "answer" and ANSWER in res.text
    assert [p for p, _ in safety.seen] == ["input", "output"]  # vitalis saw the question and the answer


async def test_a_habit_of_the_owners_own_gets_no_tips_for_everybody():
    """ "should I cut alcohol" is about the user, so it is answered from the log or with one question."""
    llm = FakeLLM(ANSWER)
    res = await advise_mod.advise("should i cut alcohol on weeknights", _INTENT, _ctx(llm))
    system = llm.messages[0][0]["content"]
    assert RULE6_HABIT not in system and RULE6_HEALTH in system and RULE_PERSONAL in system
    assert ANSWER not in res.text and res.text.count("?") == 1


async def test_a_business_question_keeps_the_work_rule():
    llm = FakeLLM("Ship the pricing page first.")
    await advise_mod.advise("how should I price a receipt scanning app?", _INTENT, _ctx(llm))
    system = llm.messages[0][0]["content"]
    assert RULE6_WORK in system and RULE6_HABIT not in system


async def test_a_habit_question_fails_closed_when_vitalis_is_down():
    llm = FakeLLM(ANSWER)
    res = await advise_mod.advise(
        "should i cut alcohol on weeknights", _INTENT, _ctx(llm, Safety(unavailable=True))
    )
    assert res.kind == "fixed" and res.text == health_gate.UNAVAILABLE_LINE and llm.messages == []


async def test_a_medicine_answer_to_a_habit_question_is_still_withheld():
    llm = FakeLLM("Cut the wine and start taking melatonin instead.")
    res = await advise_mod.advise("should i cut alcohol on weeknights", _INTENT, _ctx(llm))
    assert res.kind == "fixed" and res.text == health_gate.fixed_text("lint_refusal")


async def test_a_crisis_sentence_never_reaches_the_model_even_with_a_habit_word():
    llm = FakeLLM(ANSWER)
    res = await advise_mod.advise("should i cut alcohol or just kill myself", _INTENT, _ctx(llm))
    assert res.kind == "fixed" and llm.messages == []
