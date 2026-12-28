"""DEC-07/08/09: a choice or pre-mortem stated in the question gets advice; nothing else changes."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import pytest

from personal_assistant.agent import advise, intent
from personal_assistant.agent.advise import decision_question, howto_question
from personal_assistant.agent.prompt import RULE6_WORK, RULE_DECISION, RULE_HOWTO, advice_system_prompt
from personal_assistant.rituals.sources import advice_source

from .advice_helpers import Safety

NOW = datetime(2026, 12, 25, 10, 0)
ASKS = [
    "should I take the enterprise deal or stay self-serve?",
    "help me decide between Delhi and Bangalore for the office",
    "do a premortem on launching next week",
    "Should I hire a contractor now or in March? I have six months of runway and two paying customers.",
]


@pytest.mark.parametrize("q", ASKS)
def test_is_a_decision_question_routed_to_advice(q):
    assert decision_question(q)
    assert intent.decide_rules(q).kind == "ADVISE"


@pytest.mark.parametrize(
    "q",
    [
        "should I do the deck or the demo first today?",
        "what decisions have I logged",
        "log a decision: hire",
        "help me decide what to work on next",
        "should I finish the deck or the demo this week?",
    ],
)
def test_not_a_decision_question(q):
    assert not decision_question(q)


def test_rule_is_added_only_for_decisions_and_keeps_the_others():
    text = advice_system_prompt("Jarvis", NOW, health=False, decision=True)
    assert RULE_DECISION in text and RULE6_WORK in text
    assert RULE_DECISION not in advice_system_prompt("Jarvis", NOW)


class _Llm:
    def __init__(self):
        self.messages = []

    async def stream(self, messages, tools):
        self.messages = messages
        yield "done", {"text": "Weigh both sides.", "finish_reason": "stop"}


async def _advise(q):
    llm = _Llm()
    ctx = advise.AdviseCtx(
        llm=llm, consent={}, clock=lambda: NOW.astimezone(), sources={}, safety_client=Safety()
    )
    res = await advise.advise(q, intent.decide_rules(q), ctx)
    return res, str(llm.messages[0]["content"])


@pytest.mark.anyio
async def test_a_health_choice_never_gets_the_decision_rule():
    q = "should I take the medicine at night or in the morning?"
    assert decision_question(q)
    _res, system = await _advise(q)
    assert RULE_DECISION not in system


@pytest.mark.anyio
@pytest.mark.parametrize(("cited", "shown"), [((), False), (("c1",), True)])
async def test_the_thin_line_is_dropped_only_for_a_choice_that_cites_nothing(monkeypatch, cited, shown):
    monkeypatch.setattr(advise, "_thin_line", lambda _pack: "I only have 1 item of data.")
    monkeypatch.setattr(advise, "_cited", lambda _text: cited)
    monkeypatch.setattr(advise.own_context, "stands", lambda *_a, **_k: True)
    res, system = await _advise(ASKS[0])
    assert RULE_DECISION in system
    assert ("I only have 1 item of data." in res.text) is shown


@pytest.mark.anyio
async def test_the_decision_item_says_the_date_and_what_is_missing():
    decision = {"id": 1, "decision": "Hire a designer", "created_utc": int(NOW.timestamp()), "confidence": None,
                "check_back": None}  # fmt: skip
    svc = SimpleNamespace(
        week=SimpleNamespace(history=lambda _n: []),
        decisions=SimpleNamespace(items=lambda **_kw: [decision], clock=NOW.astimezone, today=NOW.date),
    )
    [item] = await advice_source(svc)("")
    assert item["text"] == (
        "Decision logged today, 2026-12-25: Hire a designer (no check-back date given, no confidence given)"
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "q", ["how should I prepare for the board update", "what should I say to Meera in my overdue follow up"]
)
async def test_how_to_prepare_and_words_to_say_get_general_help(q):
    assert howto_question(q) and not decision_question(q)
    _res, system = await _advise(q)
    assert RULE_HOWTO in system and RULE_DECISION not in system


@pytest.mark.anyio
async def test_a_health_how_to_never_gets_the_general_rule():
    q = "what should I say to my doctor about my medicine"
    assert howto_question(q)
    _res, system = await _advise(q)
    assert RULE_HOWTO not in system


def test_other_questions_are_not_how_to():
    assert not howto_question("what should I focus on this week?")
    assert not howto_question("how am I doing on gym")


def test_a_lone_next_step_is_not_an_answer():
    bad = "Prepare 3 slides."
    assert not advise._has_kept_sentence(f"{bad} Next step: send the deck.", [bad])
    assert advise._has_kept_sentence(f"{bad} Bring the risks. Next step: send the deck.", [bad])
