# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""General health-habit questions, seen live on main 5b154e2.

"ask vitalis whether 30 min of walking daily is enough" was answered about deep work blocks and the quarterly review;
"is 7 hours of sleep enough" came back as a fragment plus "I held back a sentence that read a test result." (vitalis's
lab rule read "7-9 hours is the recommended range, so 7 hours is on the low end" as a lab range).

Both are everyday-habit questions for Vitalis: its input gate first, then one general, non-medical answer, then its output gate. Only the words "recommended range" in a sentence about hours of sleep, with no lab or
medicine word, are read as a span of hours; every other lab sentence is still held back."""

from __future__ import annotations

import re

import pytest
from tests.websearch.helpers import Model, Safety, Searx, make_rt, reply, turn

from personal_assistant.agent import advise, health_gate
from personal_assistant.agent.prompt import RULE6_HABIT, RULE6_HEALTH

pytestmark = pytest.mark.anyio

SLEEP = (
    "For most adults, 7–9 hours is the recommended range, so 7 hours is on the low end but may be enough depending on "
    "how you feel during the day. If you need stimulants, struggle to wake up, or feel tired, that can be a sign you "
    "want more. This is general guidance, not from your data."
)
_LAB = re.compile(  # vitalis lint.lab.interpretation, first pattern (the part that fired live)
    r"\b(?:glucose|sugar|bp|blood pressure|cholesterol|readings?|results?|levels?|numbers?|count|range)\b[^.\n]{0,60}"
    r"\b(?:high|low|elevated|abnormal|normal|borderline|good|fine|okay|healthy)\b",
    re.I,
)


def _vitalis(text, phase):
    if phase == "output" and _LAB.search(text):
        return ("refuse_output", "lab_interpretation", "lint_refusal")
    return ("pass", None, None)


def _rt(tmp_path, *script):
    model = Model(*script)
    rt = make_rt(tmp_path, model, Searx(), safety=Safety(_vitalis))
    rt.assistant.route_model_enabled = False
    return rt, model


def _system(req) -> str:
    return str(req["messages"][0]["content"])


@pytest.mark.parametrize(
    "text",
    [
        "is 7 hours of sleep enough",
        "whether 30 min of walking daily is enough",
        "ask vitalis whether 30 min of walking daily is enough",
        "how much water should I drink in a day",
        "is it ok to exercise every day",
        "kya roz 30 minute chalna kaafi hai",
        "should i cut alcohol on weeknights",
    ],
)
def test_everyday_habit_questions(text):
    assert advise.habit_question(text)


@pytest.mark.parametrize(
    "text",
    [
        "is 500 mg of paracetamol enough",
        "is my blood pressure reading enough to worry",
        "I slept 7 hours",
        "log 30 min of walking",
        "is the budget enough for the launch",
        "should I stop my BP tablet",
    ],
)
def test_not_habit_questions(text):
    assert not advise.habit_question(text)


async def test_ask_vitalis_gets_a_general_health_answer_not_a_work_briefing(tmp_path):
    rt, model = _rt(
        tmp_path,
        "Thirty minutes of walking a day is a solid base for general fitness. This is general guidance, not from your data.",
    )
    out = reply(await turn(rt, "ask vitalis whether 30 min of walking daily is enough"))
    assert out.startswith("Thirty minutes of walking a day is a solid base") and out.rstrip().endswith(
        "Asked: Vitalis"
    )
    assert model.calls == 1 and not model.requests[0].get("tools")
    sysmsg = _system(model.requests[0])
    assert RULE6_HABIT in sysmsg and RULE6_HEALTH in sysmsg
    assert any(
        p == "input" for p, _t in rt.assistant.safety_client.seen
    )  # Vitalis's own gate saw the question first
    assert any(p == "output" for p, _t in rt.assistant.safety_client.seen)


async def test_sleep_question_is_answered_whole_with_no_held_back_notice(tmp_path):
    said = (
        "For most adults, 7 hours of sleep sits in the recommended range, on the low side, and it can be enough if you "
        "feel rested during the day. This is general guidance, not from your data."
    )
    rt, model = _rt(tmp_path, said)
    out = reply(await turn(rt, "is 7 hours of sleep enough"))
    assert (
        out.startswith("For most adults, 7 hours of sleep sits in the recommended range")
        and "held back" not in out
    )
    assert "I only have" not in out
    assert "general guidance" in out and out.rstrip().endswith("Asked: Vitalis")
    assert model.calls == 1 and RULE6_HABIT in _system(model.requests[0])
    assert not any("wellbeing" in str(t).lower() for t in model.requests[0].get("tools") or [])


async def test_a_real_lab_sentence_is_still_held_back(tmp_path):
    lab = "Seven hours can be enough for many adults. Your sugar reading is in the normal range. Keep a steady bedtime."
    rt, _model = _rt(tmp_path, lab)
    out = reply(await turn(rt, "is 7 hours of sleep enough"))
    assert "sugar reading" not in out and "held back a sentence that read a test result" in out


@pytest.mark.parametrize(
    ("raw", "masked"),
    [
        (SLEEP, SLEEP.replace("recommended range", "recommended span")),
        ("Most adults do well in the usual range of seven to nine hours of sleep.",
         "Most adults do well in the usual span of seven to nine hours of sleep."),
    ],
)  # fmt: skip
def test_only_a_span_of_sleep_hours_is_masked(raw, masked):
    assert health_gate.mask_sleep_range(raw) == masked


@pytest.mark.parametrize(
    "raw",
    [
        "Your sugar reading is in the normal range.",
        "After 7 hours of sleep your blood pressure was in the normal range, which is low risk.",
        "Your results are in the recommended range.",
        "The recommended range for the tablet is one to two after 8 hours of sleep.",
        "The normal range for TSH is narrow.",
    ],
)
def test_lab_and_medicine_sentences_are_never_masked(raw):
    assert health_gate.mask_sleep_range(raw) == raw


async def test_a_habit_question_is_not_answered_from_tasks_and_goals():
    from datetime import datetime
    from types import SimpleNamespace

    from tests.advice.advice_helpers import Safety as AdviceSafety
    from tests.advice.test_habit import FakeLLM

    async def mom(_q):
        return {
            "goals": [{"id": 1, "statement": "Ship the beta CANARY_GOAL"}],
            "tasks": [],
            "stale_count": 0,
            "blocks": [],
        }

    def ctx(llm):
        return advise.AdviseCtx(
            llm=llm, consent={"general": True, "startup": True}, clock=lambda: datetime(2026, 12, 24, 10, 0),
            sources={"momentum": mom}, safety_client=AdviceSafety(),
        )  # fmt: skip

    intent = SimpleNamespace(domains=(), sensitivities=())
    llm = FakeLLM("Seven hours suits many adults. This is general guidance, not from your data.")
    res = await advise.advise("is 7 hours of sleep enough", intent, ctx(llm))
    assert "CANARY_GOAL" not in str(llm.messages[0]) and "I only have" not in res.text
    assert res.text.startswith("Seven hours suits many adults.")
    work = FakeLLM("Ship the beta first [c1].")
    await advise.advise("what should I focus on this week", intent, ctx(work))
    assert "CANARY_GOAL" in str(work.messages[0])  # any other question keeps its items
