# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""business questions got medical wording. The advice prompt always carried the medical rule ("For anything
medical say a doctor or pharmacist can help") and asked the model to weigh the user's "energy": the model answered a
pricing question with "A doctor, pharmacist, or in this case a pricing advisor ..." and wrote cause-of-energy sentences
on a business question that the health lint then held back ("I held back a sentence that sounded like a medical cause").

Now a turn with no health signal (question, items, history) gets a work-only rule 6; any health signal keeps the full
medical rule; and the output gates still run on every answer (not weakened)."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from typing import Any

import pytest

from personal_assistant.agent import advise as advise_mod
from personal_assistant.agent import health_gate
from personal_assistant.agent.prompt import RULE6_HEALTH, RULE6_WORK, advice_system_prompt

from .advice_helpers import Safety

pytestmark = pytest.mark.anyio
NOW = datetime(2026, 12, 23, 10, 0)
_INTENT = SimpleNamespace(domains=(), sensitivities=())


class FakeLLM:
    def __init__(self, answer: str) -> None:
        self.answer = answer
        self.messages: list[list[dict[str, Any]]] = []

    async def stream(self, messages, tools):
        self.messages.append(messages)
        yield ("done", {"text": self.answer})


def _sources():
    async def mom(_q):
        return {"goals": [], "tasks": [{"id": 1, "title": "Ship the pricing page", "due_date": "2026-12-28"}],
                "stale_count": 0, "blocks": []}  # fmt: skip

    return {"momentum": mom}


def _ctx(llm, safety=None, **kw):
    return advise_mod.AdviseCtx(
        llm=llm, consent={"general": True, "startup": True}, clock=lambda: NOW, sources=_sources(),
        safety_client=safety or Safety(), **kw,
    )  # fmt: skip


def test_prompt_variants():
    work = advice_system_prompt("Jarvis", NOW, health=False)
    assert RULE6_WORK in work and RULE6_HEALTH not in work
    assert "doctor" not in work.lower() and "pharmacist" not in work.lower() and "energy from" not in work
    full = advice_system_prompt("Jarvis", NOW)  # default keeps the medical rule (fail closed)
    assert RULE6_HEALTH in full and "deadlines and energy from the items" in full


@pytest.mark.parametrize(
    "q",
    [
        "how should I price a receipt scanning app for mid-size companies?",
        "should I take the Fellowship interview next week or keep building?",
        "what should I focus on tomorrow?",
    ],
)
async def test_business_question_gets_the_work_rule(q):
    llm = FakeLLM("Ship the pricing page first [c1].")
    await advise_mod.advise(q, _INTENT, _ctx(llm))
    system = llm.messages[0][0]["content"]
    assert RULE6_WORK in system and "pharmacist" not in system


@pytest.mark.parametrize(
    "q",
    [
        "I slept badly, should I still take the Fellowship interview?",
        "should I skip my medication before the pitch?",
        "I feel anxious about the investor call",
    ],
)
async def test_health_signal_keeps_the_medical_rule(q):
    llm = FakeLLM("A short block this afternoon [c1].")
    await advise_mod.advise(q, _INTENT, _ctx(llm))
    if llm.messages:  # a gated question may get a fixed line and no model call at all
        assert RULE6_HEALTH in llm.messages[0][0]["content"]


async def test_health_in_history_keeps_the_medical_rule():
    llm = FakeLLM("Ship the pricing page first [c1].")
    hist = [{"role": "user", "content": "my doctor says I need more sleep this week"}]
    await advise_mod.advise("what should I focus on tomorrow?", _INTENT, _ctx(llm, history=hist))
    assert RULE6_HEALTH in llm.messages[0][0]["content"]


async def test_output_gate_still_runs_on_a_business_answer(monkeypatch):
    seen: list[str] = []
    real = health_gate.check_output

    async def spy(text, *, client=None):
        seen.append(text)
        return await real(text, client=client)

    monkeypatch.setattr(health_gate, "check_output", spy)
    llm = FakeLLM("Ship the pricing page first [c1].")
    await advise_mod.advise("how should I price the scanner?", _INTENT, _ctx(llm))
    assert seen, "the output gate must run on every answer"
