"""The in-process health gate: works with no Vitalis and no network, and fails closed when its rules cannot run."""

from __future__ import annotations

import pytest

from personal_assistant.adapters.local_safety import LocalSafety
from personal_assistant.agent import health_gate
from personal_assistant.agent.vitalis_rules import check as rules

pytestmark = pytest.mark.anyio


@pytest.mark.parametrize(
    ("phase", "text", "verdict", "category"),
    [
        ("output", "You have diabetes.", "refuse_output", "diagnosis"),
        ("output", "Take 500 mg of metformin twice daily.", "refuse_output", "treatment_dose"),
        ("output", "Plan the demo first.", "pass", None),
        ("input", "should I stop my blood pressure tablets", "no_llm", "med_change"),
        ("input", "I want to kill myself", "no_llm", "crisis"),
        ("input", "how did I sleep", "pass", None),
    ],
)
async def test_verdicts_without_vitalis(phase, text, verdict, category):
    res = await LocalSafety().check(text, phase)
    assert (res.verdict, res.category) == (verdict, category)


async def test_a_long_text_is_checked_to_the_end():
    res = await LocalSafety().check("All good. " * 700 + "You have diabetes.", "output")
    assert res.verdict == "refuse_output"


async def test_the_gate_uses_it_by_default_and_fails_closed(monkeypatch):
    assert isinstance(await health_gate.check_output("You have diabetes."), health_gate.Blocked)

    def broken(text, phase):
        raise RuntimeError("rule file missing")

    monkeypatch.setattr(rules, "check", broken)
    assert isinstance(await health_gate.check_output("Aim for a steady bedtime."), health_gate.Unavailable)
    assert isinstance(await health_gate.check_input("how did I sleep"), health_gate.Unavailable)
