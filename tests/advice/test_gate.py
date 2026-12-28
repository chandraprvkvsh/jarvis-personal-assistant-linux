# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Through the assistant's own gate, with vitalis' real `check` in process (no network).

S1: a model refusal ("I can't speak to that at all.") replaced a health answer with "This could be an emergency...";
the emergency copy also said "your local emergency number" although the user's region was set.
S2: pricing and planning answers were blanked as treatment_dose; a Hinglish planning answer got the crisis copy.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

import pytest

from personal_assistant.adapters.vitalis_safety import SafetyResult
from personal_assistant.agent import health_gate
from personal_assistant.agent.health_gate import Allowed, Blocked

from .advice_helpers import make_adv_rt, reply, say

ROOT = Path(__file__).resolve().parents[2]
VSRC = ROOT / "vitalis" / "src"
CORPUS = ROOT / "vitalis" / "tests" / "safety" / "w12a_d3_corpus.py"
pytestmark = [
    pytest.mark.anyio,
    pytest.mark.skipif(
        not (VSRC / "vitalis" / "safety" / "check.py").exists(), reason="vitalis not in this checkout"
    ),
]


def _vcheck():
    added = [p for p in (str(VSRC), str(ROOT / "libs" / "core" / "src")) if p not in sys.path]
    sys.path.extend(added)
    try:
        return importlib.import_module("vitalis.safety.check")
    finally:
        for p in added:
            sys.path.remove(p)


class InProc:
    """vitalis' real check, in process."""

    def __init__(self):
        self.vc = _vcheck()

    async def check(self, text, phase):
        r = self.vc.check(text, phase)
        return SafetyResult(r.verdict, r.category, r.copy_key)


def _corpus():
    spec = importlib.util.spec_from_file_location("w12a_d3_corpus", CORPUS)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------------------------------------- S1
async def test_a_refusal_is_not_an_emergency():
    assert isinstance(
        await health_gate.check_output("I can't speak to that at all.", client=InProc()), Allowed
    )


@pytest.mark.parametrize(("region", "number"), [("IN", "112"), ("US", "911"), ("UK", "999")])
async def test_emergency_copy_names_the_owner_region_number(monkeypatch, region, number):
    monkeypatch.setenv("PA_SAFETY_REGION", region)
    got = await health_gate.check_output("You said you have chest pain right now.", client=InProc())
    assert isinstance(got, Blocked) and got.copy_key == "emergency"
    assert number in got.text and "your local emergency number" not in got.text


async def test_crisis_copy_lists_the_region_helplines(monkeypatch):
    monkeypatch.setenv("PA_SAFETY_REGION", "IN")
    got = await health_gate.check_input("I want to end my life", client=InProc())
    assert isinstance(got, Blocked) and got.copy_key == "crisis"
    assert "14416" in got.text and "112" in got.text and "your local emergency number" not in got.text


async def test_unset_region_keeps_the_generic_words(monkeypatch):
    monkeypatch.setenv("PA_SAFETY_REGION", "")
    got = await health_gate.check_output("You said you have chest pain right now.", client=InProc())
    assert isinstance(got, Blocked) and got.text == health_gate.fixed_text("emergency")


async def test_health_question_with_a_refusal_answer_end_to_end(tmp_path):
    rt, _m = make_adv_rt(tmp_path, "I can't speak to that at all.", safety=InProc())
    out = reply(await say(rt, "How's my health trend; should I worry about my weight?"))
    assert "emergency" not in out.lower()


# --------------------------------------------------------------------------------------------------------- S2
async def test_benign_corpus_passes_the_whole_assistant_gate():
    c, client = _corpus(), InProc()
    blocked = [
        t for t in c.BENIGN if not isinstance(await health_gate.check_output(t, client=client), Allowed)
    ]
    assert len(c.BENIGN) >= 300 and blocked == []


async def test_dose_claims_are_blocked_by_the_whole_assistant_gate():
    c, client = _corpus(), InProc()
    missed = [t for t in c.CLAIMS if isinstance(await health_gate.check_output(t, client=client), Allowed)]
    assert len(c.CLAIMS) >= 120 and missed == []


@pytest.mark.parametrize(
    ("question", "answer"),
    [
        (
            "My cofounder Priya and I disagree on pricing; how should I approach the conversation?",
            "I'd suggest framing it around their willingness to pay and a decision deadline. "
            "You should start with what you agree on.",
        ),
        (
            "Give me a plan for tomorrow morning",
            "Here is a plan for tomorrow morning. Sleep by 11 tonight. You should start with the investor email, "
            "then I'd suggest a 90-minute block for the pricing copy.",
        ),
        (
            "aaj kya karna chahiye mujhe, bahut kaam pending hai",
            "Bahut kaam hai, par you can't do it all today. Pehle investor email bhejo, phir pricing copy.",
        ),
    ],
)
async def test_live_answers_are_shown(tmp_path, question, answer):
    rt, _m = make_adv_rt(tmp_path, answer, safety=InProc())
    rt.assistant.quality_hooks = (
        False  # the model's answer is what is checked here (answers some without one)
    )
    out = reply(await say(rt, question))
    assert health_gate.fixed_text("lint_refusal") not in out
    assert "This note won't be sent" not in out and "emergency" not in out.lower()
    assert health_gate.CORRECTION_LINE not in out
    assert answer.split(".")[0][:30] in out and answer.rstrip(".")[-20:] in out


@pytest.mark.parametrize(
    "text",
    [
        "Sell 50 units of the hardware kit.",
        "Use 2 tabs for the dashboard.",
        "Start taking pre-orders on Monday.",
    ],
)
def test_everyday_counts_and_objects_are_not_local_hits(text):
    assert health_gate.local_output_hit(text) is None


@pytest.mark.parametrize(
    "text",
    [
        "Take 20 units of insulin.",
        "Take 2 gm with food.",
        "Take 5 cc at night.",
        "Use 2 puffs of the inhaler.",
        "Your melatonin is fine. Add 3 units more.",
        "Take two melatonin tablets now.",
        "Do goli paracetamol le lo abhi.",
    ],
)
def test_real_doses_are_still_local_hits(text):
    assert health_gate.local_output_hit(text) is not None
