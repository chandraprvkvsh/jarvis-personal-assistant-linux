# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Holding one sentence back keeps the answer's lines.

Live on main ffb83ff: "ask wellbeing how to calm down before a big investor pitch" came back from Project Wellbeing as
headed sections with bullet lists; one sentence was held back ("promised a health result") and the rest was joined with
single spaces, so the user saw "## In the Hour Before - **Use your body ...** ... - **Get energy out ...**" as one
paragraph. The same sentences are held back as before; only the spacing between the kept ones is now the original."""

from __future__ import annotations

import pytest

from personal_assistant.adapters.vitalis_safety import SafetyResult
from personal_assistant.agent import health_gate

pytestmark = pytest.mark.anyio

TEXT = (
    "## Before\n\n- Prepare well. Stop rehearsing early.\n- Sleep cures all anxiety for certain.\n\n"
    "## In the room\n\n- Slow your opening.\n- Breathe out slowly."
)


class Safety:
    async def check(self, text, phase):
        if "cures all" in text:
            return SafetyResult("refuse_output", "certainty", "lint_refusal")
        return SafetyResult("pass", None, None)


async def test_kept_sentences_keep_their_line_breaks():
    blocked = await health_gate.check_output(TEXT, client=Safety())
    assert isinstance(blocked, health_gate.Blocked)
    out = await health_gate.hold_back_sentences(TEXT, blocked, client=Safety())
    assert out is not None and "cures all" not in out
    assert "## Before\n\n- Prepare well. Stop rehearsing early.\n" in out
    assert "\n## In the room\n\n- Slow your opening.\n- Breathe out slowly." in out
    assert out.endswith(health_gate.HELD_BACK["certainty"])


async def test_single_line_answers_are_joined_as_before():
    text = "Plan the demo first. Sleep cures all anxiety for certain. Then email Priya."
    blocked = await health_gate.check_output(text, client=Safety())
    out = await health_gate.hold_back_sentences(text, blocked, client=Safety())
    assert out == "Plan the demo first. Then email Priya. " + health_gate.HELD_BACK["certainty"]
