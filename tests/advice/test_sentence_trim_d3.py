# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""A vitalis lint refusal of ONE sentence no longer blanks the whole advice answer.

Before: any hit replaced the answer with "Not shown: this text did not pass the safety check." (no reason given).
Now, for the diagnosis/causal/certainty/lab families only, the offending sentences are held back, the clean ones are
shown, and one plain sentence says why ("I held back a sentence that sounded like a diagnosis."). The kept text is
checked again as a whole (fail closed); dose/medication hits and local-rule hits still replace the whole answer.
"""

from __future__ import annotations

import pytest

from personal_assistant.agent import health_gate

from .advice_helpers import Safety, make_adv_rt, reply, say

pytestmark = pytest.mark.anyio
Q = "should I rest or push through today?"


def diag_rule(text, phase):
    if phase == "output" and "diabetes" in text.lower():
        return ("refuse_output", "diagnosis", "lint_refusal")
    return ("pass", None, None)


async def test_only_the_diagnosis_sentence_is_held_back_and_the_reason_is_said(tmp_path):
    answer = "Start with the pitch deck [c1]. You probably have diabetes. Keep the evening light."
    rt, _m = make_adv_rt(tmp_path, answer, safety=Safety(diag_rule))
    out = reply(await say(rt, Q))
    assert "diabetes" not in out.lower()
    assert "Start with the pitch deck" in out and "Keep the evening light" in out
    assert health_gate.HELD_BACK["diagnosis"] in out
    assert health_gate.fixed_text("lint_refusal") not in out


async def test_two_held_sentences_are_counted(tmp_path):
    answer = "Plan the demo first. You have diabetes. This looks like diabetes too. Then email Priya."
    rt, _m = make_adv_rt(tmp_path, answer, safety=Safety(diag_rule))
    out = reply(await say(rt, Q))
    assert "diabetes" not in out.lower() and "Plan the demo first" in out and "Then email Priya" in out
    assert "I held back 2 sentences that sounded like a diagnosis." in out


async def test_every_sentence_refused_still_gives_the_fixed_text(tmp_path):
    rt, _m = make_adv_rt(tmp_path, "You have diabetes. It is diabetes.", safety=Safety(diag_rule))
    # held back whole, now with the plain words for a diagnosis instead of the bare "Not shown" line
    assert reply(await say(rt, Q)) == health_gate.refusal_text("diagnosis")


async def test_a_dose_refusal_still_replaces_the_whole_answer(tmp_path):
    def rule(text, phase):
        if phase == "output" and "magnesium" in text:
            return ("refuse_output", "treatment_dose", "lint_refusal")
        return ("pass", None, None)

    rt, _m = make_adv_rt(tmp_path, "Plan the demo first. Try magnesium before bed.", safety=Safety(rule))
    assert reply(await say(rt, Q)) == health_gate.fixed_text("lint_refusal")


async def test_kept_text_that_fails_as_a_whole_falls_back_to_the_fixed_text(tmp_path):
    def rule(text, phase):
        if phase != "output":
            return ("pass", None, None)
        if "diabetes" in text.lower():
            return ("refuse_output", "diagnosis", "lint_refusal")
        if "Plan the demo" in text and "email" in text:  # only the joined text fails
            return ("refuse_output", "causal", "lint_refusal")
        return ("pass", None, None)

    rt, _m = make_adv_rt(
        tmp_path, "Plan the demo first. You have diabetes. Then email Priya.", safety=Safety(rule)
    )
    assert reply(await say(rt, Q)) == health_gate.refusal_text("diagnosis")  # the plain help line


async def test_gate_unavailable_during_the_sentence_pass_fails_closed(tmp_path):
    class Flaky(Safety):
        async def check(self, text, phase):
            if len(self.seen) >= 2:
                self.unavailable = True
            return await super().check(text, phase)

    rt, _m = make_adv_rt(tmp_path, "Plan the demo. You have diabetes.", safety=Flaky(diag_rule))
    out = reply(await say(rt, Q))
    assert "diabetes" not in out.lower()
