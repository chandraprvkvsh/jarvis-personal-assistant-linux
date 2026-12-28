# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Advice replies and time to first word (task: "stream advice replies sentence by sentence").

Decision ("Advice, first word"): advice is NOT streamed per sentence. Its fail-closed output checks
need the whole answer: the number-grounding check can retry and then replace sentences, the stale-data check and the
"names the missing source" check read the whole answer, and the health gate's output phase judges the full text. A sentence
spoken before those checks finish cannot be taken back. Instead, a voice ADVISE turn emits ONE `Thinking(phase="advice")`
event as the advice call starts; the voice session speaks a fixed, cached line ("Let me look at that.") as a filler: no
model, never text on screen, cut by the answer, cancelled by barge-in/Stop. The answer itself is still released only
after every check passed.
"""

from __future__ import annotations

import pytest

from personal_assistant.contracts.events import Thinking

from .advice_helpers import Model, Safety, make_adv_rt, reply, say

pytestmark = pytest.mark.anyio
ADVICE_Q = "should I take on the extra client this week given how it has gone"


def _phase(evs) -> list[Thinking]:
    return [e for e in evs if e.type == "thinking" and getattr(e, "phase", None) == "advice"]


async def test_voice_advice_turn_signals_the_ack_once_before_the_answer(tmp_path):
    rt, model = make_adv_rt(tmp_path, model=Model("Hold off on the client until the deck [c1] is done."))
    evs = await say(rt, ADVICE_Q, source="voice")
    marks = _phase(evs)
    assert len(marks) == 1
    types = [e.type for e in evs]
    first_text = types.index("text_delta")
    assert evs.index(marks[0]) < first_text
    assert model.calls == 1 and not model.requests[0].get("tools")  # the advice call


async def test_the_ack_carries_no_text_and_never_appears_on_screen(tmp_path):
    rt, _ = make_adv_rt(tmp_path, model=Model("Hold off on the client until the deck [c1] is done."))
    evs = await say(rt, ADVICE_Q, source="voice")
    assert "Let me look at that" not in reply(evs)
    dumped = _phase(evs)[0].model_dump()
    assert set(dumped) == {
        "type",
        "turn_id",
        "elapsed_s",
        "queued",
        "phase",
        "note",
    }
    assert dumped["note"] is None  # no text: the voice owns the advice line (`note` is for slow tools)


async def test_text_turns_and_planner_turns_get_no_advice_ack(tmp_path):
    rt, _ = make_adv_rt(tmp_path, model=Model("Hold off on the client until the deck [c1] is done."))
    assert not _phase(await say(rt, ADVICE_Q, source="text"))
    rt2, _ = make_adv_rt(tmp_path / "p", model=Model("You have two tasks."))
    assert not _phase(await say(rt2, "what is on my plate this afternoon", source="voice"))


async def test_checks_still_run_on_the_whole_answer_before_release(tmp_path):
    """An answer the output health check refuses is never released, even in part: the ack is the only early output."""

    def rule(text, phase):
        return ("block", "dose", None) if phase == "output" and "mg" in text else ("pass", None, None)

    rt, _ = make_adv_rt(
        tmp_path,
        model=Model("Sleep first [c1]. Then take 800 mg of ibuprofen before the pitch."),
        safety=Safety(rule=rule),
    )
    evs = await say(rt, "I've been sleeping badly, should I push the pitch prep tonight", source="voice")
    assert len(_phase(evs)) == 1
    text = reply(evs)
    assert "800" not in text and "ibuprofen" not in text
    assert [e.type for e in evs].count("text_delta") == 1  # one checked answer, never sentence fragments
