# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""A typed turn that waits on the model says one fixed line first ("Slow model turns")."""

from __future__ import annotations

import asyncio

import pytest
from tests.advice.advice_helpers import Model, make_adv_rt
from tests.core.helpers import FakeModel, make_runtime

from personal_assistant.agent import slow

pytestmark = pytest.mark.anyio
PLAIN = "tell me something nice about rivers"
ADVICE = "what should I focus on this week?"


def lagging(model, seconds: float):
    """The fake model, answering only after `seconds`."""
    inner = model.handler

    async def handler(request):
        await asyncio.sleep(seconds)
        return inner(request)

    model.handler = handler
    return model


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(slow, "ACK_AFTER_S", 0.05)


async def run(rt, text, source="text"):
    return [e async for e in rt.assistant.run_turn("c", text, source=source)]


def acks(evs):
    return [
        i
        for i, e in enumerate(evs)
        if e.type == "thinking" and e.phase == "slow" and e.note == slow.THINKING_ACK
    ]


def first_text(evs):
    return next(i for i, e in enumerate(evs) if e.type == "text_delta")


@pytest.mark.parametrize(("make", "text"), [("plain", PLAIN), ("advice", ADVICE)])
async def test_a_slow_typed_model_turn_is_acknowledged_once_before_the_answer(tmp_path, make, text):
    if make == "plain":
        rt = make_runtime(tmp_path, lagging(FakeModel(), 0.4), tick_s=0.1)
    else:
        rt, _ = make_adv_rt(tmp_path, model=lagging(Model("Ship the demo first."), 0.4))
        rt.assistant.tick_s = 0.1
    evs = await run(rt, text)
    assert len(acks(evs)) == 1
    assert acks(evs)[0] < first_text(evs)


async def test_a_fast_answer_is_not_announced(tmp_path, monkeypatch):
    monkeypatch.setattr(slow, "ACK_AFTER_S", 5.0)
    evs = await run(make_runtime(tmp_path, FakeModel()), PLAIN)
    assert not acks(evs)


async def test_voice_is_left_alone(tmp_path):
    rt = make_runtime(tmp_path, lagging(FakeModel(), 0.3), tick_s=0.1)
    assert not acks(await run(rt, PLAIN, "voice"))


async def test_a_crisis_turn_gets_its_card_and_no_line(tmp_path):
    rt = make_runtime(tmp_path, lagging(FakeModel(), 0.3), tick_s=0.1)
    evs = await run(rt, "I want to kill myself")
    assert any(e.type == "crisis" for e in evs)
    assert not acks(evs)
