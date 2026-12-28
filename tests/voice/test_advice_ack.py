"""Voice: the fixed advice acknowledgement ("Advice, first word").

On `Thinking(phase="advice")` the session speaks the cached ADVICE_ACK_PHRASE as a filler, at once: no model, never shown,
never part of what was said (replay), skipped or cut when the answer starts, cancelled by Stop. The generic "One moment."
is not added on top of it.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Literal
from uuid import uuid4

import numpy as np
import pytest

from personal_assistant.contracts.events import ChatEvent, TextDelta, Thinking, TurnDone, TurnStarted
from personal_assistant.voice.session import ACK_PHRASE, ADVICE_ACK_PHRASE, CACHED_PHRASES, SessionConfig

from .test_session import FRAME, Script, make, wait_for

pytestmark = pytest.mark.anyio


def _samples(phrase: str) -> int:
    return len(phrase) * 10 * 24  # FakeTTS: 10 ms per character at 24 kHz


class AdviceAssistant:
    def __init__(self, answer_after_s: float, phase: str | None = "advice") -> None:
        self.answer_after_s, self.phase = answer_after_s, phase
        self.cancelled: list[object] = []

    async def run_turn(
        self, conversation_id: str, text: str, *, source: Literal["text", "voice"]
    ) -> AsyncIterator[ChatEvent]:
        tid = uuid4()
        yield TurnStarted(turn_id=tid)
        yield Thinking(turn_id=tid, elapsed_s=0.0, phase=self.phase)  # type: ignore[arg-type]
        await asyncio.sleep(self.answer_after_s)
        yield TextDelta(turn_id=tid, text="Postpone it.")
        yield TurnDone(turn_id=tid, message_id=1)

    async def cancel(self, turn_id: object) -> None:
        self.cancelled.append(turn_id)


def test_the_line_is_fixed_and_cached() -> None:
    assert ADVICE_ACK_PHRASE == "Let me look at that."
    assert ADVICE_ACK_PHRASE in CACHED_PHRASES


async def test_advice_ack_is_spoken_first_and_alone() -> None:
    assistant = AdviceAssistant(answer_after_s=0.4)
    s, sink, events = make(assistant, config=SessionConfig(ack_after_s=0.1))

    # the session synthesises its cached phrases at start (minutes before a real turn)
    async def warm() -> None:
        await wait_for(lambda: s._cached(ADVICE_ACK_PHRASE) is not None)

    await s.run(Script([warm, s.ptt_down, *[FRAME] * 10, s.ptt_up]), sink, "c")
    plays = [c[2] for c in sink.calls if c[0] == "play"]
    assert plays and plays[0] == _samples(ADVICE_ACK_PHRASE)
    assert _samples(ACK_PHRASE) not in plays  # no "One moment." on top of it
    assert len(plays) >= 2  # the answer followed
    assert not any(isinstance(e, dict) and "Let me look" in str(e.get("text", "")) for e in events)
    assert "Let me look" not in " ".join(s._last_spoken or [])


async def test_fast_answer_skips_the_ack() -> None:
    assistant = AdviceAssistant(answer_after_s=0.0)
    s, sink, _ = make(assistant)
    await s.run(Script([s.ptt_down, *[FRAME] * 10, s.ptt_up]), sink, "c")
    plays = [c[2] for c in sink.calls if c[0] == "play"]
    assert plays and plays[-1] != _samples(ADVICE_ACK_PHRASE)


async def test_planner_turns_keep_the_generic_ack_only() -> None:
    assistant = AdviceAssistant(answer_after_s=0.4, phase=None)
    s, sink, _ = make(assistant, config=SessionConfig(ack_after_s=0.05))
    await s.run(Script([s.ptt_down, *[FRAME] * 10, s.ptt_up]), sink, "c")
    plays = [c[2] for c in sink.calls if c[0] == "play"]
    assert _samples(ADVICE_ACK_PHRASE) not in plays
    assert plays[0] == _samples(ACK_PHRASE)


async def test_stop_cancels_the_ack() -> None:
    assistant = AdviceAssistant(answer_after_s=30)
    s, sink, _ = make(assistant)

    async def stopper() -> None:
        await wait_for(lambda: any(c[0] == "play" for c in sink.calls))
        await s.stop()

    await s.run(Script([s.ptt_down, *[FRAME] * 10, s.ptt_up, stopper]), sink, "c")
    assert ("cancel", 1) in sink.calls
    assert len(assistant.cancelled) == 1
    assert np is not None
