"""Item 1 (server side): the session's wake budget counts wake CANDIDATES only; plain conversation never pauses
hands-free. A separate, higher ceiling caps transcription for the CPU. Item 5 (server side): barge-in cancels the
pending model call and the in-flight speech."""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import pytest

from personal_assistant.contracts.fakes import FakeAssistantService, FakeAudioSink, FakeSTT, FakeTTS, FakeVAD
from personal_assistant.contracts.settings import VoiceSettings
from personal_assistant.voice.session import VoiceSessionImpl

pytestmark = pytest.mark.anyio


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


CONVERSATION = [
    "the meeting moved to friday so let's wait",
    "hey there how are you",
    "my brother forgot to send the document",
    "petrol prices went up again",
]


def session(texts: list[str], clock: Clock, emitted: list[Any]) -> VoiceSessionImpl:
    async def emit(o: Any) -> None:
        emitted.append(o)

    s = VoiceSessionImpl(
        vad=FakeVAD(),
        stt=FakeSTT(texts),
        tts=FakeTTS(),
        assistant=FakeAssistantService(),
        settings=VoiceSettings(mode="handsfree", wake_phrase="hey petra"),
        clock=clock,
        emit=emit,
    )
    s._sink = FakeAudioSink()
    import anyio

    s._limiter_stt = anyio.CapacityLimiter(1)
    s._limiter_tts = anyio.CapacityLimiter(1)
    return s


def _codes(emitted: list[Any]) -> list[str]:
    return [getattr(e, "code", None) or (e.get("code") if isinstance(e, dict) else None) for e in emitted]


async def test_twenty_conversational_segments_a_minute_do_not_pause() -> None:
    c, emitted = Clock(), []
    s = session(CONVERSATION * 5, c, emitted)
    for _ in range(20):
        await s._turn(np.zeros(16000, dtype=np.float32))
        c.t += 3
    assert "wake_paused" not in _codes(emitted)
    assert s.stt.calls == 20  # every segment was still checked


async def test_repeated_near_names_do_pause() -> None:
    c, emitted = Clock(), []
    s = session(["hey peter bring the laptop"] * 20, c, emitted)
    for _ in range(14):
        await s._turn(np.zeros(16000, dtype=np.float32))
        c.t += 2
    await asyncio.sleep(0.01)  # the notice is emitted from a task
    assert "wake_paused" in _codes(emitted)
    calls = s.stt.calls
    await s._turn(np.zeros(16000, dtype=np.float32))
    assert s.stt.calls == calls  # paused: no transcription at all


async def test_transcription_ceiling_caps_cpu() -> None:
    c, emitted = Clock(), []
    s = session(CONVERSATION * 20, c, emitted)
    for _ in range(45):
        await s._turn(np.zeros(16000, dtype=np.float32))
        c.t += 1
    await asyncio.sleep(0.01)
    assert s.stt.calls <= 41 and "wake_paused" in _codes(emitted)


def slow_assistant() -> FakeAssistantService:
    """Streams a long answer slowly (a pending model call); records cancel()."""
    from personal_assistant.contracts.events import TextDelta, TurnStarted

    def script(tid: Any, text: str) -> list[Any]:
        return [TurnStarted(turn_id=tid)] + [
            TextDelta(turn_id=tid, text=f"Sentence number {i} of a long answer. ") for i in range(200)
        ]

    return FakeAssistantService(script, delay_s=0.01)


async def test_barge_in_cancels_model_call_and_speech() -> None:
    emitted: list[Any] = []

    async def emit(o: Any) -> None:
        emitted.append(o)

    a = slow_assistant()
    s = VoiceSessionImpl(
        vad=FakeVAD(),
        stt=FakeSTT(["hey petra tell me a long story"]),
        tts=FakeTTS(),
        assistant=a,
        settings=VoiceSettings(mode="handsfree", wake_phrase="hey petra", barge_in=True),
        emit=emit,
        headphones=True,
    )
    s._sink = FakeAudioSink()
    import anyio

    s._limiter_stt = anyio.CapacityLimiter(1)
    s._limiter_tts = anyio.CapacityLimiter(1)
    s._start_turn(np.zeros(16000, dtype=np.float32))
    for _ in range(100):
        await asyncio.sleep(0.01)
        if any(isinstance(e, dict) and e.get("type") == "tts_begin" for e in emitted):
            break
    await s.barge_in()  # what the daemon's {"type": "barge_in"} calls
    assert a.cancelled, "the pending model call was not cancelled"
    assert any(isinstance(e, dict) and e.get("type") == "tts_cancel" for e in emitted)
    assert not s.busy


async def test_wake_phrase_is_not_passed_as_a_hotword() -> None:
    """Measured on 240 synthetic near-name clips (vf harness): biasing Whisper toward the wake name made it write
    "petra" for "hey Peter / Pedra / Patra" (near-name accepts 9/240 without the hotword, 106/240 with it) and also
    LOWERED true accepts (136/144 without, 104/144 with). So no hotword at all."""
    seen: list[Any] = []

    class Rec(FakeSTT):
        def transcribe(self, audio: Any, *, language: str = "en", hotwords: Any = None) -> Any:
            seen.append(hotwords)
            return super().transcribe(audio, language=language, hotwords=hotwords)

    c, emitted = Clock(), []
    s = session(["hey petra what's on my list"], c, emitted)
    s.stt = Rec(["hey petra what's on my list"])
    await s._turn(np.zeros(16000, dtype=np.float32))
    assert seen == [None]
