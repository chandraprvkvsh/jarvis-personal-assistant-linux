"""Endpointing: a floor on the end-of-speech silence, and a short hold when the transcript stops mid-clause."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

import numpy as np
import pytest

from personal_assistant.contracts.fakes import FakeAssistantService, FakeAudioSink, FakeSTT, FakeTTS
from personal_assistant.contracts.settings import VoiceSettings
from personal_assistant.voice.endpoint import ends_mid_clause
from personal_assistant.voice.session import SessionConfig, VoiceSessionImpl

pytestmark = pytest.mark.anyio
FRAME = np.zeros(512, dtype=np.float32)


@pytest.mark.parametrize(
    "text",
    [
        "remind me to",
        "Remind me to.",
        "add a task to call the accountant and",
        "what is the",
        "schedule a meeting with",
        "I need to, ",
        "move it to...",
        "tell Priya that",
        "log thirty minutes of social media -",
    ],
)
def test_mid_clause(text: str) -> None:
    assert ends_mid_clause(text)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "what's on today",
        "remind me to call mum.",
        "gym 45 minutes",
        "mark it done",
        "yes",
        "stop",
        "log my lunch, dal and rice",
        "I'm done",
    ],
)
def test_complete(text: str) -> None:
    assert not ends_mid_clause(text)


def test_default_floor_is_at_least_500_ms() -> None:
    cfg = SessionConfig()
    assert cfg.min_silence_ms >= 500 and cfg.silence_ms >= cfg.min_silence_ms


class _Clock:
    t = 100.0

    def __call__(self) -> float:
        return self.t


class _NoResetVAD:
    frame_samples = 512

    def __init__(self, probs: list[float]) -> None:
        self.probs, self.i = probs, 0

    def reset(self) -> None:
        pass

    def prob(self, frame: np.ndarray) -> float:
        p = self.probs[min(self.i, len(self.probs) - 1)]
        self.i += 1
        return p


async def _run(
    texts: list[str], second_speech: bool, *, silence_ms: int = 600, min_silence_ms: int = 500
) -> tuple[FakeAssistantService, FakeSTT]:
    clock = _Clock()
    assistant = FakeAssistantService()
    stt = FakeSTT(texts)
    first = [0.9] * 12 + [0.0] * 22  # speech, then 22 x 32 ms = 704 ms of silence
    second = ([0.9] * 14 + [0.0] * 22) if second_speech else [0.0] * 22
    vad = _NoResetVAD(first + second)
    events: list[object] = []

    async def emit(obj: object) -> None:
        events.append(obj)

    s = VoiceSessionImpl(
        vad=vad,
        stt=stt,
        tts=FakeTTS(),
        assistant=assistant,
        settings=VoiceSettings(mode="handsfree", barge_in=True),
        config=SessionConfig(silence_ms=silence_ms, min_silence_ms=min_silence_ms, hold_ms=1500),
        emit=emit,
        clock=clock,
    )
    sink = FakeAudioSink()

    class Src:
        async def frames(self) -> AsyncIterator[np.ndarray]:
            for _ in range(len(first)):
                yield FRAME
                await asyncio.sleep(0)
            # wait until the first transcript exists, i.e. the turn is holding
            for _ in range(300):
                if stt.calls >= 1:
                    break
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.05)
            for _ in range(len(second)):
                clock.t += 0.032
                yield FRAME
                await asyncio.sleep(0)
            await asyncio.sleep(0.3)

    await s.run(Src(), sink, "c")
    return assistant, stt


async def test_continuation_during_hold_is_merged_into_one_turn() -> None:
    assistant, stt = await _run(["remind me to", "remind me to call mum"], second_speech=True)
    assert [c[1] for c in assistant.calls] == ["remind me to call mum"]
    assert stt.calls == 2


async def test_no_continuation_runs_the_turn_after_the_hold() -> None:
    assistant, stt = await _run(["remind me to"], second_speech=False)
    assert [c[1] for c in assistant.calls] == ["remind me to"]
    assert stt.calls == 1


async def test_complete_utterance_is_not_held() -> None:
    assistant, _ = await _run(["what's on today"], second_speech=False)
    assert [c[1] for c in assistant.calls] == ["what's on today"]


async def test_silence_below_floor_is_clamped() -> None:
    # silence_ms=100 would cut at 4 frames; the 500 ms floor needs 16 frames, so a 12-frame pause does not end it
    clock = _Clock()
    vad = _NoResetVAD([0.9] * 10 + [0.0] * 12 + [0.9] * 10 + [0.0] * 30)
    stt = FakeSTT(["what's on today"])
    assistant = FakeAssistantService()

    async def emit(obj: object) -> None:
        return None

    s = VoiceSessionImpl(
        vad=vad,
        stt=stt,
        tts=FakeTTS(),
        assistant=assistant,
        settings=VoiceSettings(mode="handsfree"),
        config=SessionConfig(silence_ms=100, min_silence_ms=500),
        emit=emit,
        clock=clock,
    )

    class Src:
        async def frames(self) -> AsyncIterator[np.ndarray]:
            for _ in range(62):
                yield FRAME
                await asyncio.sleep(0)

    await s.run(Src(), FakeAudioSink(), "c")
    assert stt.calls == 1  # one utterance, not two
