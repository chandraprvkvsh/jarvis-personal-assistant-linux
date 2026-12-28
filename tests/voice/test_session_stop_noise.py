"""Server hooks for the native voice client: noise segments are dropped, the spoken word "stop" cancels without a model call."""

from __future__ import annotations

import asyncio
import contextlib

import anyio
import numpy as np
import pytest

from personal_assistant.contracts.fakes import FakeAudioSink, FakeSTT, FakeTTS, FakeVAD
from personal_assistant.contracts.settings import VoiceSettings
from personal_assistant.contracts.voice import Transcript
from personal_assistant.voice.session import VoiceSessionImpl

pytestmark = pytest.mark.anyio


class Assistant:
    def __init__(self) -> None:
        self.texts: list[str] = []

    async def run_turn(self, conversation_id, text, **kw):
        self.texts.append(text)
        if False:
            yield None


class Stt(FakeSTT):
    def __init__(self, tr: Transcript) -> None:
        super().__init__([tr.text])
        self.tr = tr

    def transcribe(self, audio, **kw):
        return self.tr


def make(tr: Transcript, mode: str = "handsfree", phrase: str | None = None):
    a = Assistant()
    s = VoiceSessionImpl(
        vad=FakeVAD([0.0]), stt=Stt(tr), tts=FakeTTS(), assistant=a,  # type: ignore[arg-type]
        settings=VoiceSettings(mode=mode, wake_phrase=phrase), emit=None,
    )  # fmt: skip
    s._sink = FakeAudioSink()
    s._limiter_stt = anyio.CapacityLimiter(1)
    s._limiter_tts = anyio.CapacityLimiter(1)
    return s, a


async def turn(s):
    s._start_turn(np.zeros(16000, np.float32))
    with contextlib.suppress(asyncio.CancelledError):
        await s._turn_task


def tr(text, **kw):
    return Transcript(text=text, duration_s=1.0, engine="fake", **kw)


async def test_noise_segment_is_dropped():
    s, a = make(tr("you", no_speech_prob=0.9))
    await turn(s)
    s2, a2 = make(tr("what is on today", compression_ratio=3.1))
    await turn(s2)
    s3, a3 = make(tr("what is on today", no_speech_prob=0.1, compression_ratio=1.2))
    await turn(s3)
    assert a.texts == [] and a2.texts == [] and a3.texts == ["what is on today"]


async def test_stop_word_is_not_sent_to_the_model_in_handsfree_only():
    s, a = make(tr("Stop."))
    await turn(s)
    s2, a2 = make(tr("stop"), mode="ptt")
    await turn(s2)
    assert a.texts == [] and a2.texts == ["stop"]


async def test_wake_phrase_is_fuzzy():
    s, a = make(tr("hey jarvas add a task"), phrase="hey jarvis")
    await turn(s)
    assert a.texts == ["add a task"]
