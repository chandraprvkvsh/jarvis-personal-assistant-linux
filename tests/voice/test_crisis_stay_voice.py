"""The crisis card ends with "Do you want me to keep talking?". On voice, the short yes/no that answers it must reach
the agent (whose `_after_card` gives the fixed reply), even when it carries no wake phrase (hands-free) and even when the
recogniser is unsure of a one-word "haan" (which used to get the low-confidence safe line instead). Only a short yes/no
within the 30-minute window gets this; everything else follows the usual wake and safe-line rules."""

from __future__ import annotations

import asyncio
import contextlib

import anyio
import numpy as np
import pytest

from personal_assistant.agent import crisis
from personal_assistant.contracts.events import Crisis
from personal_assistant.contracts.fakes import FakeAudioSink, FakeTTS, FakeVAD
from personal_assistant.contracts.settings import VoiceSettings
from personal_assistant.contracts.voice import Transcript
from personal_assistant.voice.session import VoiceSessionImpl

pytestmark = pytest.mark.anyio


class Assistant:
    def __init__(self) -> None:
        self.texts: list[str] = []

    async def run_turn(self, conversation_id, text, **kw):
        self.texts.append(text)
        if crisis.check_crisis(text) is not None:
            yield Crisis(card=crisis.card_for("IN"))


class Stt:
    def __init__(self) -> None:
        self.next: Transcript | None = None

    def transcribe(self, audio, **kw):
        assert self.next is not None
        return self.next


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


def make(phrase: str | None = "hey jarvis"):
    a, stt, clock = Assistant(), Stt(), Clock()
    s = VoiceSessionImpl(
        vad=FakeVAD([0.0]), stt=stt, tts=FakeTTS(), assistant=a,  # type: ignore[arg-type]
        settings=VoiceSettings(mode="handsfree", wake_phrase=phrase), emit=None, clock=clock,
    )  # fmt: skip
    s._sink = FakeAudioSink()
    s._limiter_stt = anyio.CapacityLimiter(1)
    s._limiter_tts = anyio.CapacityLimiter(1)
    return s, a, stt, clock


async def say(s, stt, text, **kw):
    stt.next = Transcript(text=text, duration_s=1.0, engine="fake", **kw)
    s._start_turn(np.zeros(16000, np.float32))
    with contextlib.suppress(asyncio.CancelledError):
        await s._turn_task


async def test_yes_without_the_wake_phrase_after_the_card_reaches_the_agent():
    s, a, stt, clock = make()
    await say(s, stt, "hey jarvis I want to die")
    assert a.texts == ["I want to die"]
    clock.t += 60
    await say(s, stt, "yes")
    assert a.texts[-1] == "yes"


async def test_low_confidence_haan_after_the_card_is_not_the_safe_line():
    s, a, stt, clock = make()
    await say(s, stt, "hey jarvis I want to die")
    await say(s, stt, "haan", avg_logprob=-1.2)
    assert a.texts[-1] == "haan"


async def test_no_without_the_wake_phrase_after_the_card_reaches_the_agent():
    s, a, stt, clock = make()
    await say(s, stt, "hey jarvis I want to die")
    await say(s, stt, "no thanks")
    assert a.texts[-1] == "no thanks"


async def test_without_a_card_the_wake_rule_is_unchanged():
    s, a, stt, clock = make()
    await say(s, stt, "yes")
    assert a.texts == []


async def test_after_the_window_the_wake_rule_is_back():
    s, a, stt, clock = make()
    await say(s, stt, "hey jarvis I want to die")
    clock.t += crisis.STAY_WINDOW_S + 1
    await say(s, stt, "yes")
    assert a.texts == ["I want to die"]


async def test_only_a_short_yes_or_no_skips_the_wake_rule():
    s, a, stt, clock = make()
    await say(s, stt, "hey jarvis I want to die")
    await say(s, stt, "turn off the lights")
    assert a.texts == ["I want to die"]
