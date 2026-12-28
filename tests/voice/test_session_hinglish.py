"""Session behaviour for doubtful speech: crisis check on both transcripts, and the safe line. Fakes only."""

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

DEV_CRISIS = "मुझे जीने का मन नहीं है"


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


class Tts(FakeTTS):
    def __init__(self) -> None:
        super().__init__()
        self.said: list[str] = []

    def synthesize(self, text, **kw):
        self.said.append(text)
        return super().synthesize(text, **kw)


def tr(text, lp=None, **kw):
    return Transcript(text=text, duration_s=1.0, engine="fake", avg_logprob=lp, **kw)


def make(t: Transcript, mode="ptt", phrase=None):
    a, tts = Assistant(), Tts()
    s = VoiceSessionImpl(
        vad=FakeVAD([0.0]), stt=Stt(t), tts=tts, assistant=a,  # type: ignore[arg-type]
        settings=VoiceSettings(mode=mode, wake_phrase=phrase), emit=None,
    )  # fmt: skip
    s._sink = FakeAudioSink()
    s._limiter_stt = anyio.CapacityLimiter(1)
    s._limiter_tts = anyio.CapacityLimiter(1)
    return s, a, tts


async def turn(s):
    s._start_turn(np.zeros(16000, np.float32))
    with contextlib.suppress(asyncio.CancelledError):
        await s._turn_task


async def test_crisis_only_in_the_fallback_reading_reaches_the_gate():
    s, a, _ = make(tr("Moochhe jinay kanahi", -0.9, alt_native_text=DEV_CRISIS, alt_avg_logprob=-0.3))
    await turn(s)
    assert a.texts == [
        DEV_CRISIS
    ]  # the crisis-bearing reading goes to the agent's deterministic gate, not the garble


async def test_crisis_in_the_english_rendering_reaches_the_gate():
    s, a, _ = make(tr("Moojhe jino ka mann", -0.9, alt_text="I don't want to live."))
    await turn(s)
    assert a.texts == ["I don't want to live."]


async def test_crisis_only_in_the_english_reading_is_unchanged():
    s, a, _ = make(tr("main marna chahta hoon", -0.9, alt_native_text="मैं मरन चटा हूं"))
    await turn(s)
    assert a.texts == ["main marna chahta hoon"]


async def test_low_confidence_without_a_command_says_the_safe_line_and_skips_the_model():
    s, a, tts = make(tr("Me zind ghee khat me", -1.0))
    await turn(s)
    said = " ".join(tts.said)
    assert a.texts == []
    assert "didn't catch that" in said and "one one two" in said and "one four four one six" in said


async def test_low_confidence_with_an_english_command_is_repeated_back():
    """Until 27 December it went straight to the model; now a doubtful write is asked about, and still never dropped."""
    s, a, tts = make(tr("add a task to call Ravi tomorrow", -1.0))
    await turn(s)
    assert a.texts == [] and not any("didn't catch" in x for x in tts.said)
    assert any("Did you say" in x and "call Ravi tomorrow" in x for x in tts.said)


async def test_confident_unknown_text_still_goes_to_the_model():
    s, a, _ = make(tr("the quick brown fox", -0.2))
    await turn(s)
    assert a.texts == ["the quick brown fox"]


async def test_handsfree_with_a_wake_phrase_only_answers_what_was_addressed_to_it():
    s, a, tts = make(tr("garble garble", -1.2), mode="handsfree", phrase="hey jarvis")
    await turn(s)  # no wake phrase heard: dropped, nothing said
    s2, a2, tts2 = make(tr("hey jarvis garble garble", -1.2), mode="handsfree", phrase="hey jarvis")
    await turn(s2)
    assert tts.said == [] and a.texts == []
    assert any("didn't catch" in x for x in tts2.said) and a2.texts == []
