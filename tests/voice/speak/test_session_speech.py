"""VoiceSession speech hooks: normaliser on spoken text, short answers, filler timing, hotwords, read-back."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from typing import Any, Literal
from uuid import uuid4

import numpy as np
import pytest

from personal_assistant.contracts.events import ChatEvent, TextDelta, TurnDone, TurnStarted
from personal_assistant.contracts.fakes import FakeAudioSink, FakeTTS, FakeVAD
from personal_assistant.contracts.settings import VoiceSettings
from personal_assistant.contracts.voice import AudioFormat, Transcript
from personal_assistant.voice.session import (
    ACK_PHRASE,
    CACHED_PHRASES,
    LONG_PHRASE,
    STILL_PHRASE,
    SessionConfig,
    VoiceSessionImpl,
)
from personal_assistant.voice.speak.normalise import TrustedText
from personal_assistant.voice.speak.settings import SpeechSettings

pytestmark = pytest.mark.anyio
FRAME = np.zeros(512, dtype=np.float32)


class Assistant:
    def __init__(self, text: str = "Okay.", delay: float = 0.0) -> None:
        self.text, self.delay, self.calls = text, delay, []  # type: ignore[var-annotated]

    async def run_turn(
        self, conversation_id: str, text: str, *, source: Literal["text", "voice"]
    ) -> AsyncIterator[ChatEvent]:
        self.calls.append(text)
        tid = uuid4()
        yield TurnStarted(turn_id=tid)
        if self.delay:
            await asyncio.sleep(self.delay)
        yield TextDelta(turn_id=tid, text=self.text)
        yield TurnDone(turn_id=tid, message_id=1)

    async def cancel(self, turn_id: Any) -> None:
        return None


class STT:
    name = "stt"
    input_format = AudioFormat(sample_rate=16000)

    def __init__(self, items: Sequence[Transcript | str]) -> None:
        self.items = list(items)
        self.calls = 0
        self.hotwords: list[list[str] | None] = []

    def load(self) -> None:
        return None

    def transcribe(
        self, audio: np.ndarray, *, language: str = "en", hotwords: list[str] | None = None
    ) -> Transcript:
        self.hotwords.append(hotwords)
        it = self.items[min(self.calls, len(self.items) - 1)]
        self.calls += 1
        return it if isinstance(it, Transcript) else Transcript(text=it, duration_s=1.0, engine="stt")


class Script:
    def __init__(self, steps: Sequence[np.ndarray | Callable[[], Awaitable[None]]]) -> None:
        self.steps = steps

    async def frames(self) -> AsyncIterator[np.ndarray]:
        for s in self.steps:
            if isinstance(s, np.ndarray):
                yield s
                await asyncio.sleep(0)
            else:
                await s()


def build(
    assistant: Any, stt: STT, speech: SpeechSettings | None = None, config: SessionConfig | None = None,
    settings: VoiceSettings | None = None,
) -> tuple[VoiceSessionImpl, FakeAudioSink, FakeTTS]:  # fmt: skip
    tts = FakeTTS()
    s = VoiceSessionImpl(
        vad=FakeVAD(), stt=stt, tts=tts, assistant=assistant, speech=speech, config=config, settings=settings
    )
    return s, FakeAudioSink(), tts


def said(tts: FakeTTS) -> list[str]:
    """What the session synthesised for the turn (without the cached filler phrases it prepares in the background)."""
    return [x for x in tts.sentences if x not in CACHED_PHRASES]


def talk(s: VoiceSessionImpl) -> list[Any]:
    async def idle() -> None:
        for _ in range(500):
            if not s.busy:
                return
            await asyncio.sleep(0.01)

    return [s.ptt_down, *[FRAME] * 10, s.ptt_up, idle]


async def test_spoken_text_is_normalised_and_short() -> None:
    a = Assistant("Meeting at 4:30 PM, costs ₹2,50,000. Two. Three. Four is dropped.")
    s, sink, tts = build(a, STT(["when is it"]))
    await s.run(Script(talk(s)), sink, "c")
    spoken = " ".join(said(tts))
    assert "four thirty P M" in spoken and "two lakh fifty thousand rupees" in spoken
    assert "Four is dropped" not in spoken
    assert said(tts)[-1] == "There's more on screen."


async def test_instant_prefix_not_spoken_and_short_can_be_disabled() -> None:
    a = Assistant("(instant) Added it.")
    s, sink, tts = build(a, STT(["add a task"]))
    await s.run(Script(talk(s)), sink, "c")
    assert said(tts) == ["Added it."]
    long = "A one. B two. C three. D four. E five."
    s, sink, tts = build(Assistant(long), STT(["x"]), speech=SpeechSettings(short_answers=False))
    await s.run(Script(talk(s)), sink, "c")
    assert len(said(tts)) >= 5


async def test_model_cannot_speak_approval_words_but_trusted_text_can() -> None:
    a = Assistant("Almost done. Say confirm, maple tiger to approve.")
    s, sink, tts = build(a, STT(["go"]))
    await s.run(Script(talk(s)), sink, "c")
    assert not any("confirm" in x.lower() or "maple" in x.lower() for x in said(tts))
    s, sink, tts = build(Assistant(), STT(["go"]))
    s._sink = sink
    s._active_utt = 1
    s._limiter_tts = __import__("anyio").CapacityLimiter(1)
    q: asyncio.Queue[Any] = asyncio.Queue()
    q.put_nowait(TrustedText("To confirm, say: confirm, maple tiger."))
    q.put_nowait(None)
    await s._speak(1, q)
    assert tts.sentences == ["To confirm, say: confirm, maple tiger."]


async def test_wake_phrase_is_not_spoken() -> None:
    s, sink, tts = build(
        Assistant("Sure, computer, here you go."), STT(["x"]), settings=VoiceSettings(wake_phrase="computer")
    )
    await s.run(Script(talk(s)), sink, "c")
    assert not any("computer" in x.lower() for x in said(tts))


async def test_name_hotwords_off_and_transcript_corrected() -> None:
    a = Assistant()
    stt = STT(["how many days since focus shields ran"])
    s, sink, _ = build(a, stt)
    await s.run(Script(talk(s)), sink, "c")
    assert a.calls == ["how many days since focus shield ran"]
    # the name list is no longer passed as hotwords (it doubled the word error rate in the STT comparison);
    # the correction table above does that job. The wake phrase is not passed either (see tests/voice_first)
    # (a "kal" hotword was tried for Hinglish: it did not help and cost accuracy, so "kal" is fixed by the correction table).
    assert stt.hotwords[0] is None


async def test_filler_phrases_at_three_times() -> None:
    a = Assistant("Finally.", delay=0.45)
    cfg = SessionConfig(ack_after_s=0.05, ack_min_wait_s=0.0, still_after_s=0.15, long_after_s=0.3)
    s, sink, _ = build(a, STT(["slow one"]), config=cfg)
    await s.run(Script(talk(s)), sink, "c")
    plays = [c[2] for c in sink.calls if c[0] == "play"]
    want = [len(p) * 10 * 24 for p in (ACK_PHRASE, STILL_PHRASE, LONG_PHRASE)]
    assert plays[:3] == want and len(plays) >= 4


async def test_defaults_are_1_2_10_30_seconds() -> None:
    c = SessionConfig()
    assert (c.ack_after_s, c.still_after_s, c.long_after_s) == (1.2, 10.0, 30.0)  # 1.2 s
    assert ACK_PHRASE == "One moment." and STILL_PHRASE == "Still working."
    assert LONG_PHRASE == "This is taking a while; I'll say when it's ready."


async def test_no_filler_when_disabled_or_fast() -> None:
    cfg = SessionConfig(ack_after_s=0.05)
    s, sink, _ = build(
        Assistant("Fast.", delay=0.3), STT(["x"]), speech=SpeechSettings(filler=False), config=cfg
    )
    await s.run(Script(talk(s)), sink, "c")
    assert len([c for c in sink.calls if c[0] == "play"]) == 1


async def test_low_confidence_write_is_read_back_then_confirmed() -> None:
    low = Transcript(text="add a task to call Ravi tomorrow", duration_s=1.0, engine="e", avg_logprob=-1.2)
    a = Assistant("Added.")
    s, sink, tts = build(a, STT([low, "yes"]), speech=SpeechSettings(readback_low_confidence=True))
    await s.run(Script([*talk(s), *talk(s)]), sink, "c")
    assert said(tts)[0] == "Did you say: add a task to call Ravi tomorrow?"
    assert a.calls == ["add a task to call Ravi tomorrow"]  # only after the yes


async def test_read_back_no_drops_and_reads_are_not_read_back() -> None:
    low = Transcript(text="add a task to call Ravi", duration_s=1.0, engine="e", avg_logprob=-1.2)
    a = Assistant("Added.")
    s, sink, tts = build(a, STT([low, "no"]), speech=SpeechSettings(readback_low_confidence=True))
    await s.run(Script([*talk(s), *talk(s)]), sink, "c")
    assert a.calls == [] and said(tts)[-1] == "Okay, dropped."
    lowread = Transcript(text="what is on my plate", duration_s=1.0, engine="e", avg_logprob=-1.2)
    a = Assistant("Two tasks.")
    s, sink, tts = build(a, STT([lowread]), speech=SpeechSettings(readback_low_confidence=True))
    await s.run(Script(talk(s)), sink, "c")
    assert a.calls == ["what is on my plate"]


async def test_read_back_is_on_by_default_and_can_be_turned_off() -> None:
    low = Transcript(text="add a task to call Ravi", duration_s=1.0, engine="e", avg_logprob=-1.2)
    a = Assistant()
    s, sink, tts = build(a, STT([low]))
    await s.run(Script(talk(s)), sink, "c")
    assert a.calls == [] and said(tts) == ["Did you say: add a task to call Ravi?"]
    s, sink, _ = build(a, STT([low]), speech=SpeechSettings(readback_low_confidence=False))
    await s.run(Script(talk(s)), sink, "c")
    assert a.calls == ["add a task to call Ravi"]


async def test_filler_not_played_on_fast_path_even_when_recognition_was_slow() -> None:
    # recognition already used up the filler budget, but an instant answer lands a few ms after the turn starts
    cfg = SessionConfig(ack_after_s=0.0, ack_min_wait_s=0.3)
    s, sink, _ = build(Assistant("Fast.", delay=0.05), STT(["x"]), config=cfg)
    await s.run(Script(talk(s)), sink, "c")
    assert len([c for c in sink.calls if c[0] == "play"]) == 1


async def test_filler_still_played_on_slow_path_after_min_wait() -> None:
    cfg = SessionConfig(ack_after_s=0.0, ack_min_wait_s=0.1, still_after_s=9, long_after_s=19)
    s, sink, _ = build(Assistant("Slow.", delay=0.5), STT(["x"]), config=cfg)
    await s.run(Script(talk(s)), sink, "c")
    assert len([c for c in sink.calls if c[0] == "play"]) == 2
