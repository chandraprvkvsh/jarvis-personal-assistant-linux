# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Voice speaks a planner answer sentence by sentence: with sentence streaming the first sentence is synthesised well
before the model finishes (the real Assistant, a fake model that streams 20 sentences with delays)."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Sequence

import numpy as np
import pytest

from personal_assistant import llm_host, paths
from personal_assistant.agent import services
from personal_assistant.contracts.fakes import FakeAudioSink, FakeTTS, FakeVAD
from personal_assistant.contracts.voice import AudioFormat, Transcript
from personal_assistant.voice.session import CACHED_PHRASES, VoiceSessionImpl

pytestmark = pytest.mark.anyio
FRAME = np.zeros(512, dtype=np.float32)
Q = "give me a thought for the afternoon"
SENTENCES = [f"Point number {i} is about the roadmap. " for i in range(20)]
DELAY = 0.05


@pytest.fixture(autouse=True)
def _fresh_phrase_cache():
    # TimedTTS renders 1 ms per character; its cached phrases must not leak into later tests (seen: test_session read
    # them and got audio ten times shorter). The cache is module-level in voice/session.py.
    from personal_assistant.voice import session as voice_session

    voice_session._PHRASE_CACHE.clear()
    yield
    voice_session._PHRASE_CACHE.clear()


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(services, "load_llm_config", lambda *a, **k: None)
    monkeypatch.setattr(paths, "state_dir", lambda: tmp_path / "state")
    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path / "data")
    for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(k, raising=False)
    llm_host.set_current(None)
    yield
    llm_host.set_current(None)


class STT:
    name = "stt"
    input_format = AudioFormat(sample_rate=16000)

    def load(self) -> None:
        return None

    def transcribe(self, audio, *, language="en", hotwords=None) -> Transcript:
        return Transcript(text=Q, duration_s=1.0, engine="stt")


class TimedTTS(FakeTTS):
    def __init__(self) -> None:
        super().__init__(ms_per_char=1)
        self.t0 = 0.0
        self.times: list[tuple[float, str]] = []

    def synthesize(self, sentence: str, *, voice: str, speed: float = 1.0) -> np.ndarray:
        if sentence not in CACHED_PHRASES:
            self.times.append((time.monotonic() - self.t0, sentence))
        return super().synthesize(sentence, voice=voice, speed=speed)


class Script:
    def __init__(self, steps: Sequence) -> None:
        self.steps = steps

    async def frames(self) -> AsyncIterator[np.ndarray]:
        for s in self.steps:
            if isinstance(s, np.ndarray):
                yield s
                await asyncio.sleep(0)
            else:
                await s()


async def _stream(messages, tools):
    full = ""
    for p in SENTENCES:
        await asyncio.sleep(DELAY)
        full += p
        yield "text", p
    yield "done", {"text": full, "tool_calls": []}


async def _first_sentence_s(tmp_path, stream_on: bool) -> tuple[float, list[str]]:
    from tests.advice.advice_helpers import make_adv_rt

    rt, _ = make_adv_rt(tmp_path)
    rt.assistant.advice_enabled = False
    rt.assistant.stream_sentences = stream_on
    rt.assistant.llm.stream = _stream
    tts = TimedTTS()
    s = VoiceSessionImpl(vad=FakeVAD(), stt=STT(), tts=tts, assistant=rt.assistant)

    async def mark() -> None:
        tts.t0 = time.monotonic()

    async def idle() -> None:
        for _ in range(1000):
            if not s.busy:
                return
            await asyncio.sleep(0.01)

    await s.run(Script([s.ptt_down, *[FRAME] * 10, mark, s.ptt_up, idle]), FakeAudioSink(), "c")
    assert tts.times, "nothing was spoken"
    return tts.times[0][0], [x for _, x in tts.times]


async def test_voice_first_sentence_is_earlier_with_sentence_streaming(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    before, said_before = await _first_sentence_s(tmp_path / "a", False)
    after, said_after = await _first_sentence_s(tmp_path / "b", True)
    print(f"\nvoice time-to-first-sentence: buffered={before:.3f}s streamed={after:.3f}s")
    assert said_after[0] == said_before[0]  # the same first words, just sooner
    assert after < before - 0.5
