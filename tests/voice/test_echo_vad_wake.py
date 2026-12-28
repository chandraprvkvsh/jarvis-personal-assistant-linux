from __future__ import annotations

import asyncio
from typing import Any

import numpy as np
import pytest

from personal_assistant.contracts.fakes import FakeAssistantService, FakeAudioSink, FakeSTT, FakeTTS, FakeVAD
from personal_assistant.contracts.settings import VoiceSettings
from personal_assistant.voice.echo import EchoGuard, similarity
from personal_assistant.voice.runtime import FakeVoiceRuntime, session_vad
from personal_assistant.voice.session import VoiceSessionImpl

pytestmark = pytest.mark.anyio
FRAME = np.zeros(512, dtype=np.float32)


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def test_similarity_exact_partial_and_different() -> None:
    spoken = "You have three tasks today. The first is call the accountant."
    assert similarity("you have three tasks today", spoken) >= 0.99
    assert similarity("call the accountant", spoken) >= 0.99
    assert similarity("you have 3 tasks today", spoken) >= 0.7
    assert similarity("remind me to buy milk", spoken) < 0.5


def test_echo_guard_window_and_min_words() -> None:
    c = Clock()
    g = EchoGuard(clock=c)
    g.note("Your next reminder is the dentist at nine.")
    assert g.is_echo("your next reminder is the dentist at nine")
    assert g.is_echo("next reminder is the dentist")  # fragment, 0.7+ of its window
    assert not g.is_echo("add a task to call bob")
    assert not g.is_echo("dentist")  # single words are never dropped
    c.t = 10.5
    assert not g.is_echo("your next reminder is the dentist at nine")  # older than 10 s


def test_two_silero_clones_do_not_share_state() -> None:
    class State:
        def __init__(self) -> None:
            self.n = 0

        def clone(self) -> State:
            return State()

        frame_samples = 512

        def reset(self) -> None:
            self.n = 0

        def prob(self, frame: Any) -> float:
            self.n += 1
            return float(self.n)

    base = State()
    a, b = session_vad(base), session_vad(base)
    assert [a.prob(FRAME), a.prob(FRAME), b.prob(FRAME), a.prob(FRAME), b.prob(FRAME)] == [1, 2, 1, 3, 2]


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("onnxruntime") is None, reason="onnxruntime not installed"
)
def test_real_silero_clone_interleaved_sessions_match_isolated_runs() -> None:
    from personal_assistant.voice import models as mm
    from personal_assistant.voice.vad import SileroVAD

    man = mm.load_manifest()
    if mm.verify(man["silero-vad"]).status != "verified":
        pytest.skip("silero-vad not cached")
    base = SileroVAD(mm.path_for(man["silero-vad"], "silero_vad.onnx"))
    rng = np.random.default_rng(1)
    noise = [(rng.standard_normal(512) * 0.3).astype(np.float32) for _ in range(12)]
    quiet = [np.zeros(512, dtype=np.float32) for _ in range(12)]
    solo_a = base.clone()
    want = [solo_a.prob(f) for f in noise]
    a, b = base.clone(), base.clone()
    got_a: list[float] = []
    for fa, fb in zip(noise, quiet, strict=True):  # interleaved
        got_a.append(a.prob(fa))
        b.prob(fb)
    assert np.allclose(got_a, want, atol=1e-6)


async def test_two_interleaved_sessions_have_independent_vad_state() -> None:
    rt = FakeVoiceRuntime(vad=FakeVAD([0.9] * 12 + [0.0] * 25))
    sessions: list[VoiceSessionImpl] = []
    for _ in range(2):
        sessions.append(await rt.make_session(FakeAssistantService(), VoiceSettings(mode="handsfree"), _noop))
    assert sessions[0].vad is not sessions[1].vad
    for _ in range(5):
        sessions[0].vad.prob(FRAME)
    assert sessions[1].vad._i == 0  # type: ignore[attr-defined]


async def _noop(_: Any) -> None:
    return None


def hf_session(clock: Clock, wake: str | None = "computer") -> tuple[VoiceSessionImpl, FakeAssistantService]:
    assistant = FakeAssistantService()
    s = VoiceSessionImpl(
        vad=FakeVAD(),
        stt=FakeSTT(["computer what is next"]),
        tts=FakeTTS(),
        assistant=assistant,
        settings=VoiceSettings(mode="handsfree", wake_phrase=wake),
        clock=clock,
    )
    return s, assistant


class Once:
    def __init__(self, s: VoiceSessionImpl, n: int) -> None:
        self.s, self.n = s, n

    async def frames(self) -> Any:
        for _ in range(self.n):
            yield FRAME
            await asyncio.sleep(0)


async def test_wake_budget_pauses_after_twelve_candidates_per_minute() -> None:
    """The budget counts wake candidates (segments that start like the phrase), not every segment."""
    c = Clock()
    s, assistant = hf_session(c)
    assert not any(s._wake_candidate_trips("the meeting moved to friday") for _ in range(30))
    results = [s._wake_candidate_trips("computer what is next") for _ in range(13)]
    assert results[:12] == [False] * 12 and results[12] is True  # 13th candidate trips
    assert s._wake_budget_blocks() is True  # paused: no transcription
    c.t = 299
    assert s._wake_budget_blocks() is True
    c.t = 301
    assert s._wake_budget_blocks() is False  # pause over
    s2, _ = hf_session(c, wake=None)
    assert not any(s2._wake_budget_blocks() for _ in range(30))  # only with a wake phrase
    assert not any(s2._wake_candidate_trips("computer what is next") for _ in range(30))


async def test_echo_transcript_never_reaches_the_planner() -> None:
    assistant = FakeAssistantService()
    s = VoiceSessionImpl(
        vad=FakeVAD(),
        stt=FakeSTT(["you said hello assistant"]),
        tts=FakeTTS(),
        assistant=assistant,
        settings=VoiceSettings(),
    )
    s.echo.note("You said: hello assistant")
    sink = FakeAudioSink()
    sink_calls = sink.calls

    class Src:
        async def frames(self) -> Any:
            await s.ptt_down()
            for _ in range(10):
                yield FRAME
            await s.ptt_up()

    await s.run(Src(), sink, "c")
    assert assistant.calls == [] and sink_calls == []


def test_played_and_output_ok_hooks() -> None:
    s, _ = hf_session(Clock())
    seen: list[Any] = []
    s.on_played = lambda u: seen.append(("played", u))
    s.on_output_ok = lambda ok: seen.append(("ok", ok))
    s.mark_played(3)
    s.set_output_ok(False)
    assert seen == [("played", 3), ("ok", False)] and s.played == {3} and s.output_ok is False
