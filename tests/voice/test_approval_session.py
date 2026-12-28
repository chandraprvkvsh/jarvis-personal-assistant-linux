"""The session hooks: read-back as trusted text, the ack-gated window, and the model never seeing the answer."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any, Literal
from uuid import UUID

import numpy as np
import pytest
from tests.core.va_helpers import WORDS, Harness

from personal_assistant.agent.voice_approval import ApprovalManager, SessionApproval
from personal_assistant.contracts.events import ApprovalRequired, ChatEvent, TurnDone, TurnStarted
from personal_assistant.contracts.fakes import FakeAudioSink, FakeTTS, FakeVAD
from personal_assistant.contracts.voice import Transcript
from personal_assistant.voice.session import VoiceSessionImpl

pytestmark = pytest.mark.anyio
FRAME = np.zeros(512, dtype=np.float32)
STT_DELAY_S = 0.0  # tests set it to simulate a slow runner


class Assistant:
    def __init__(self, rec: Any) -> None:
        self.rec = rec
        self.calls: list[str] = []

    async def run_turn(
        self, cid: str, text: str, *, source: Literal["text", "voice"]
    ) -> AsyncIterator[ChatEvent]:
        self.calls.append(text)
        yield TurnStarted(turn_id=self.rec.turn_id)
        if len(self.calls) == 1:
            yield ApprovalRequired(action=self.rec)
        yield TurnDone(turn_id=self.rec.turn_id, message_id=1)

    async def cancel(self, turn_id: UUID) -> None:
        return None


class STT:
    """First utterance: the request. Later ones come from `answer()`, which may read the live code."""

    name = "stt"

    def __init__(self, first: str, answer: Callable[[], str], logp: float = -0.2) -> None:
        self.first, self.answer, self.n, self.logp = first, answer, 0, logp

    def load(self) -> None:
        return None

    def transcribe(self, audio: np.ndarray, *, language: str = "en", hotwords: Any = None) -> Transcript:
        if self.n == 0 and STT_DELAY_S:
            time.sleep(STT_DELAY_S)  # a slow CI runner: transcription takes longer than the fixed 50 ms
        text = self.first if self.n == 0 else self.answer()
        self.n += 1
        return Transcript(text=text, duration_s=1.0, engine="stt", avg_logprob=self.logp)


class Script:
    def __init__(self, steps: Sequence[Any]) -> None:
        self.steps = steps

    async def frames(self) -> AsyncIterator[np.ndarray]:
        for s in self.steps:
            if isinstance(s, np.ndarray):
                yield s
                await asyncio.sleep(0)
            else:
                await s()


def build(tmp_path: Any, answer: Callable[[], str], caps: dict[str, bool] | None, logp: float = -0.2) -> Any:
    h = Harness(tmp_path)
    mgr = ApprovalManager(
        h.rt.conn, h.rt.store, h.rt.services.approvals, h.rt.settings, probe=h.probe, words=WORDS
    )  # real monotonic clock
    rec = h.propose()
    assistant = Assistant(rec)
    s = VoiceSessionImpl(
        vad=FakeVAD(),
        stt=STT("mark task seven done", answer, logp),  # type: ignore[arg-type]
        tts=FakeTTS(),
        assistant=assistant,  # type: ignore[arg-type]
    )
    s.client_caps = caps or {}
    s.approval = SessionApproval(mgr, s)
    return h, mgr, rec, assistant, s


async def run_two(s: VoiceSessionImpl, mgr: ApprovalManager, sink: FakeAudioSink, gap: float) -> None:
    async def ack_then_wait() -> None:
        # wait for the read-back to actually be played (a fixed 50 ms was a race on slow CI runners)
        for _ in range(500):
            if any(c[0] == "play" for c in sink.calls):
                break
            await asyncio.sleep(0.01)
        for c in sink.calls:
            if c[0] == "play":
                mgr.acked(
                    int(str(c[1])), s.approval.key
                )  # what the daemon's `played{utterance_id}` message does
        await asyncio.sleep(gap)

    steps: list[Any] = [
        s.ptt_down,
        *[FRAME] * 10,
        s.ptt_up,
        ack_then_wait,
        s.ptt_down,
        *[FRAME] * 10,
        s.ptt_up,
    ]
    await s.run(Script(steps), sink, "c1")


@pytest.mark.parametrize(
    "stt_delay", [0.0, 0.15]
)  # 0.15: a slow CI runner (regression: the ack used to race)
async def test_spoken_challenge_end_to_end_model_never_sees_the_answer(tmp_path, monkeypatch, stt_delay):
    monkeypatch.setattr(f"{__name__}.STT_DELAY_S", stt_delay)
    h, mgr, rec, assistant, s = build(
        tmp_path, lambda: f"confirm {' '.join(mgr.active.code)}", {"native": True, "half_duplex": True}
    )
    sink = FakeAudioSink()
    await run_two(s, mgr, sink, 1.3)
    assert assistant.calls == ["mark task seven done"]  # the answer was swallowed by the approval module
    assert h.mom.done == [7] and h.status(rec) == "succeeded"
    assert any(
        "confirm" in t for t in mgr.recent_tts()
    )  # the trusted read-back kept "confirm" through the normaliser
    assert h.events("approval.decided")[0]["detail_json"] == '{"via": "voice_code"}'


async def test_answer_inside_the_400ms_tail_is_rejected(tmp_path):
    h, mgr, rec, assistant, s = build(
        tmp_path, lambda: f"confirm {' '.join(mgr.active.code)}", {"native": True, "half_duplex": True}
    )
    await run_two(s, mgr, FakeAudioSink(), 0.0)
    assert h.mom.done == [] and h.status(rec) == "proposed"


async def test_browser_or_full_duplex_client_gets_no_voice_challenge(tmp_path):
    for caps in (None, {}, {"native": True}, {"half_duplex": True}):
        h, mgr, rec, assistant, s = build(tmp_path / str(caps), lambda: "confirm maple tiger", caps)
        sink = FakeAudioSink()
        await run_two(s, mgr, sink, 1.3)
        assert mgr.active is None and h.mom.done == [] and h.status(rec) == "proposed"
        assert h.events("approval.challenge_issued") == []
        assert len(assistant.calls) == 2  # with no challenge the words are ordinary speech


async def test_tts_fed_back_at_full_duplex_never_approves(tmp_path):
    spoken: list[str] = []
    h, mgr, rec, assistant, s = build(tmp_path, lambda: spoken[-1], {"native": True, "half_duplex": True})
    orig = mgr.note_spoken

    def note(text: str) -> None:
        spoken.append(text)
        orig(text)

    mgr.note_spoken = note
    await run_two(s, mgr, FakeAudioSink(), 0.9)  # the "mic" returns exactly what was just spoken
    assert h.mom.done == [] and h.status(rec) == "proposed"
    results = [e["outcome"] for e in h.events("approval.attempt")]
    assert results and set(results) <= {"echo", "early"}


async def test_low_confidence_answer_is_not_accepted(tmp_path):
    h, mgr, rec, assistant, s = build(
        tmp_path,
        lambda: f"confirm {' '.join(mgr.active.code)}",
        {"native": True, "half_duplex": True},
        logp=-1.2,
    )
    await run_two(s, mgr, FakeAudioSink(), 0.9)
    assert h.mom.done == [] and h.status(rec) == "proposed"
