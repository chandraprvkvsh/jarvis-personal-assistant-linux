from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Sequence
from typing import Any, Literal
from uuid import UUID, uuid4

import numpy as np
import pytest

from personal_assistant.contracts.events import ChatEvent, TextDelta, TurnDone, TurnStarted
from personal_assistant.contracts.fakes import FakeAssistantService, FakeAudioSink, FakeSTT, FakeTTS, FakeVAD
from personal_assistant.contracts.settings import VoiceSettings
from personal_assistant.voice.session import ACK_PHRASE, SessionConfig, VoiceSessionImpl

pytestmark = pytest.mark.anyio

N = 512
FRAME = np.zeros(N, dtype=np.float32)


class HangingAssistant:
    """Says one sentence, then waits until cancelled (a slow model)."""

    def __init__(self) -> None:
        self.cancelled: list[UUID] = []
        self.calls: list[str] = []

    async def run_turn(
        self, conversation_id: str, text: str, *, source: Literal["text", "voice"]
    ) -> AsyncIterator[ChatEvent]:
        self.calls.append(text)
        tid = uuid4()
        yield TurnStarted(turn_id=tid)
        yield TextDelta(turn_id=tid, text="First sentence. Second one")
        await asyncio.sleep(30)
        yield TurnDone(turn_id=tid, message_id=1)

    async def cancel(self, turn_id: UUID) -> None:
        self.cancelled.append(turn_id)


Step = np.ndarray | Callable[[], Awaitable[None]]


class Script:
    """AudioSource that yields frames and runs async callbacks between them."""

    def __init__(self, steps: Sequence[Step], tail: Callable[[], Awaitable[None]] | None = None) -> None:
        self.steps = steps
        self.tail = tail

    async def frames(self) -> AsyncIterator[np.ndarray]:
        for s in self.steps:
            if isinstance(s, np.ndarray):
                yield s
                await asyncio.sleep(0)
            else:
                await s()
        if self.tail:
            await self.tail()


async def wait_for(cond: Callable[[], bool], timeout: float = 3.0) -> None:
    end = asyncio.get_running_loop().time() + timeout
    while not cond():
        if asyncio.get_running_loop().time() > end:
            raise AssertionError("condition not reached")
        await asyncio.sleep(0.01)


def make(
    assistant: Any,
    *,
    vad: FakeVAD | None = None,
    stt: FakeSTT | None = None,
    settings: VoiceSettings | None = None,
    config: SessionConfig | None = None,
    clock: Callable[[], float] | None = None,
) -> tuple[VoiceSessionImpl, FakeAudioSink, list[Any]]:
    events: list[Any] = []

    async def emit(obj: Any) -> None:
        events.append(obj)

    kwargs: dict[str, Any] = {}
    if clock:
        kwargs["clock"] = clock
    s = VoiceSessionImpl(
        vad=vad or FakeVAD(),
        stt=stt or FakeSTT(["hello assistant"]),
        tts=FakeTTS(),
        assistant=assistant,
        settings=settings,
        config=config,
        emit=emit,
        **kwargs,
    )
    return s, FakeAudioSink(), events


def types(events: list[Any]) -> list[str]:
    return [e["type"] if isinstance(e, dict) else e.type for e in events]


async def test_push_to_talk_full_turn() -> None:
    assistant = FakeAssistantService()
    s, sink, events = make(assistant)
    src = Script([s.ptt_down, *[FRAME] * 10, s.ptt_up])
    await s.run(src, sink, "c1")
    assert assistant.calls == [("c1", "hello assistant", "voice")]
    assert [e for e in events if isinstance(e, dict) and e["type"] == "transcript"][0][
        "text"
    ] == "hello assistant"
    plays = [c for c in sink.calls if c[0] == "play"]
    assert plays and plays[0][3] == 24000
    t = types(events)
    assert t.index("tts_begin") < t.index("tts_end") and "turn_done" in t


async def test_ptt_ignores_frames_when_button_not_held_and_short_taps() -> None:
    assistant = FakeAssistantService()
    s, sink, _ = make(assistant)
    await s.run(Script([*[FRAME] * 20, s.ptt_down, FRAME, s.ptt_up]), sink, "c")
    assert assistant.calls == []  # no audio while idle; one 32 ms frame is below the minimum


async def test_empty_transcript_makes_no_model_turn_but_asks_again() -> None:
    # the button was pressed, so the turn is never silent ("say it again?"); still no model call
    assistant = FakeAssistantService()
    s, sink, _ = make(assistant, stt=FakeSTT([""]))
    await s.run(Script([s.ptt_down, *[FRAME] * 10, s.ptt_up]), sink, "c")
    assert assistant.calls == [] and [c[0] for c in sink.calls] == ["play"]


async def test_handsfree_vad_segments_utterance() -> None:
    assistant = FakeAssistantService()
    probs = [0.0] * 3 + [0.9] * 12 + [0.0] * 25
    s, sink, events = make(assistant, vad=FakeVAD(probs), settings=VoiceSettings(mode="handsfree"))
    await s.run(Script([FRAME] * len(probs)), sink, "c")
    assert len(assistant.calls) == 1
    vad_events = [e["speaking"] for e in events if isinstance(e, dict) and e["type"] == "vad"]
    assert vad_events == [True, False]


async def test_handsfree_short_blip_is_discarded() -> None:
    assistant = FakeAssistantService()
    probs = [0.9] * 3 + [0.0] * 30
    s, sink, _ = make(assistant, vad=FakeVAD(probs), settings=VoiceSettings(mode="handsfree"))
    await s.run(Script([FRAME] * len(probs)), sink, "c")
    assert assistant.calls == []


async def test_ptt_barge_in_cancels_speech_and_model() -> None:
    assistant = HangingAssistant()
    s, sink, events = make(assistant)

    async def second_press() -> None:
        await wait_for(lambda: any(c[0] == "play" for c in sink.calls))
        await s.ptt_down()
        assert not s.busy

    src = Script([s.ptt_down, *[FRAME] * 10, s.ptt_up, second_press])
    await s.run(src, sink, "c")
    assert len(assistant.cancelled) == 1
    assert ("cancel", 1) in sink.calls
    assert "tts_cancel" in types(events)
    assert "tts_end" not in types(events)


async def test_stop_cancels_everything() -> None:
    assistant = HangingAssistant()
    s, sink, _ = make(assistant)

    async def stopper() -> None:
        await wait_for(lambda: any(c[0] == "play" for c in sink.calls))
        await s.stop()

    await s.run(Script([s.ptt_down, *[FRAME] * 10, s.ptt_up, stopper]), sink, "c")
    assert len(assistant.cancelled) == 1


class FakeClock:
    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t


async def _barge_run(
    loud_frames: int, *, barge_in: bool, gap_after: int = 0
) -> tuple[HangingAssistant, FakeAudioSink]:
    clock = FakeClock()
    assistant = HangingAssistant()
    # speech to start a turn, silence to end it, then the interruption
    probs = [0.9] * 12 + [0.0] * 20
    s, sink, _ = make(
        assistant,
        vad=FakeVAD(probs + [0.95] * loud_frames + [0.0] * gap_after),
        settings=VoiceSettings(mode="handsfree", barge_in=barge_in),
        clock=clock,
    )

    class Src:
        async def frames(self) -> AsyncIterator[np.ndarray]:
            for _ in range(len(probs)):
                yield FRAME
                await asyncio.sleep(0)
            await wait_for(lambda: any(c[0] == "play" for c in sink.calls))
            for _ in range(loud_frames + gap_after):
                clock.t += 0.032  # one 32 ms frame of fake time
                yield FRAME
                await asyncio.sleep(0)
            await s.stop()

    await s.run(Src(), sink, "c")
    return assistant, sink


async def test_handsfree_barge_in_needs_250ms_of_speech() -> None:
    assistant, sink = await _barge_run(12, barge_in=True)  # 12 x 32 ms = 384 ms
    assert ("cancel", 1) in sink.calls
    assert len(assistant.cancelled) >= 1


async def test_handsfree_short_noise_does_not_barge_in() -> None:
    assistant, sink = await _barge_run(5, barge_in=True, gap_after=5)  # 160 ms then silence
    assert sink.calls.count(("cancel", 1)) <= 1  # only the final stop() may cancel
    assert not any(c[0] == "play" and c[1] == 2 for c in sink.calls)


async def test_handsfree_barge_in_is_off_by_default() -> None:
    assistant, sink = await _barge_run(14, barge_in=False)
    assert sink.calls.count(("cancel", 1)) <= 1  # frames were ignored; only stop() cancels


async def test_working_on_it_cached_phrase_for_slow_model() -> None:
    assistant = FakeAssistantService(first_delay_s=0.4)
    s, sink, _ = make(assistant, config=SessionConfig(ack_after_s=0.05))
    await s.run(Script([s.ptt_down, *[FRAME] * 10, s.ptt_up]), sink, "c")
    ack_samples = len(ACK_PHRASE) * 10 * 24
    plays = [c[2] for c in sink.calls if c[0] == "play"]
    assert plays[0] == ack_samples and len(plays) >= 2


async def test_no_ack_when_model_is_fast() -> None:
    assistant = FakeAssistantService()
    s, sink, _ = make(assistant, config=SessionConfig(ack_after_s=0.5))
    await s.run(Script([s.ptt_down, *[FRAME] * 10, s.ptt_up]), sink, "c")
    ack_samples = len(ACK_PHRASE) * 10 * 24
    assert [c[2] for c in sink.calls if c[0] == "play"] != [ack_samples]
    assert all(c[2] != ack_samples for c in sink.calls if c[0] == "play")


async def test_wake_phrase_required_in_handsfree() -> None:
    assistant = FakeAssistantService()
    probs = [0.9] * 12 + [0.0] * 25
    stt = FakeSTT(["computer what is next", "no wake word here"])
    cfg = VoiceSettings(mode="handsfree", wake_phrase="computer")
    s, sink, _ = make(assistant, vad=FakeVAD(probs * 2), stt=stt, settings=cfg)
    await s.run(Script([FRAME] * len(probs) * 2), sink, "c")
    assert [c[1] for c in assistant.calls] == ["what is next"]


async def test_done_phrase_when_turn_has_no_text() -> None:
    from personal_assistant.voice.session import DONE_PHRASE

    class Silent:
        async def run_turn(
            self, conversation_id: str, text: str, *, source: Literal["text", "voice"]
        ) -> AsyncIterator[ChatEvent]:
            tid = uuid4()
            yield TurnStarted(turn_id=tid)
            yield TurnDone(turn_id=tid, message_id=1)

        async def cancel(self, turn_id: UUID) -> None:
            return None

    s, sink, _ = make(Silent())
    await s.run(Script([s.ptt_down, *[FRAME] * 10, s.ptt_up]), sink, "c")
    assert [c[2] for c in sink.calls if c[0] == "play"] == [len(DONE_PHRASE) * 10 * 24]


async def test_first_audio_starts_after_first_clause() -> None:
    from personal_assistant.contracts.fakes import FakeTTS

    assistant = FakeAssistantService(
        script=lambda tid, text: [
            TurnStarted(turn_id=tid),
            TextDelta(turn_id=tid, text="Sure thing, I will add that task right now. Done."),
            TurnDone(turn_id=tid, message_id=1),
        ]
    )
    s, sink, _ = make(assistant)
    await s.run(Script([s.ptt_down, *[FRAME] * 10, s.ptt_up]), sink, "c")
    tts = s.tts
    assert (
        isinstance(tts, FakeTTS)
        and "Sure thing," in tts.sentences
        and tts.sentences.index("Sure thing,") == 0
    )


class _DeadSTT(FakeSTT):
    """An engine the VRAM guard dropped from the GPU: using it fails (out of memory)."""

    def transcribe(self, *a: Any, **k: Any) -> Any:
        raise RuntimeError("CUDA failed with error out of memory")


async def test_a_long_session_follows_an_engine_swap_instead_of_failing_every_turn() -> None:
    """Soak finding: the runtime moved the engines GPU -> CPU after 10 minutes, but the open hands-free session kept the
    old GPU engines and every later turn failed (19 of 40) until the connection was reopened."""
    assistant = FakeAssistantService()
    s, sink, events = make(assistant, stt=_DeadSTT(["x"]))
    fresh = (FakeSTT(["hello assistant"]), FakeTTS())
    s.engine_source = lambda: fresh
    await s.run(Script([s.ptt_down, *[FRAME] * 10, s.ptt_up]), sink, "c1")
    assert assistant.calls == [("c1", "hello assistant", "voice")]
    assert not [e for e in events if not isinstance(e, dict) and getattr(e, "code", "") == "voice_error"]


async def _spoken_for(reply: str) -> tuple[list[tuple[Any, ...]], list[Any]]:
    from personal_assistant.contracts.events import TurnDone, TurnStarted

    def script(tid: UUID, text: str) -> list[Any]:
        return [
            TurnStarted(turn_id=tid),
            TextDelta(turn_id=tid, text=reply),
            TurnDone(turn_id=tid, message_id=1),
        ]

    s, sink, events = make(FakeAssistantService(script))
    await s.run(Script([s.ptt_down, *[FRAME] * 10, s.ptt_up]), sink, "c")
    return [c for c in sink.calls if c[0] == "play"], events


@pytest.mark.parametrize("reply", ["(ignore)", "(ignore).", "[ignore]", " (Ignore) "])
async def test_ignore_sentinel_is_never_spoken(reply: str) -> None:
    plays, _ = await _spoken_for(reply)
    assert plays == []  # not even "Done."


async def test_ordinary_answer_mentioning_ignore_is_still_spoken() -> None:
    plays, _ = await _spoken_for("I will ignore that spam filter rule.")
    assert plays


async def test_ignore_sentinel_with_trailing_explanation_is_never_spoken() -> None:
    plays, _ = await _spoken_for("(ignore) That sounds like the TV. Anything else?")
    assert plays == []
