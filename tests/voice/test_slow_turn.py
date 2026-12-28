"""T6, voice: a turn that waits on a slow tool (voice/slow_turn.py).

The session says the acknowledgement at once and frees the microphone; other commands run meanwhile; the answer is said
once, when the user is not mid-sentence; Stop and "stop" cancel the call; nothing is said twice.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Any, Literal
from uuid import UUID, uuid4

import pytest

from personal_assistant.contracts.events import (
    ChatEvent,
    ErrorEvent,
    TextDelta,
    Thinking,
    ToolResultEvent,
    ToolStarted,
    TurnDone,
    TurnStarted,
)
from personal_assistant.contracts.fakes import FakeAudioSink, FakeSTT, FakeTTS, FakeVAD
from personal_assistant.contracts.settings import VoiceSettings
from personal_assistant.contracts.tools import ActionRecord, RiskTier
from personal_assistant.voice.session import (
    ACK_PHRASE,
    PRIVATE_PHRASE,
    SLOW_STOPPED_PHRASE,
    VoiceSessionImpl,
)

from .test_session import FRAME, Script, wait_for

pytestmark = pytest.mark.anyio

ACK = "Let me think about that with Wellbeing: one moment."
STILL = "Still with you: Wellbeing is working on it."
SUMMARY = "Start with ten slow breaths. Then write down the one task that matters most. More on screen."
FULL = (
    "Start with ten slow breaths. Then write down the one task that matters most. Take a short walk after lunch. "
    "Keep your phone out of the bedroom tonight."
)
QUICK = "It is nine o'clock."
ASK = "ask wellbeing how do I get through a heavy week"


class SlowAssistant:
    """A Wellbeing question takes `delay` seconds (slow protocol events); anything else is answered at once."""

    def __init__(self, delay: float, still_at: float | None = None) -> None:
        self.delay, self.still_at = delay, still_at
        self.calls: list[str] = []
        self.cancelled: list[UUID] = []
        self.answered = self.stilled = False
        self._stop = asyncio.Event()

    async def _wait(self, seconds: float) -> bool:
        try:
            await asyncio.wait_for(self._stop.wait(), seconds)
        except TimeoutError:
            return False
        return True

    async def run_turn(
        self, conversation_id: str, text: str, *, source: Literal["text", "voice"], **kw: Any
    ) -> AsyncIterator[ChatEvent]:
        self.calls.append(text)
        tid = uuid4()
        yield TurnStarted(turn_id=tid)
        if "wellbeing" not in text:
            yield TextDelta(turn_id=tid, text=QUICK)
            yield TurnDone(turn_id=tid, message_id=1)
            return
        yield Thinking(turn_id=tid, elapsed_s=0.0, phase="slow", note=ACK)
        left = self.delay
        stopped = False
        if self.still_at is not None:
            stopped = await self._wait(self.still_at)
            left -= self.still_at
            if not stopped:
                self.stilled = True
                yield Thinking(turn_id=tid, elapsed_s=self.still_at, phase="still", note=STILL)
        stopped = stopped or await self._wait(left)
        if stopped:
            yield ErrorEvent(code="cancelled", message="Stopped.")
            yield TurnDone(turn_id=tid, message_id=2)
            return
        act = ActionRecord(
            id=uuid4(), turn_id=tid, tool="wellbeing.ask", args={}, preview="Ask Project Wellbeing a question",
            tier=RiskTier.READ, status="running", created_utc=0,
        )  # fmt: skip
        yield ToolStarted(action=act)
        yield ToolResultEvent(action_id=act.id, ok=True, summary=SUMMARY)
        self.answered = True
        yield TextDelta(turn_id=tid, text=FULL)
        yield TurnDone(turn_id=tid, message_id=3)

    async def cancel(self, turn_id: UUID) -> None:
        self.cancelled.append(turn_id)
        self._stop.set()


def make(assistant: Any, texts: list[str], **kw: Any) -> tuple[VoiceSessionImpl, FakeAudioSink, list[Any]]:
    events: list[Any] = []

    async def emit(obj: Any) -> None:
        events.append(obj)

    s = VoiceSessionImpl(
        vad=kw.pop("vad", None) or FakeVAD(),
        stt=FakeSTT(texts),
        tts=FakeTTS(),
        assistant=assistant,
        emit=emit,
        **kw,
    )
    return s, track(s, FakeAudioSink()), events


def track(s: VoiceSessionImpl, sink: FakeAudioSink) -> FakeAudioSink:
    """Remember which sentence each played buffer is (the session's own synthesis step is wrapped, nothing else)."""
    texts: dict[int, str] = {}
    keep: list[Any] = []
    played: list[str] = []
    synth, play = s._synth, sink.play

    async def synth_(sentence: str) -> Any:
        pcm = await synth(sentence)
        texts[id(pcm)] = sentence
        keep.append(pcm)  # keeps the id unique for the test's lifetime
        return pcm

    async def play_(utterance_id: int, pcm: Any, fmt: Any) -> None:
        played.append(texts[id(pcm)])
        await play(utterance_id, pcm, fmt)

    s._synth = synth_  # type: ignore[method-assign]
    sink.play = play_  # type: ignore[method-assign]
    sink.played = played  # type: ignore[attr-defined]
    return sink


def said(s: VoiceSessionImpl, sink: FakeAudioSink) -> list[str]:
    """The sentences that were played, in order."""
    return list(sink.played)  # type: ignore[attr-defined]


def kinds(events: list[Any]) -> list[str]:
    return [e["type"] if isinstance(e, dict) else e.type for e in events]


TALK = [FRAME] * 10


async def test_ack_at_once_then_the_microphone_is_free_and_the_answer_is_said_once() -> None:
    a = SlowAssistant(delay=0.6)
    s, sink, events = make(a, [ASK, "what time is it"])
    loop = asyncio.get_running_loop()
    marks: dict[str, float] = {}

    async def after_ack() -> None:
        await wait_for(lambda: ACK in said(s, sink) and not s.busy)
        marks["ack"] = loop.time() - marks["t0"]
        assert s._slow.active and not a.answered  # Wellbeing is still thinking; the session is not busy

    async def start() -> None:
        marks["t0"] = loop.time()

    async def quick_done() -> None:
        await wait_for(lambda: QUICK in said(s, sink))
        assert not a.answered  # the quick command was answered while Wellbeing was still thinking

    async def finished() -> None:
        await wait_for(lambda: not s._slow.active)

    await s.run(
        Script(
            [start, s.ptt_down, *TALK, s.ptt_up, after_ack, s.ptt_down, *TALK, s.ptt_up, quick_done, finished]
        ),
        sink,
        "c",
    )
    assert marks["ack"] < 3.0  # (measured here: a few hundredths of a second)
    assert a.calls == [ASK, "what time is it"] and a.cancelled == []
    # the spoken answer is the three-sentence summary, once; the long text is shown, not read out
    out = said(s, sink)
    assert out[:2] == [ACK, QUICK] and " ".join(out[2:]) == SUMMARY and len(out) == len(set(out))
    shown = "".join(e.text for e in events if not isinstance(e, dict) and e.type == "text_delta")
    assert "Keep your phone out of the bedroom tonight." in shown
    assert kinds(events).count("turn_done") == 2
    assert " ".join(s._last_spoken) == SUMMARY  # "repeat that" repeats the answer


async def test_the_answer_waits_while_the_owner_is_mid_sentence() -> None:
    a = SlowAssistant(delay=0.2)
    s, sink, _ = make(a, [ASK, "what time is it"])

    async def after_ack() -> None:
        await wait_for(lambda: ACK in said(s, sink) and not s.busy)

    async def answer_ready_while_talking() -> None:
        await wait_for(lambda: a.answered)
        await asyncio.sleep(0.15)
        assert said(s, sink) == [ACK]  # the button is held: nothing is said over the user

    async def finished() -> None:
        await wait_for(lambda: not s._slow.active)

    await s.run(
        Script([s.ptt_down, *TALK, s.ptt_up, after_ack, s.ptt_down, *TALK, answer_ready_while_talking, s.ptt_up,
                finished]),
        sink,
        "c",
    )  # fmt: skip
    out = said(s, sink)
    assert (
        out[0] == ACK
        and out.count(QUICK) == 1
        and out.index(QUICK) < out.index("Start with ten slow breaths.")
    )
    assert len(out) == len(set(out))  # nothing twice


async def test_stop_cancels_the_call_and_nothing_more_is_said() -> None:
    a = SlowAssistant(delay=30)
    s, sink, events = make(a, [ASK])

    async def stop() -> None:
        await wait_for(lambda: ACK in said(s, sink) and not s.busy and s._slow.active)
        assert await s.cancel_slow() is True
        assert not s._slow.active

    await s.run(Script([s.ptt_down, *TALK, s.ptt_up, stop]), sink, "c")
    assert len(a.cancelled) == 1 and said(s, sink) == [ACK]
    assert any(not isinstance(e, dict) and e.type == "error" and e.code == "cancelled" for e in events)


async def test_a_barge_in_on_the_acknowledgement_does_not_cancel_the_call() -> None:
    a = SlowAssistant(delay=0.3)
    s, sink, _ = make(a, [ASK])

    async def barge() -> None:
        await wait_for(lambda: s._slow.active)
        await s.barge_in()
        await s.cancel_current()
        assert a.cancelled == [] and s._slow.active
        await wait_for(lambda: not s._slow.active)

    await s.run(Script([s.ptt_down, *TALK, s.ptt_up, barge]), sink, "c")
    assert "Start with ten slow breaths." in said(s, sink)


async def test_still_with_you_is_said_once_when_idle() -> None:
    a = SlowAssistant(delay=0.5, still_at=0.2)
    s, sink, _ = make(a, [ASK])

    async def finished() -> None:
        await wait_for(lambda: a.answered and not s._slow.active)

    await s.run(Script([s.ptt_down, *TALK, s.ptt_up, finished]), sink, "c")
    out = said(s, sink)
    assert out[:2] == [ACK, STILL] and out.count(STILL) == 1 and out[2] == "Start with ten slow breaths."


async def test_still_with_you_is_dropped_rather_than_said_over_the_owner() -> None:
    a = SlowAssistant(delay=0.5, still_at=0.2)
    s, sink, _ = make(a, [ASK])

    async def after_ack() -> None:
        await wait_for(lambda: ACK in said(s, sink) and not s.busy)

    async def hold() -> None:
        await wait_for(lambda: a.stilled)
        await asyncio.sleep(0.05)

    async def finished() -> None:
        await wait_for(lambda: not s._slow.active)

    # the second press is too short to be a request: the user held the button while the line was due
    await s.run(
        Script([s.ptt_down, *TALK, s.ptt_up, after_ack, s.ptt_down, hold, s.ptt_up, finished]), sink, "c"
    )
    out = said(s, sink)
    assert STILL not in out and out[0] == ACK and "Start with ten slow breaths." in out


async def test_with_guests_the_ack_is_neutral_and_the_answer_is_not_read_out() -> None:
    a = SlowAssistant(delay=0.1)
    s, sink, events = make(a, [ASK], privacy_lookup=lambda: True)

    async def finished() -> None:
        await wait_for(lambda: a.answered and not s._slow.active)

    await s.run(Script([s.ptt_down, *TALK, s.ptt_up, finished]), sink, "c")
    assert said(s, sink) == [ACK_PHRASE, PRIVATE_PHRASE]
    assert "text_delta" in kinds(events)  # still on screen


async def test_hands_free_stop_word_cancels_the_call_and_says_so() -> None:
    a = SlowAssistant(delay=30)
    one = [0.0] * 3 + [0.9] * 12 + [0.0] * 25
    s, sink, _ = make(a, [ASK, "stop"], vad=FakeVAD(one + one), settings=VoiceSettings(mode="handsfree"))

    async def after_ack() -> None:
        await wait_for(lambda: ACK in said(s, sink) and not s.busy and s._slow.active)

    async def stopped() -> None:
        await wait_for(lambda: SLOW_STOPPED_PHRASE in said(s, sink))

    await s.run(Script([*[FRAME] * len(one), after_ack, *[FRAME] * len(one), stopped]), sink, "c")
    assert len(a.cancelled) == 1 and a.calls == [ASK]  # "stop" never reached the agent
    assert said(s, sink) == [ACK, SLOW_STOPPED_PHRASE]


async def test_closing_the_session_cancels_the_call() -> None:
    a = SlowAssistant(delay=30)
    s, sink, _ = make(a, [ASK])

    async def wait_active() -> None:
        await wait_for(lambda: s._slow.active)

    await s.run(Script([s.ptt_down, *TALK, s.ptt_up, wait_active]), sink, "c")
    assert len(a.cancelled) == 1 and not s._slow.active


# ---- with the two-way conversation on: the slow hand-off and the follow-up rules live side by side
def heard(s: VoiceSessionImpl) -> list[str]:
    """Every sentence sent to the speaker (the session adds a pause to its own buffers, so `track` cannot match them)."""
    out: list[str] = []
    note = s.echo.note

    def spy(text: str) -> None:
        out.append(text)
        note(text)

    s.echo.note = spy  # type: ignore[method-assign]
    return out


async def test_conversation_on_nothing_is_asked_after_the_slow_acknowledgement() -> None:
    from personal_assistant.voice.conversation import phrases
    from personal_assistant.voice.conversation.settings import ConversationSettings

    a = SlowAssistant(delay=0.2)
    s, sink, _ = make(a, [ASK], conversation=ConversationSettings(anything_else="always"))
    out = heard(s)

    async def finished() -> None:
        await wait_for(lambda: a.answered and not s._slow.active)

    await s.run(Script([s.ptt_down, *TALK, s.ptt_up, finished]), FakeAudioSink(), "c")
    # the answer is still on its way: "Anything else?" after "one moment" would be answered before the answer came
    assert phrases.ANYTHING_ELSE not in out
    assert out[0] == ACK and " ".join(out[1:]) == SUMMARY
    assert s.conversation.state != "followup"  # no wake-less window opened on the acknowledgement


async def test_conversation_on_stop_word_still_cancels_the_slow_call_and_says_so() -> None:
    from personal_assistant.voice.conversation.settings import ConversationSettings

    a = SlowAssistant(delay=30)
    one = [0.0] * 3 + [0.9] * 12 + [0.0] * 25
    s, sink, _ = make(
        a,
        [ASK, "stop"],
        vad=FakeVAD(one + one),
        settings=VoiceSettings(mode="handsfree"),
        conversation=ConversationSettings(),
    )
    out = heard(s)

    async def after_ack() -> None:
        await wait_for(lambda: ACK in out and not s.busy and s._slow.active)

    async def stopped() -> None:
        await wait_for(lambda: SLOW_STOPPED_PHRASE in out)

    await s.run(Script([*[FRAME] * len(one), after_ack, *[FRAME] * len(one), stopped]), FakeAudioSink(), "c")
    assert len(a.cancelled) == 1 and a.calls == [ASK]  # "stop" never reached the agent
    assert out == [ACK, SLOW_STOPPED_PHRASE]


async def test_conversation_volume_applies_to_the_slow_answer() -> None:
    import numpy as np

    from personal_assistant.voice.conversation.settings import ConversationSettings

    a = SlowAssistant(delay=0.1)
    s, _, _ = make(a, [ASK], conversation=ConversationSettings(sentence_pause_ms=0))
    s.conversation.volume = 0.5
    sink = FakeAudioSink()
    peaks: list[float] = []
    play = sink.play

    async def play_(utterance_id: int, pcm: Any, fmt: Any) -> None:
        peaks.append(float(np.max(np.abs(pcm))) if pcm.size else 0.0)
        await play(utterance_id, pcm, fmt)

    sink.play = play_  # type: ignore[method-assign]

    async def finished() -> None:
        await wait_for(lambda: a.answered and not s._slow.active)

    await s.run(Script([s.ptt_down, *TALK, s.ptt_up, finished]), sink, "c")
    # the fake engine's sine peaks at 0.2: the acknowledgement (the turn) and the answer (slow_turn.py) are both halved
    assert len(peaks) >= 2 and all(0.05 < p <= 0.1 + 1e-6 for p in peaks)
