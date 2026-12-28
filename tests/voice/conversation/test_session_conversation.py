"""The conversation inside the real VoiceSessionImpl (fake engines, scripted VAD, injected clock).

Follow-up without the wake phrase, its echo and TV guards, closings with a sign-off, local commands, "you were saying?",
the varied acknowledgement, "Anything else?" after a change, Sources last, state events, the counted "didn't catch that",
and the rule that the follow-up window never approves anything.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable
from typing import Any
from uuid import UUID, uuid4

import numpy as np
import pytest

from personal_assistant.contracts.events import (
    ApprovalRequired,
    ChatEvent,
    TextDelta,
    ToolResultEvent,
    ToolStarted,
    TurnDone,
    TurnStarted,
)
from personal_assistant.contracts.fakes import (
    FakeAssistantService,
    FakeAudioSink,
    FakeSTT,
    FakeTTS,
    FakeVAD,
    sample_action,
)
from personal_assistant.contracts.settings import VoiceSettings
from personal_assistant.contracts.tools import RiskTier
from personal_assistant.contracts.voice import Transcript
from personal_assistant.voice.conversation import phrases
from personal_assistant.voice.conversation.events import HUB
from personal_assistant.voice.conversation.settings import ConversationSettings
from personal_assistant.voice.session import MISS_PHRASE, TYPE_PHRASE, SessionConfig, VoiceSessionImpl

pytestmark = pytest.mark.anyio

FRAME = np.zeros(512, dtype=np.float32)
UTTER = [0.0] * 3 + [0.9] * 12 + [0.0] * 19  # one utterance: ends (600 ms silence) on its last frame
WAKE = "hey jarvis"


class Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


class Feeder:
    """Frames advance the session clock by 32 ms each; callbacks run between utterances."""

    def __init__(self, clock: Clock) -> None:
        self.clock = clock
        self.steps: list[Any] = []

    def utter(self) -> Feeder:
        self.steps.extend([FRAME] * len(UTTER))
        return self

    def then(self, fn: Callable[[], Awaitable[None]]) -> Feeder:
        self.steps.append(fn)
        return self

    async def frames(self) -> AsyncIterator[np.ndarray]:
        for st in self.steps:
            if isinstance(st, np.ndarray):
                self.clock.t += 0.032
                yield st
                await asyncio.sleep(0)
            else:
                await st()


class Stt(FakeSTT):
    def __init__(self, texts: list[str], lp: float | None = None) -> None:
        super().__init__(texts)
        self.lp = lp

    def transcribe(
        self, audio: np.ndarray, *, language: str = "en", hotwords: list[str] | None = None
    ) -> Transcript:
        t = super().transcribe(audio, language=language, hotwords=hotwords)
        return t.model_copy(update={"avg_logprob": self.lp})


def reply(
    texts: dict[str, list[ChatEvent]] | None = None, default: str = "Okay."
) -> Callable[[UUID, str], Iterable[ChatEvent]]:
    def script(tid: UUID, text: str) -> list[ChatEvent]:
        evs = (texts or {}).get(text)
        if evs is None:
            evs = [TextDelta(turn_id=tid, text=default)]
        out: list[ChatEvent] = [TurnStarted(turn_id=tid)]
        for e in evs:
            out.append(e.model_copy(update={"turn_id": tid}) if hasattr(e, "turn_id") else e)
        out.append(TurnDone(turn_id=tid, message_id=1))
        return out

    return script


def text(t: str) -> TextDelta:
    return TextDelta(turn_id=uuid4(), text=t)


def make(
    assistant: Any,
    stt_texts: list[str],
    clock: Clock,
    *,
    wake: str | None = WAKE,
    caps: dict[str, bool] | None = None,
    conv: ConversationSettings | None = None,
    lp: float | None = None,
    config: SessionConfig | None = None,
) -> tuple[VoiceSessionImpl, FakeAudioSink, list[str], list[Any]]:
    events: list[Any] = []

    async def emit(obj: Any) -> None:
        events.append(obj)

    tts = FakeTTS()
    s = VoiceSessionImpl(
        vad=FakeVAD(UTTER),
        stt=Stt(stt_texts, lp),
        tts=tts,
        assistant=assistant,
        settings=VoiceSettings(mode="handsfree", wake_phrase=wake),
        emit=emit,
        clock=clock,
        conversation=conv if conv is not None else ConversationSettings(),
        config=config,
    )
    s.client_caps = caps if caps is not None else {"native": True, "half_duplex": True}
    spoken: list[str] = []  # every sentence the speaker said (cached phrases included), after normalisation
    note = s.echo.note

    def spy(text: str) -> None:
        spoken.append(text)
        note(text)

    s.echo.note = spy  # type: ignore[method-assign]
    return s, FakeAudioSink(), spoken, events


async def idle(s: VoiceSessionImpl, clock: Clock, advance: float = 1.0) -> None:
    for _ in range(300):
        if not s.busy:
            break
        await asyncio.sleep(0.01)
    clock.t += advance


def states(events: list[Any]) -> list[str]:
    return [e["state"] for e in events if isinstance(e, dict) and e.get("type") == "conversation"]


async def test_followup_without_wake_phrase_after_a_question() -> None:
    clock = Clock()
    a = FakeAssistantService(
        reply({"plan my day": [text("Sure. Which time works for you?")]}, default="Booked for ten.")
    )
    s, sink, _, events = make(a, [f"{WAKE} plan my day", "tomorrow at ten"], clock)
    f = Feeder(clock).utter()
    f.then(lambda: idle(s, clock)).utter().then(lambda: idle(s, clock))
    await s.run(f, sink, "c")
    assert [c[1] for c in a.calls] == ["plan my day", "tomorrow at ten"]
    assert s.conversation.window.accepted == ["time_ellipsis"]
    assert states(events)[:4] == ["thinking", "speaking", "followup", "thinking"]


async def test_no_followup_when_answer_invites_nothing() -> None:
    clock = Clock()
    a = FakeAssistantService(reply(default="You have three tasks today."))
    s, sink, _, _ = make(a, [f"{WAKE} what's on today", "and tomorrow"], clock)
    await s.run(
        Feeder(clock).utter().then(lambda: idle(s, clock)).utter().then(lambda: idle(s, clock)), sink, "c"
    )
    assert [c[1] for c in a.calls] == ["what's on today"]  # the follow-up needed the wake phrase


async def test_browser_on_speakers_never_takes_a_wakeless_followup() -> None:
    clock = Clock()
    a = FakeAssistantService(reply({"plan my day": [text("Which time works?")]}))
    s, sink, _, _ = make(a, [f"{WAKE} plan my day", "tomorrow at ten"], clock, caps={})
    await s.run(
        Feeder(clock).utter().then(lambda: idle(s, clock)).utter().then(lambda: idle(s, clock)), sink, "c"
    )
    assert len(a.calls) == 1 and s.conversation.window.rejected == ["echo_unsafe"]


async def test_tv_line_in_the_window_ends_the_session() -> None:
    clock = Clock()
    a = FakeAssistantService(reply({"plan my day": [text("Which time works?")]}))
    texts = [f"{WAKE} plan my day", "In other news, the markets fell sharply today.", "and tomorrow at ten"]
    s, sink, _, events = make(a, texts, clock)
    f = Feeder(clock).utter().then(lambda: idle(s, clock)).utter().then(lambda: idle(s, clock, 0.5))
    await s.run(f.utter().then(lambda: idle(s, clock)), sink, "c")
    assert len(a.calls) == 1
    assert s.conversation.window.rejected == ["broadcast", "closed"]
    assert states(events)[-1] == "ended"


async def test_window_expires_after_two_idle_windows() -> None:
    clock = Clock()
    a = FakeAssistantService(reply({"plan my day": [text("Which time works?")]}))
    s, sink, _, events = make(
        a, [f"{WAKE} plan my day", "tomorrow at ten"], clock, conv=ConversationSettings(followup_s=2)
    )

    async def wait_out() -> None:
        await idle(s, clock, 5.0)  # two 2 s windows pass with nothing said
        await asyncio.sleep(0.3)  # the ticker runs every 0.1 s

    await s.run(Feeder(clock).utter().then(wait_out).utter().then(lambda: idle(s, clock)), sink, "c")
    assert len(a.calls) == 1 and states(events).count("ended") == 1


async def test_closing_says_a_sign_off_and_ends() -> None:
    clock = Clock()
    a = FakeAssistantService(reply({"plan my day": [text("Which time works?")]}))
    s, sink, tts, events = make(a, [f"{WAKE} plan my day", "thanks, that's all"], clock)
    await s.run(
        Feeder(clock).utter().then(lambda: idle(s, clock)).utter().then(lambda: idle(s, clock)), sink, "c"
    )
    assert len(a.calls) == 1
    assert any(x in phrases.SIGN_OFFS for x in tts)
    assert states(events)[-1] == "ended"


async def test_hinglish_closing_with_wake_phrase() -> None:
    clock = Clock()
    a = FakeAssistantService(reply(default="Done."))
    s, sink, tts, _ = make(a, [f"{WAKE} theek hai bas"], clock)
    await s.run(Feeder(clock).utter().then(lambda: idle(s, clock)), sink, "c")
    assert a.calls == [] and any(x in phrases.SIGN_OFFS for x in tts)


async def test_local_volume_and_speed_commands_never_reach_the_model() -> None:
    clock = Clock()
    a = FakeAssistantService(reply(default="Done."))
    s, sink, tts, events = make(a, [f"{WAKE} louder", f"{WAKE} faster please"], clock)
    await s.run(
        Feeder(clock).utter().then(lambda: idle(s, clock)).utter().then(lambda: idle(s, clock)), sink, "c"
    )
    assert a.calls == []
    assert s.conversation.volume == 1.25 and s._speed() == 1.1
    assert "Louder." in tts and "Okay, a little faster." in tts
    assert [e["name"] for e in events if isinstance(e, dict) and e.get("type") == "local_command"] == [
        "louder",
        "faster",
    ]


async def test_interrupted_answer_is_remembered() -> None:
    clock = Clock()
    long = "First point is the deck. Second point is the hiring plan."
    a = FakeAssistantService(reply({"brief me": [text(long)]}))
    s, sink, tts, _ = make(a, ["brief me", "you were saying?"], clock, wake=None)

    async def cut() -> None:
        await idle(s, clock, 0.0)
        tl = s.conversation.timeline
        second = next(i for i in tl.items if i.text.startswith("Second point"))
        assert tl.first_at is not None
        clock.t = tl.first_at + second.start + 0.2  # the user talks over the second sentence
        await s.barge_in()

    await s.run(Feeder(clock).utter().then(cut).utter().then(lambda: idle(s, clock)), sink, "c")
    assert len(a.calls) == 1
    said = tts
    assert said.count("Second point is the hiring plan.") == 2
    assert sum(x.startswith("First point") for x in said) == 1


async def test_ack_pool_is_varied_on_slow_answers() -> None:
    clock = Clock()
    a = FakeAssistantService(reply(default="Here it is."), first_delay_s=0.25)
    cfg = SessionConfig(ack_after_s=0.05, ack_min_wait_s=0.0, still_after_s=9, long_after_s=19)
    s, sink, _, _ = make(a, ["one", "two", "three"], clock, wake=None, config=cfg)

    async def ready() -> None:
        for _ in range(500):
            if all(s._cached(p) is not None for p in phrases.ACK_POOL):
                return
            await asyncio.sleep(0.01)

    f = Feeder(clock).then(ready)
    for _ in range(3):
        f.utter().then(lambda: idle(s, clock))
    await s.run(f, sink, "c")
    acks = [c[2] for c in sink.calls if c[0] == "play" and c[2] in {len(p) * 240 for p in phrases.ACK_POOL}]
    assert len(acks) == 3
    assert s.conversation.acks.history == ["One moment.", "Mm-hm.", "On it."]  # varied, never twice in a row


def test_default_ack_waits_for_slow_answers_only() -> None:
    assert SessionConfig().ack_after_s == 1.2


async def test_anything_else_once_after_a_change_and_sources_last() -> None:
    clock = Clock()
    act = sample_action(status="running", tool="momentum.add_task").model_copy(update={"tier": RiskTier.LOW})
    evs: list[Any] = [
        ToolStarted(action=act),
        ToolResultEvent(action_id=act.id, ok=True, summary="added"),
        text("Added call Ravi (id: 8f3a2b91)."),
    ]
    src = [
        text(
            "The Fellowship deadline is in 12 days [1].\nSources: fellowships.com, https://www.livemint.com/x"
        )
    ]
    a = FakeAssistantService(reply({"add call ravi": evs, "add call meera": evs, "fellowship": src}))
    s, sink, tts, _ = make(a, ["add call ravi", "add call meera", "fellowship"], clock, wake=None)
    f = Feeder(clock)
    for _ in range(3):
        f.utter().then(lambda: idle(s, clock, 10.0))
    await s.run(f, sink, "c")
    assert tts.count(phrases.ANYTHING_ELSE) == 1
    assert all("8f3a" not in x and "eight f" not in x for x in tts)
    i = next(n for n, x in enumerate(tts) if "twelve days" in x)
    assert tts[i + 1] == "Sources: fellowships, livemint."  # last, and only names


async def test_not_caught_twice_then_suggest_typing() -> None:
    clock = Clock()
    a = FakeAssistantService(reply(default="x"))
    s, sink, tts, events = make(a, ["blorp flimm", "blorp flimm", "blorp flimm"], clock, wake=None, lp=-1.6)
    f = Feeder(clock)
    for _ in range(3):
        f.utter().then(lambda: idle(s, clock, 10.0))
    await s.run(f, sink, "c")
    assert a.calls == []
    asks = [x for x in tts if "catch" in x]  # ladder: say it again twice, then type it
    assert asks[:2] == [MISS_PHRASE] * 2 and asks[2] == TYPE_PHRASE
    assert sum("one one two" in x for x in tts) == 3  # the emergency line is unchanged
    assert [e.get("reason") for e in events if e.get("state") == "followup"][:1] == [
        "not_caught"
    ]  # mic stays open


class SpyApproval:
    """The voice approval hook: records what the session asks of it. It never matches here (no strict form)."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def heard(self, text: str, tr: Any, started_ago: float = 0.0) -> None:
        self.calls.append(f"heard:{text}")
        return None

    async def readback(self, action: Any, text: str, turn_id: Any) -> str:
        self.calls.append("readback")
        return "Approval needed. It is on screen."

    def spoken(self, text: str) -> None:
        pass

    def sent(self, utt: int) -> None:
        pass

    def challenge_open(self) -> bool:
        return False


async def test_followup_window_never_confirms_an_approval() -> None:
    clock = Clock()
    act = sample_action()
    a = FakeAssistantService(reply({"mark the deck done": [ApprovalRequired(action=act)]}, default="Okay."))
    s, sink, _, events = make(a, [f"{WAKE} mark the deck done", "yes"], clock)
    s.approval = SpyApproval()
    await s.run(
        Feeder(clock).utter().then(lambda: idle(s, clock)).utter().then(lambda: idle(s, clock)), sink, "c"
    )
    # the window opened for the approval, the bare "yes" went to the strict approval matcher first (which refused it)
    # and then to the normal path as text: nothing in the voice layer approved anything
    assert [c.lower() for c in s.approval.calls[:2]] == [f"heard:{WAKE} mark the deck done", "readback"]
    assert "heard:yes" in s.approval.calls
    assert not any(isinstance(e, dict) and e.get("type") == "approval" for e in events)
    assert s.conversation.window.accepted == ["yes_no"]


async def test_state_events_reach_the_hub() -> None:
    clock = Clock()
    q = HUB.subscribe()
    try:
        a = FakeAssistantService(reply({"plan my day": [text("Which time works?")]}))
        s, sink, _, _ = make(a, [f"{WAKE} plan my day"], clock)
        await s.run(Feeder(clock).utter().then(lambda: idle(s, clock)), sink, "c")
        got = []
        while not q.empty():
            got.append(q.get_nowait())
        assert [g["state"] for g in got][:3] == ["thinking", "speaking", "followup"]
        assert all(
            set(g) <= {"type", "state", "reason", "turns", "at", "followup_s"} for g in got
        )  # never any text
        assert HUB.snapshot()["state"] == got[-1]["state"]
    finally:
        HUB.unsubscribe(q)


async def test_sentence_pause_and_volume_apply_to_answers_not_fillers() -> None:
    clock = Clock()
    a = FakeAssistantService(reply(default="Hi."))
    s, sink, _, _ = make(a, ["hello"], clock, wake=None, conv=ConversationSettings(sentence_pause_ms=100))
    await s.run(Feeder(clock).utter().then(lambda: idle(s, clock)), sink, "c")
    plays = [c[2] for c in sink.calls if c[0] == "play"]
    assert plays == [len("Hi.") * 240 + 2400]


async def test_stop_in_an_idle_window_signs_off() -> None:
    clock = Clock()
    a = FakeAssistantService(reply({"plan my day": [text("Which time works?")]}))
    s, sink, spoken, events = make(a, [f"{WAKE} plan my day", "stop"], clock)
    await s.run(
        Feeder(clock).utter().then(lambda: idle(s, clock)).utter().then(lambda: idle(s, clock)), sink, "c"
    )
    assert len(a.calls) == 1 and spoken[-1] in phrases.SIGN_OFFS and states(events)[-1] == "ended"


@pytest.mark.parametrize(("caps", "taken"), [({"headphones": True}, True), ({}, False)])
async def test_a_command_said_over_the_answer_needs_no_wake_phrase(
    caps: dict[str, bool], taken: bool
) -> None:
    clock = Clock()
    long = "First point is the deck. Second point is the hiring plan."
    a = FakeAssistantService(reply({"brief me": [text(long)]}))
    s, sink, spoken, events = make(a, [f"{WAKE} brief me", "skip"], clock, caps=caps)

    async def over() -> None:
        await idle(s, clock, 0.0)
        tl = s.conversation.timeline
        assert tl.first_at is not None
        clock.t = tl.first_at + 0.2  # the user starts talking while the first sentence plays

    await s.run(Feeder(clock).utter().then(over).utter().then(lambda: idle(s, clock)), sink, "c")
    names = [e.get("name") for e in events if isinstance(e, dict) and e.get("type") == "local_command"]
    assert len(a.calls) == 1 and (names == ["skip"]) is taken


async def test_repeat_is_a_local_command_and_reopens_the_window() -> None:
    clock = Clock()
    a = FakeAssistantService(reply({"status": [text("All good.")]}))
    s, sink, spoken, events = make(a, [f"{WAKE} status", f"{WAKE} repeat that"], clock)
    await s.run(
        Feeder(clock).utter().then(lambda: idle(s, clock)).utter().then(lambda: idle(s, clock)), sink, "c"
    )
    assert len(a.calls) == 1 and spoken.count("All good.") == 2
    assert {"type": "local_command", "name": "repeat"} in events


async def test_the_segment_that_barged_in_is_taken_without_the_wake_phrase() -> None:
    clock = Clock()
    long = "First point is the deck. Second point is the hiring plan."
    a = FakeAssistantService(reply({"brief me": [text(long)]}))
    s, sink, spoken, events = make(a, [f"{WAKE} brief me", "skip"], clock, caps={"headphones": True})

    async def cut() -> None:
        await idle(s, clock, 0.0)
        tl = s.conversation.timeline
        assert tl.first_at is not None
        clock.t = tl.first_at + 0.4
        await s.barge_in()  # the daemon decided: the user is talking over us
        clock.t += 0.6  # its segment reaches the session after the cut (speech already stopped)

    await s.run(Feeder(clock).utter().then(cut).utter().then(lambda: idle(s, clock)), sink, "c")
    assert {"type": "local_command", "name": "skip"} in events and len(a.calls) == 1


class RecentCrisis(FakeAssistantService):
    """A crisis card was shown by typing: this voice session never spoke it."""

    def recent_crisis(self) -> bool:
        return True


class CannotSay(FakeAssistantService):
    def recent_crisis(self) -> bool:
        raise RuntimeError("database locked")


@pytest.mark.parametrize("service", [RecentCrisis, CannotSay])
@pytest.mark.parametrize("said", ["good night", "bye", "thanks, that's all"])
async def test_no_sign_off_after_a_typed_crisis_card(service: type[FakeAssistantService], said: str) -> None:
    clock = Clock()
    a = service(reply(default="Gentle check."))
    s, sink, spoken, _ = make(a, [f"{WAKE} {said}"], clock)
    await s.run(Feeder(clock).utter().then(lambda: idle(s, clock)), sink, "c")
    assert len(a.calls) == 1  # the agent answers it, with the gentle check
    assert not any(x in phrases.SIGN_OFFS for x in spoken)


async def test_stop_after_a_typed_crisis_card_closes_without_a_word() -> None:
    clock = Clock()
    a = RecentCrisis(reply({"plan my day": [text("Which time works?")]}))
    s, sink, spoken, events = make(a, [f"{WAKE} plan my day", "stop"], clock)
    await s.run(
        Feeder(clock).utter().then(lambda: idle(s, clock)).utter().then(lambda: idle(s, clock)), sink, "c"
    )
    assert len(a.calls) == 1 and states(events)[-1] == "ended"
    assert not any(x in phrases.SIGN_OFFS for x in spoken)
