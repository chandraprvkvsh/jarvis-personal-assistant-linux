"""Conversation: the per-connection state the voice session consults.

The session calls it at fixed points: before the wake-phrase rule (may a wake-less utterance continue the session?),
before the model (is this a local command or a closing?), while speaking (timeline, for "you were saying?"), and after
the answer (open the follow-up window, "Anything else?"). It never calls the model and never approves anything.
"""

from __future__ import annotations

import contextlib
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from personal_assistant.agent import small_turns
from personal_assistant.voice.conversation import commands, phrases
from personal_assistant.voice.conversation.events import HUB, state_event
from personal_assistant.voice.conversation.followup import Decision, FollowupWindow
from personal_assistant.voice.conversation.settings import ConversationSettings

Emit = Callable[[Any], Awaitable[None]]


@dataclass
class Spoken:
    text: str
    start: float  # offset from the first audio of the answer, seconds
    seconds: float


@dataclass
class Timeline:
    """What the last answer put on the wire, in playback order (fillers excluded), and when its first audio went out."""

    first_at: float | None = None
    items: list[Spoken] = field(default_factory=list)
    _cursor: float = 0.0

    def add(self, text: str, seconds: float, now: float, *, filler: bool = False) -> None:
        if self.first_at is None:
            self.first_at = now
            self._cursor = 0.0
        # synthesis slower than playback leaves a gap: this sentence starts when it goes out, not when the last one ends
        self._cursor = max(self._cursor, now - self.first_at)
        if not filler:
            self.items.append(Spoken(text, self._cursor, seconds))
        self._cursor += seconds

    @property
    def end(self) -> float | None:
        return None if self.first_at is None else self.first_at + self._cursor

    def truncate(self, at: float) -> None:
        """The answer was cut at `at`: nothing plays after it."""
        if self.first_at is not None and at < self.first_at + self._cursor:
            self._cursor = max(0.0, at - self.first_at)

    def remaining(self, at: float) -> list[str]:
        """Sentences not finished by `at` (the one being spoken first)."""
        if self.first_at is None:
            return []
        played = at - self.first_at
        return [s.text for s in self.items if s.start + s.seconds > played + 0.05]


@dataclass
class LocalAction:
    """What the session should do for a local command: say `say` (trusted fixed text or remembered sentences)."""

    name: str
    say: list[str]
    end_session: bool = False


class Conversation:
    def __init__(
        self,
        settings: ConversationSettings | None = None,
        *,
        clock: Callable[[], float],
        emit: Emit | None = None,
    ) -> None:
        # no settings: a plain session as before (no window, no extra lines, no state events, no local commands)
        self.enabled = settings is not None
        self.settings = settings or ConversationSettings(
            followup_s=0.0, anything_else="never", sentence_pause_ms=0
        )
        self._clock = clock
        self._emit = emit
        self.window = FollowupWindow(self.settings, clock)
        self.acks = phrases.Rotator(
            phrases.ACK_POOL, order=(0, 2, 1, 4, 3)
        )  # "One moment." first, then varied
        self.signoffs = phrases.Rotator(phrases.SIGN_OFFS)
        self.volume = self.settings.volume
        self.speed_delta = 0.0
        self.max_sentences: int | None = None  # "shorter" lowers it for the rest of the connection
        self.not_caught = 0
        self.interrupted: list[str] = []
        self.timeline = Timeline()
        self.last_answer: list[str] = []
        self.asked_anything_else = False
        self.state = "idle"

    # ------------------------------------------------------------------ state events
    async def set_state(self, state: str, reason: str = "") -> None:
        if state == self.state and state != "followup":
            return
        self.state = state
        if not self.enabled:
            return
        ev = state_event(
            state,
            reason=reason,
            followup_s=self.settings.followup_s if state == "followup" else None,
            turns=self.window.turns,
        )
        HUB.publish(ev)
        if self._emit is not None:
            with contextlib.suppress(Exception):
                await self._emit(ev)

    # ------------------------------------------------------------------ C1 follow-up
    def wakeless(self, text: str, *, started_at: float, segment_s: float, echo_safe: bool) -> Decision:
        return self.window.judge(text, started_at=started_at, segment_s=segment_s, echo_safe=echo_safe)

    def turn_started(self) -> None:
        self.window.start_session()
        self.window.pause()

    def after_answer(self, spoken: Sequence[str], *, approval: bool, changed: bool) -> list[str]:
        """Extra trusted lines to say at the end of the answer ("Anything else?"). Call before the answer finishes."""
        policy = self.settings.anything_else
        if approval or not self.window.enabled or phrases.invites_reply(spoken):
            return []
        if policy == "always" or (policy == "after_actions" and changed and not self.asked_anything_else):
            self.asked_anything_else = True
            return [phrases.ANYTHING_ELSE]
        return []

    def should_open(self, spoken: Sequence[str], *, approval: bool, proactive: bool = False) -> bool:
        return proactive or phrases.invites_reply(spoken, approval=approval)

    async def open_after(self, playback_end: float, reason: str) -> bool:
        if not self.window.open(playback_end, reason):
            return False
        await self.set_state("followup", reason)
        return True

    async def tick(self) -> str | None:
        r = self.window.tick()
        if r == "ended":
            await self.set_state("ended", "idle")
            self.asked_anything_else = False
        return r

    async def end(self, reason: str) -> None:
        self.window.end()
        self.asked_anything_else = False
        await self.set_state("ended", reason)

    # ------------------------------------------------------------------ C3 local commands
    def local(self, text: str, *, base_speed: float, speaking: bool) -> LocalAction | None:
        """A local command or a closing, answered without the model. `speaking`: an answer is playing or was just cut."""
        if not self.enabled:
            return None
        if phrases.is_closing(text) and not (speaking and commands.parse(text) is not None):
            # a spoken good night is answered with good night, not the general sign-off
            night = small_turns.reply(text) == small_turns.GOOD_NIGHT
            return LocalAction(
                "closing", [small_turns.GOOD_NIGHT if night else self.signoffs.next()], end_session=True
            )
        cmd = commands.parse(text)
        if cmd is None:
            return None
        n = cmd.name
        if n in ("stop", "wait"):
            return LocalAction(n, [])  # silence is the answer; what was left is remembered
        if n == "repeat":
            return LocalAction(n, list(self.last_answer) or ["I haven't said anything yet."])
        if n == "show_screen" and self.last_answer:
            return LocalAction("show", ["Opening it."])
        if n in ("show", "show_screen"):
            if not any("on screen" in x.lower() for x in self.last_answer):
                return None  # nothing was left out: "show me" is a request like any other
            return LocalAction(n, ["Opening it."])
        if n == "resume":
            rest, self.interrupted = self.interrupted, []
            return LocalAction(n, rest or [phrases.NOTHING_INTERRUPTED])
        if n == "skip":
            rest = self.interrupted[1:]
            self.interrupted = []
            return LocalAction(n, rest or [phrases.SKIPPED])
        if n == "shorter":
            self.max_sentences = 1
            first = self.last_answer[:1]
            return LocalAction(n, first or ["Okay, I'll keep it short."])
        if n in ("louder", "quieter"):
            new = commands.step_volume(self.volume, n)
            msg = commands.LIMIT[n] if new == self.volume else commands.CONFIRM[n]
            self.volume = new
            return LocalAction(n, [msg])
        if n in ("faster", "slower"):
            cur = base_speed + self.speed_delta
            new = commands.step_speed(cur, n)
            msg = commands.LIMIT[n] if abs(new - cur) < 1e-6 else commands.CONFIRM[n]
            self.speed_delta = round(new - base_speed, 2)
            return LocalAction(n, [msg])
        return None

    def speed(self, base: float) -> float:
        return (
            round(min(commands.SPEED_MAX, max(commands.SPEED_MIN, base + self.speed_delta)), 2)
            if self.speed_delta
            else base
        )

    def remember_cut(self, at: float) -> None:
        rest = self.timeline.remaining(at)
        if rest:
            self.interrupted = rest
        self.timeline.truncate(at)

    def new_timeline(self) -> Timeline:
        self.timeline = Timeline()
        return self.timeline

    # ------------------------------------------------------------------ C6 "I didn't catch that"
    def missed(self) -> str:
        self.not_caught += 1
        return (
            phrases.NOT_CAUGHT if self.not_caught <= self.settings.max_not_caught else phrases.NOT_CAUGHT_TYPE
        )

    def understood(self) -> None:
        self.not_caught = 0
