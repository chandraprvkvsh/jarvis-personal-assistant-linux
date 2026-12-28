"""The conversation session and its follow-up window.

After an answer that invites a reply, the microphone stays open for `followup_s` once playback has ended, and an
utterance that STARTS inside that window is taken without the wake phrase, if it passes the echo and addressed-ness
guards. A window that passes with nothing said is an idle window; after `idle_windows` of them in a row the session ends
(silently, with the listening-ends cue). A closing ("thanks", "that's all", "bas") ends it at once with a short sign-off.

Never a confirmation: what the window accepts goes through the normal path, so approvals still need their strict spoken
form and health approvals stay physical-only.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from personal_assistant.voice.conversation.addressed import addressed
from personal_assistant.voice.conversation.settings import ConversationSettings

ONSET_GRACE_S = 0.35  # an utterance may start this much before the window (pre-roll audio, clock jitter)
MAX_FOLLOWUP_SEGMENT_S = 12.0  # a long unbroken segment in the window is background speech, not a reply
PLAYBACK_HOLD_S = 0.4  # the native half-duplex client keeps its mic shut this long after the last frame

KEEP_REASONS = 200  # the newest reasons kept; the voice daemon runs for weeks


@dataclass
class Decision:
    accepted: bool
    reason: str


@dataclass
class FollowupWindow:
    settings: ConversationSettings
    clock: Callable[[], float]
    active: bool = False  # a conversation session is running
    opened_at: float | None = None  # when the current window opens (playback end + hold)
    until: float | None = None
    idle: int = 0
    reason: str = ""
    turns: int = 0
    accepted: list[str] = field(default_factory=list)  # reasons, for the proof harness
    rejected: list[str] = field(default_factory=list)

    @property
    def enabled(self) -> bool:
        return self.settings.followup_s > 0

    def start_session(self) -> None:
        if not self.active:
            self.active, self.idle, self.turns = True, 0, 0
        self.turns += 1

    def open(self, playback_end: float, reason: str) -> bool:
        """Open the window once the reply has played (`playback_end`, session clock). False when follow-ups are off."""
        if not self.enabled:
            return False
        self.active = True
        self.reason = reason
        self.opened_at = playback_end + PLAYBACK_HOLD_S
        self.until = self.opened_at + self.settings.followup_s
        return True

    def is_open(self, at: float | None = None) -> bool:
        t = self.clock() if at is None else at
        return self.until is not None and self.opened_at is not None and t <= self.until

    def tick(self) -> str | None:
        """Call periodically. Returns 'reopened' when an idle window rolled into the next, 'ended' when the session
        ended for idleness, else None."""
        if self.until is None or self.clock() <= self.until:
            return None
        self.idle += 1
        if self.idle < self.settings.idle_windows:
            assert self.opened_at is not None
            self.opened_at = self.until
            self.until = self.until + self.settings.followup_s
            return "reopened"
        self.end()
        return "ended"

    def end(self) -> None:
        self.active = False
        self.opened_at = self.until = None
        self.idle = 0
        self.reason = ""

    def pause(self) -> None:
        """A turn is running (the user replied): the idle count restarts; the window reopens after the next answer."""
        self.idle = 0
        self.opened_at = self.until = None

    def judge(self, text: str, *, started_at: float, segment_s: float, echo_safe: bool) -> Decision:
        """May this wake-less utterance continue the session? `started_at`: when its audio began (session clock)."""
        if not self.enabled or self.opened_at is None or self.until is None:
            return self._no("closed")
        if not echo_safe:
            return self._no("echo_unsafe")  # a browser on open speakers: the mic may be hearing our own voice
        if started_at < self.opened_at - ONSET_GRACE_S:
            return self._no(
                "started_before_window"
            )  # speech already going when we stopped: background, not a reply
        if started_at > self.until:
            return self._no("after_window")
        if segment_s > MAX_FOLLOWUP_SEGMENT_S:
            return self._no("too_long")
        ok, why = addressed(text)
        if not ok:
            # one strike: something not addressed to us was heard in the window (TV, people talking); end the session so
            # the next background line cannot slip in. The wake phrase still works.
            self.end()
            return self._no(why)
        self._note(self.accepted, why)
        return Decision(True, why)

    def _no(self, why: str) -> Decision:
        self._note(self.rejected, why)
        return Decision(False, why)

    @staticmethod
    def _note(reasons: list[str], why: str) -> None:
        reasons.append(why)
        del reasons[:-KEEP_REASONS]
