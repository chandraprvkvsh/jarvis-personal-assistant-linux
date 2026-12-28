"""Listening state for the native daemon: one phase a UI, a tray or `pa voice status` can show, plus optional soft
cue tones on phase changes (off by default, always silent in quiet hours).

Phases: idle, listening, thinking, speaking, paused-by-budget, muted, error. The daemon's older fine-grained `state`
(wake_paused, heat_paused, yielded, disconnected ...) stays in the status reply as `state`; `phase` is the stable
summary and `phase_reason` says why when it is not obvious.
"""

from __future__ import annotations

import datetime as dt
import re
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from personal_assistant.voice.native import earcons

PHASES = ("idle", "listening", "thinking", "speaking", "paused-by-budget", "muted", "error")
CUE_MODES = ("off", "soft")
DEFAULT_QUIET_HOURS = "22:00-07:00"
ACK_SUPPRESS_S = 8.0  # a wake ack covers the thinking cue of the same turn
_HHMM = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")


def parse_quiet_hours(raw: str | None) -> tuple[int, int] | None:
    """'22:00-07:00' -> (1320, 420) minutes after midnight; 'off', '' or None -> None. ValueError when malformed."""
    if raw is None:
        return None
    text = raw.strip().lower()
    if text in ("", "off", "none"):
        return None
    parts = text.split("-")
    if len(parts) != 2:
        raise ValueError("quiet hours look like 22:00-07:00, or off")
    out: list[int] = []
    for p in parts:
        m = _HHMM.match(p.strip())
        if not m:
            raise ValueError("quiet hours look like 22:00-07:00, or off")
        out.append(int(m.group(1)) * 60 + int(m.group(2)))
    if out[0] == out[1]:
        raise ValueError("quiet hours need a start and an end that differ")
    return out[0], out[1]


def in_quiet_hours(window: tuple[int, int] | None, now: dt.datetime) -> bool:
    if window is None:
        return False
    m = now.hour * 60 + now.minute
    start, end = window
    return start <= m < end if start < end else (m >= start or m < end)


def cue_for(old: str, new: str) -> np.ndarray | None:
    """The soft tone for a phase change, or None. Only changes worth hearing get one."""
    if new == "thinking" and old in ("listening", "idle"):
        return earcons.wake_ack()
    if new == "paused-by-budget":
        return earcons.paused()
    if new == "error":
        return earcons.error_tone()
    if new == "listening" and old in ("paused-by-budget", "error"):
        return earcons.resumed()
    return None


@dataclass
class CueSettings:
    mode: str = "off"  # off | soft
    quiet_hours: tuple[int, int] | None = (22 * 60, 7 * 60)


class PhaseTracker:
    """Remembers the last phase and plays a cue (through `play`) when it changes, unless cues are off or it is quiet
    hours. `local_now` gives the local wall time (quiet hours only)."""

    def __init__(
        self,
        play: Callable[[np.ndarray], None],
        settings: CueSettings | None = None,
        local_now: Callable[[], dt.datetime] = dt.datetime.now,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.play = play
        self.settings = settings or CueSettings()
        self.local_now = local_now
        self.phase = "idle"
        self.reason = ""
        self.changes = 0
        self._clock = clock
        self.since = clock() if clock is not None else 0.0
        self._ack_at: float | None = None

    def quiet(self) -> bool:
        return in_quiet_hours(self.settings.quiet_hours, self.local_now())

    def wake_accepted(self) -> None:
        """The acoustic engine heard the wake phrase: the soft ack now, and not again for the 'thinking' change that
        follows within a few seconds."""
        self._ack_at = self._clock() if self._clock is not None else time.monotonic()
        if self.settings.mode == "soft" and not self.quiet():
            self.play(earcons.wake_ack())

    def _acked_recently(self) -> bool:
        at = self._ack_at
        now = self._clock() if self._clock is not None else time.monotonic()
        return at is not None and now - at < ACK_SUPPRESS_S

    def update(self, phase: str, reason: str = "") -> bool:
        """Record the current phase; True when it changed."""
        if phase == self.phase:
            self.reason = reason
            return False
        old, self.phase, self.reason = self.phase, phase, reason
        self.changes += 1
        if self._clock is not None:
            self.since = self._clock()
        if self.settings.mode == "soft" and not self.quiet():
            tone = cue_for(old, phase)
            if tone is not None and phase == "thinking" and self._acked_recently():
                tone = None  # the wake ack already played for this turn
            if tone is not None:
                self.play(tone)
        return True
