"""Mic and speech arbitration with the user's other voice tools (Vocalinux, Jarvis Computer Use Agent).

Mic: when another tool has a live capture stream (found with `pw-dump`), the hands-free wake listener yields: it stops
listening and the daemon says so once, by notification (speaking while the other tool listens is the very thing to avoid).
Push-to-talk stays available unless a `dictation_probe` reports an active dictation session: presence of a stream is
NOT such a signal for Vocalinux, which holds its stream open while idle (observed), so by default only wake listening
yields.

Speech: nothing is spoken while another process is playing speech, or while another process holds the speech lock
`$XDG_RUNTIME_DIR/personal-assistant/speech.lock` (flock). Other tools may honour the lock: take `flock -x` on it
while speaking. Unknown (pw-dump unreadable) fails closed: announcements are queued.
"""

from __future__ import annotations

import fcntl
import os
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from personal_assistant.coexist import streams as st
from personal_assistant.coexist.config import CoexistConfig
from personal_assistant.coexist.runner import Runner, default_runner

MAX_QUEUE = 20
MAX_QUEUE_AGE_S = 600.0


def lock_path() -> Path:
    base = os.environ.get("XDG_RUNTIME_DIR") or f"/tmp/pa-runtime-{os.getuid()}"
    return Path(base) / "personal-assistant" / "speech.lock"


class SpeechLock:
    """flock on a small file. Held while we speak; `held_by_other()` is true when a different process holds it."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or lock_path()
        self._fd: int | None = None

    def _open(self) -> int:
        self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        return os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)

    @property
    def held(self) -> bool:
        return self._fd is not None

    def try_acquire(self) -> bool:
        if self._fd is not None:
            return True
        try:
            fd = self._open()
        except OSError:
            return False  # cannot tell: callers treat that as "not acquired"
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return False
        self._fd = fd
        return True

    def release(self) -> None:
        if self._fd is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = None

    def held_by_other(self) -> bool | None:
        """True when another process holds the lock, False when free, None when it cannot be tested."""
        if self._fd is not None:
            return False
        if not self.try_acquire():
            try:
                self._open()  # distinguishes "busy" from "cannot even open the file"
            except OSError:
                return None
            return True
        self.release()
        return False


@dataclass
class ArbiterState:
    mic_yield: bool = False
    yielded_to: list[str] = field(default_factory=list)
    other_speech: bool | None = False  # None = unknown (fail closed)
    speakers: list[str] = field(default_factory=list)
    unknown: bool = False  # pw-dump unavailable
    capture_clients: list[str] = field(default_factory=list)  # every matched capture stream, running or not


class Arbiter:
    def __init__(
        self,
        cfg: CoexistConfig | None = None,
        *,
        run: Runner = default_runner,
        proc_root: Path | str = "/proc",
        own_pid: int | None = None,
        lock: SpeechLock | None = None,
        dictation_probe: Callable[[], bool | None] | None = None,
    ) -> None:
        self.cfg = cfg or CoexistConfig()
        self._run, self._proc, self._pid = run, proc_root, own_pid
        self.lock = lock or SpeechLock()
        self._dictation = dictation_probe
        self.state = ArbiterState()

    def refresh(self) -> ArbiterState:
        """One probe (blocking: run it in a thread). Fails closed for speech, open for the mic: an unreadable
        `pw-dump` cannot prove another tool is listening, so the wake listener is not silenced by a guess."""
        cfg = self.cfg
        snap = st.snapshot(self._run, self._proc)
        s = ArbiterState()
        lock_other = self.lock.held_by_other()
        if snap is None:
            s.unknown = True
            s.other_speech = None
        else:
            caps = st.matching((x for x in snap if x.direction == "capture"), cfg.yield_to, self._pid)
            s.capture_clients = sorted({p for p, _ in caps})
            idle_ok = [a for a in cfg.always_open]
            live = [(p, x) for p, x in caps if x.running and not any(a in x.haystack for a in idle_ok)]
            s.yielded_to = sorted({p for p, _ in live})
            s.mic_yield = bool(live) and cfg.enabled
            play = st.matching(
                (x for x in snap if x.direction == "playback" and x.running), cfg.speech_patterns, self._pid
            )
            s.speakers = sorted({p for p, _ in play})
            s.other_speech = bool(play)
        if lock_other is None:
            s.other_speech = None if not s.other_speech else True
        elif lock_other:
            s.other_speech = True
            s.speakers = [*s.speakers, "speech.lock"]
        self.state = s
        return s

    def dictating(self) -> bool:
        """An active dictation session in another tool (only when a probe exists; presence of a stream is not one)."""
        if self._dictation is None:
            return False
        try:
            return bool(self._dictation())
        except Exception:
            return False

    def other_speech(self) -> bool | None:
        return self.state.other_speech


class SpeechGate:
    """Say things one at a time, only when nobody else is speaking; otherwise queue (oldest dropped past a cap).

    `speak(text)` starts speech and may return an object with `.wait()` (a Popen): the lock is held until it ends,
    else for an estimate of the spoken length."""

    def __init__(
        self,
        arbiter: Arbiter,
        speak: Callable[[str], Any],
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.arbiter, self._speak, self._clock, self._sleep = arbiter, speak, clock, sleep
        self.queue: deque[tuple[float, str]] = deque()

    def say(self, text: str) -> str:
        """'spoke' or 'queued'."""
        if self.queue or not self._clear():
            self._enqueue(text)
            return "queued"
        return "spoke" if self._deliver(text) else "queued"

    def _clear(self) -> bool:
        self.arbiter.refresh()
        return self.arbiter.other_speech() is False

    def _enqueue(self, text: str) -> None:
        self.queue.append((self._clock(), text))
        while len(self.queue) > MAX_QUEUE:
            self.queue.popleft()

    def _deliver(self, text: str) -> bool:
        if not self.arbiter.lock.try_acquire():
            self._enqueue(text)
            return False
        try:
            proc = self._speak(text)
            wait = getattr(proc, "wait", None)
            if callable(wait):
                wait(timeout=60)
            else:
                self._sleep(0.4 + 0.4 * len(text.split()))
        finally:
            self.arbiter.lock.release()
        return True

    def pump(self) -> int:
        """Speak queued items while the room is quiet. Returns how many were spoken."""
        spoken = 0
        now = self._clock()
        while self.queue and now - self.queue[0][0] > MAX_QUEUE_AGE_S:
            self.queue.popleft()
        for _ in range(len(self.queue)):
            if not self.queue or not self._clear():
                break
            _, text = self.queue.popleft()
            spoken += int(self._deliver(text))
        return spoken
