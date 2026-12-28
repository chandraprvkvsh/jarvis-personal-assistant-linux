"""Small in-memory rate limits. No dependency, no background task, bounded tables.

`LoginLimiter`: wrong login tokens per caller. LOGIN_MAX_FAILS wrong tokens inside LOGIN_WINDOW_S lock that caller out
for LOGIN_LOCKOUT_S, doubling on every repeat up to LOGIN_LOCKOUT_MAX_S; a good login clears it. The caller key is
the request's Origin when it has one, "direct" for a navigation of the user's own (`pa open`, curl) and "cross-site"
for a browser request from another page with no Origin (see security/auth.py for what each may still do).

`WriteCap`: a ceiling on the user's low-risk writes (tasks, notes, logs, memories: everything that runs without an
approval card). WRITE_CAP_PER_MIN a minute is far above what a person types or says; it stops a runaway page, script or
model loop from filling the Planner. Reads, the crisis card, approvals and the kill switch are never counted.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Any

__all__ = [
    "LoginLimiter",
    "WriteCap",
    "LOGIN_MAX_FAILS",
    "LOGIN_GLOBAL_MAX_FAILS",
    "LOGIN_WINDOW_S",
    "LOGIN_LOCKOUT_S",
    "LOGIN_LOCKOUT_MAX_S",
    "WRITE_CAP_PER_MIN",
    "MAX_KEYS",
    "WRITE_CAP_TEXT",
    "cap_for",
]

LOGIN_MAX_FAILS = 10
LOGIN_GLOBAL_MAX_FAILS = (
    30  # all callers together (a local process can rotate its Origin): see LoginLimiter.flood
)
LOGIN_WINDOW_S = 60.0
LOGIN_LOCKOUT_S = 60
LOGIN_LOCKOUT_MAX_S = 900
MAX_KEYS = 256  # callers remembered; the oldest is dropped first
WRITE_CAP_PER_MIN = 120
WRITE_WINDOW_S = 60.0
WRITE_CAP_TEXT = (
    "Paused: too many changes in the last minute (the limit is {limit}). Try again in {wait} seconds."
)


class LoginLimiter:
    def __init__(self, max_fails: int = LOGIN_MAX_FAILS, window_s: float = LOGIN_WINDOW_S) -> None:
        self.max_fails, self.window_s = max_fails, window_s
        self._fails: dict[str, deque[float]] = {}
        self._until: dict[str, float] = {}
        self._strikes: dict[str, int] = {}
        self._all: deque[float] = deque(maxlen=LOGIN_GLOBAL_MAX_FAILS)

    def _trim(self) -> None:
        for table in (self._fails, self._until, self._strikes):
            while len(table) > MAX_KEYS:
                table.pop(next(iter(table)))

    def blocked(self, key: str, now: float | None = None) -> int:
        """Whole seconds this caller still has to wait (0 = not locked out)."""
        t = time.time() if now is None else now
        left = self._until.get(key, 0.0) - t
        return max(1, int(left + 0.999)) if left > 0 else 0

    def failed(self, key: str, now: float | None = None) -> int:
        """Count one wrong token. Returns the lockout it started in seconds (0 = none yet)."""
        t = time.time() if now is None else now
        q = self._fails.setdefault(key, deque(maxlen=self.max_fails))
        q.append(t)
        self._all.append(t)
        self._trim()
        if len(q) >= self.max_fails and t - q[0] <= self.window_s:
            n = self._strikes.get(key, 0)
            lock = min(LOGIN_LOCKOUT_S * (2**n), LOGIN_LOCKOUT_MAX_S)
            self._strikes[key] = min(n + 1, 16)
            self._until[key] = t + lock
            q.clear()
            self._trim()
            return int(lock)
        return 0

    def flood(self, now: float | None = None) -> int:
        """Seconds left while ALL callers together are over LOGIN_GLOBAL_MAX_FAILS wrong tokens a minute (0 = fine).
        The caller refuses only WRONG tokens during it, so this can slow guessing but never lock the user out."""
        t = time.time() if now is None else now
        while self._all and t - self._all[0] >= self.window_s:
            self._all.popleft()
        if len(self._all) >= LOGIN_GLOBAL_MAX_FAILS:
            return max(1, int(self.window_s - (t - self._all[0]) + 0.999))
        return 0

    def succeeded(self, key: str) -> None:
        self._fails.pop(key, None)
        self._until.pop(key, None)
        self._strikes.pop(key, None)


class WriteCap:
    def __init__(self, limit: int = WRITE_CAP_PER_MIN, window_s: float = WRITE_WINDOW_S) -> None:
        self.limit, self.window_s = limit, window_s
        self._times: deque[float] = deque()

    def allow(self, now: float | None = None) -> int:
        """0 and the write is counted, or the whole seconds to wait (nothing counted)."""
        t = time.monotonic() if now is None else now
        while self._times and t - self._times[0] >= self.window_s:
            self._times.popleft()
        if len(self._times) >= max(1, self.limit):
            return max(1, int(self.window_s - (t - self._times[0]) + 0.999))
        self._times.append(t)
        return 0

    def text(self, wait: int) -> str:
        return WRITE_CAP_TEXT.format(limit=self.limit, wait=wait)


def cap_for(app_state: Any) -> WriteCap:
    """The one WriteCap of this app: the assistant's (shared with the chat path), else one kept on the app state."""
    assistant = getattr(getattr(app_state, "runtime", None), "assistant", None)
    cap = getattr(assistant, "write_cap", None)
    if isinstance(cap, WriteCap):
        return cap
    cap = getattr(app_state, "write_cap", None)
    if not isinstance(cap, WriteCap):
        cap = WriteCap()
        app_state.write_cap = cap
    return cap
