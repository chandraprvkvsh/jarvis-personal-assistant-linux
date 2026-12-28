"""Per-source circuit breaker with exponential backoff, plus a transparent async proxy for adapters.

After `threshold` consecutive infrastructure failures the source is "open" for `base_s` seconds (doubling to `max_s` while
it keeps failing); calls during that time fail at once with a plain message instead of waiting for a timeout. One probe
call is let through when the window ends. Client errors (HTTP 4xx from the app) do not count.
"""

from __future__ import annotations

import asyncio
import inspect
import re
import time
from collections.abc import Callable
from typing import Any

import httpx

from personal_assistant.adapters.base import UNCLEAR, SourceUnavailable
from personal_assistant.adapters.sqlite_ro import Unavailable

SETTING_UNREADABLE = "could not read the focus-shield notify_via setting"
_CLIENT_ERR = re.compile(r"(returned|answered|unexpected status) 4\d\d")
# the app is up and answered: it refused this one input, or it is too old for it. Never an outage.
_REFUSED = re.compile(
    r"did not (accept|save|mark|snooze|record|acknowledge|stop|move)|^momentum (has no|answered but)|^that momentum task|"
    r"^this planner |instead of proposals",
    re.I,
)
NAMES = {"focus_shield": "focus-shield", "business_hub": "business-hub", "wellbeing": "project-wellbeing"}


# Adapter methods that change something. They have their own breaker so a slow write (the model-bound ones can take minutes)
# never silences reads, the ops board or the announcer, and they are never retried after an unclear outcome.
WRITE_METHODS = frozenset(
    {
        "add_task", "ask", "capture", "capture_note", "complete_task", "log_distraction", "log_interaction",
        "log_life", "mark_done", "proposal_decide", "quick_log", "snooze", "undo", "log_form", "log_symptom", "log_lab",
        "add_reminder", "add_repeating_reminder", "set_task_date", "set_task_priority", "ack", "pick_up", "reschedule",
        "stop_reminder", "move_reminder", "drop_tasks", "restore_tasks", "set_activity_minutes",
    }
)  # fmt: skip
# a question that timed out changed nothing (its connection is closed, which stops the work in the app), so
# "ask Wellbeing again" right after a timeout is sent, not refused for two minutes
REPEATABLE = frozenset({"ask"})
_AMBIGUOUS_S = 120.0  # an identical write is refused this long after one whose outcome is unknown


def _write_key(name: str, fn: Any, a: tuple[Any, ...], kw: dict[str, Any]) -> tuple[str, str | None]:
    """(what the write does, its idempotency key or None). The key is new for each action, so it is left out of the
    comparison: the same write asked for again under a new key is still a repeat."""
    try:
        bound = dict(inspect.signature(fn).bind(*a, **kw).arguments)
    except (TypeError, ValueError):  # the call itself will fail on these arguments
        return f"{name}:{a!r}:{sorted(kw.items())!r}", None
    idem = bound.pop("key", None)
    return f"{name}:{sorted(bound.items())!r}", None if idem is None else str(idem)


def _timed_out(exc: BaseException) -> bool:
    return isinstance(exc, TimeoutError | asyncio.TimeoutError | httpx.TimeoutException) or (
        isinstance(exc, SourceUnavailable) and ("did not answer in time" in str(exc) or UNCLEAR in str(exc))
    )


def counts_as_failure(exc: BaseException, *, write: bool = False) -> bool:
    """Does this error mean "the app is down"? A rejected token (401) is a setup problem, not an outage, and a write that
    timed out is slow, not down (the app may even have done it)."""
    if isinstance(exc, SourceUnavailable):
        if _CLIENT_ERR.search(str(exc)) or _REFUSED.search(str(exc)) or "token rejected" in str(exc):
            return False
        if SETTING_UNREADABLE in str(exc):  # the app answered; only one field of a page is not there
            return False
        return not (write and _timed_out(exc))
    if write and _timed_out(exc):
        return False
    return isinstance(exc, Unavailable | httpx.HTTPError | OSError | TimeoutError | asyncio.TimeoutError)


class CircuitBreaker:
    def __init__(
        self,
        name: str,
        *,
        threshold: int = 3,
        base_s: float = 15.0,
        max_s: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
        burst_s: float = 1.0,
    ) -> None:
        self.burst_s = burst_s
        self._last_failure = -1e9
        self.name, self.threshold, self.base_s, self.max_s, self.clock = name, threshold, base_s, max_s, clock
        self.failures = 0
        self.open_until = 0.0
        self.opens = 0  # consecutive times the breaker opened without a success in between
        self._probing = False
        self.write: CircuitBreaker | None = None  # the paired WRITE breaker, set by Guarded

    @property
    def label(self) -> str:
        return NAMES.get(self.name, self.name)

    def state(self) -> str:
        if self.open_until and self.clock() < self.open_until:
            return "open"
        return "half_open" if self.open_until else "closed"

    def before(self) -> None:
        """Raise SourceUnavailable when the call must not go out."""
        st = self.state()
        if st == "open":
            raise SourceUnavailable(f"{self.label} is not reachable right now")
        if st == "half_open":
            if self._probing:
                raise SourceUnavailable(f"{self.label} is not reachable right now")
            self._probing = True

    def success(self) -> None:
        self.failures = self.opens = 0
        self.open_until = 0.0
        self._probing = False

    def failure(self) -> None:
        was_probe = self._probing
        self._probing = False
        now = self.clock()
        if not was_probe and now - self._last_failure < self.burst_s:
            return  # one tool call can hit the same app several times: that is one failure, not three
        self._last_failure = now
        self.failures += 1
        if was_probe or self.failures >= self.threshold:
            self.opens += 1
            self.open_until = self.clock() + min(self.max_s, self.base_s * 2 ** (self.opens - 1))

    def snapshot(self) -> dict[str, Any]:
        st = self.state()
        w = {"write": self.write.snapshot()} if self.write is not None and self.write is not self else {}
        return {
            **w,
            "state": st,
            "failures": self.failures,
            "retry_in_s": max(0, int(self.open_until - self.clock())) if st == "open" else 0,
        }


class Guarded:
    """Wraps an adapter: coroutine methods go through a READ or a WRITE breaker, everything else passes straight through."""

    def __init__(
        self, inner: Any, breaker: CircuitBreaker, write_breaker: CircuitBreaker | None = None
    ) -> None:
        self._inner = inner
        self.breaker = breaker  # reads
        self.write_breaker = write_breaker or CircuitBreaker(
            breaker.name, clock=breaker.clock, burst_s=breaker.burst_s
        )
        breaker.write = self.write_breaker
        # what the write does -> (when it ended without a known outcome, the idempotency key it was sent with)
        self._unclear: dict[str, tuple[float, str | None]] = {}

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._inner, name)
        if not inspect.iscoroutinefunction(attr):
            return attr
        write = name in WRITE_METHODS
        breaker = self.write_breaker if write else self.breaker

        async def call(*a: Any, **kw: Any) -> Any:
            key, idem = "", None
            if write:
                key, idem = _write_key(name, attr, a, kw)
                since, sent_as = self._unclear.get(key, (None, None))
                # the app answers a repeated idempotency key without a second write
                same = idem is not None and idem == sent_as
                if since is not None and not same and breaker.clock() - since < _AMBIGUOUS_S:
                    # never repeat a write whose outcome is unknown: the first one may have gone through
                    raise SourceUnavailable(
                        f"{breaker.label} did not confirm that earlier request; check {breaker.label} before asking again"
                    )
            breaker.before()
            try:
                res = await attr(*a, **kw)
            except BaseException as exc:
                if counts_as_failure(exc, write=write):
                    breaker.failure()
                else:
                    breaker._probing = False
                if write and name not in REPEATABLE and _timed_out(exc) and "caller budget" not in str(exc):
                    # (a caller's own budget ran out: the request was closed on purpose, so asking again is fine)
                    self._unclear[key] = (breaker.clock(), idem)
                raise
            breaker.success()
            if write:
                self._unclear.pop(key, None)
            return res

        return call


def guard(inner: Any, name: str, **kw: Any) -> Guarded:
    return Guarded(inner, CircuitBreaker(name, **kw), CircuitBreaker(name, **kw))
