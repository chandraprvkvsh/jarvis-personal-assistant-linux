"""Slow tool protocol: what the user hears and sees while a tool call takes many seconds.

A call that is expected to take more than about 3 s (Project Wellbeing, a web search) is run through `guard`:

- at once (after ACK_GRACE_S, so an instant refusal, approval card or "not running" line gets no acknowledgement) one
  `Thinking(phase="slow", note=...)` with a fixed, natural line: "Let me think about that with Wellbeing: one moment.";
- ONE more line, `Thinking(phase="still", note=...)`, if nothing has come back STILL_AFTER_S later. Nothing else: no
  chatter;
- the call runs in its own task. `Assistant.cancel(turn_id)` (the Stop button) and "never mind" in the same conversation
  (`stop_request`) cancel that task, which closes the HTTP request; the turn then ends with a `cancelled` error event;
- other turns are never blocked: the guarded call holds no lock, so a reminder or a task command sent meanwhile runs and
  finishes on its own.

Both lines are fixed copy. No part of the user's words or of an app's answer travels in them, so they are safe to speak
before any output gate has run. The crisis gate is unaffected: it ends the turn before any tool is reached.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
from collections.abc import AsyncIterator
from typing import Any, Literal
from uuid import UUID

from personal_assistant.agent.policy import decide
from personal_assistant.contracts.events import (
    ApprovalRequired,
    ChatEvent,
    Crisis,
    ErrorEvent,
    TextDelta,
    Thinking,
    TurnDone,
)
from personal_assistant.contracts.tools import RiskTier, ToolSpec

SLOW_AFTER_S = 3.0  # a tool call expected to take longer than this is announced
ACK_GRACE_S = 0.4  # the acknowledgement waits this long, so an answer that is already there is not announced
STILL_AFTER_S = 15.0  # then exactly one "still with you" line
ACK_AFTER_S = 0.8  # a typed turn still waiting on the model after this long says THINKING_ACK
THINKING_ACK = "Let me think about that: one moment."

WEB_SEARCH = "web.search"
WEB_RESEARCH = "web.research"
ACKS: dict[str, str] = {
    "wellbeing.ask": "Let me think about that with Wellbeing: one moment.",
    "wellbeing.research": "Let me look into that with Wellbeing: one moment.",
    WEB_SEARCH: "Let me search the web for that: one moment.",
    WEB_RESEARCH: "I'm researching that now. It can take up to two minutes, and you can carry on meanwhile.",
}
STILLS: dict[str, str] = {
    "wellbeing.ask": "Still with you: Wellbeing is working on it.",
    "wellbeing.research": "Still with you: Wellbeing is still researching.",
    WEB_SEARCH: "Still with you: still searching.",
    WEB_RESEARCH: "Still with you: reading and comparing pages.",
}
_STILL_FOR = {ACKS[k]: STILLS[k] for k in ACKS}
STILL_DEFAULT = "Still with you: it is taking a little longer."
STOPPED = "Okay, I stopped that."
CANCELLED_MESSAGE = "Stopped."

_STOP = re.compile(
    r"^(?:(?:oh|actually|no|nah|okay|ok|sorry|wait|hey)\s+){0,3}"
    r"(?:never ?mind|forget (?:it|that|about it|about that)|cancel(?: (?:it|that|this|the question|the search))?"
    r"|(?:stop|cancel) (?:the |your |that )?(?:research(?:ing)?|search)|stop(?: (?:it|that|this|asking|searching))?|drop (?:it|that)|scratch that|don'?t bother|leave it)"
    r"(?: (?:please|thanks|thank you))?$"
)


def expected(tool: str | None) -> bool:
    """True for a tool whose call is expected to take more than SLOW_AFTER_S."""
    return tool in ACKS


def thinking_ack(turn_id: UUID) -> Thinking:
    """The one fixed line of a slow model turn (typed only: a voice session hands "slow" turns to SlowTurns)."""
    return Thinking(turn_id=turn_id, elapsed_s=0.0, phase="slow", note=THINKING_ACK)


def ack(turn_id: UUID, tool: str) -> Thinking:
    return Thinking(turn_id=turn_id, elapsed_s=0.0, phase="slow", note=ACKS[tool])


def runs_now(a: Any, spec: ToolSpec, tainted: bool, origin: str = "router") -> bool:
    """Will this slow tool really be called in this turn (not refused, no approval card first)? Only then is the
    acknowledgement honest."""
    if not expected(spec.name):
        return False
    s = a.settings.get_sync()
    d = decide(spec, kill_switch=s.kill_switch, sources=s.sources, tainted=tainted, origin=origin)
    return not d.refused and d.tier == RiskTier.READ


def is_stop(text: str) -> bool:
    """ "never mind", "cancel that", "stop": the whole utterance, nothing else in it."""
    t = " ".join(re.sub(r"[^\w\s']", " ", (text or "").lower()).split())
    return bool(t) and len(t) <= 60 and _STOP.match(t) is not None


def _runs(a: Any) -> dict[UUID, tuple[str, asyncio.Task[Any]]]:
    runs = getattr(a, "_slow_runs", None)
    if runs is None:
        runs = a._slow_runs = {}
    out: dict[UUID, tuple[str, asyncio.Task[Any]]] = runs
    return out


def active(a: Any, cid: str | None = None) -> list[UUID]:
    """Turn ids of the slow calls running now (in one conversation, or all)."""
    return [t for t, (c, task) in _runs(a).items() if (cid is None or c == cid) and not task.done()]


def cancel(a: Any, turn_id: UUID) -> bool:
    """Cancel one slow call (the Stop button). The HTTP request is closed with the task."""
    run = _runs(a).get(turn_id)
    if run is None or run[1].done():
        return False
    run[1].cancel()
    return True


def stop_request(a: Any, cid: str, text: str) -> str | None:
    """ "never mind" while a slow call of this conversation runs: cancel it, and return the fixed reply. None when the
    words are not a stop request or nothing slow is running (the turn then goes on as usual)."""
    if not is_stop(text):
        return None
    hit = [t for t in active(a, cid) if cancel(a, t)]
    return STOPPED if hit else None


_END = object()
_CANCELLED = object()
_ENDS_ACK = (TextDelta, TurnDone, ErrorEvent, ApprovalRequired, Crisis)


async def guard(
    a: Any,
    turn_id: UUID,
    cid: str,
    events: AsyncIterator[ChatEvent],
    *,
    grace_s: float | None = None,
    still_s: float | None = None,
    fast_phase: Literal["advice"] | None = None,
) -> AsyncIterator[ChatEvent]:
    """Pass a turn's events through, with the slow tool protocol applied (module docstring). `events` runs in its own
    task, so Stop and "never mind" can end it while it waits on a tool. `fast_phase`: the Thinking phase to send in place
    of an acknowledgement that the answer overtook (web search keeps its "advice" speak plan for an instant answer)."""
    grace = ACK_GRACE_S if grace_s is None else grace_s
    still = STILL_AFTER_S if still_s is None else still_s
    loop = asyncio.get_running_loop()
    # Until a slow call is announced the events pass straight through, in the caller's own task: a turn that never
    # reaches a slow tool is not changed in any way (no extra task, no extra suspension point).
    source = events.__aiter__()
    held: Thinking | None = None  # the acknowledgement, waiting out the grace period
    async for first in source:
        if isinstance(first, Thinking) and first.phase == "slow":
            held = first
            break
        yield first
    if held is None:
        return
    held_at = loop.time()
    queue: asyncio.Queue[Any] = asyncio.Queue()

    async def pump() -> None:
        try:
            async for ev in source:
                queue.put_nowait(ev)
            queue.put_nowait(_END)
        except asyncio.CancelledError:
            queue.put_nowait(_CANCELLED)
        except Exception as exc:  # noqa: BLE001 - re-raised in the consumer, exactly as without the guard
            queue.put_nowait(exc)

    task = asyncio.create_task(pump())  # the slow call itself: Stop and "never mind" cancel this task
    _runs(a)[turn_id] = (cid, task)
    slow_at: float | None = None  # when the acknowledgement was released
    note: str | None = None
    stilled = False
    try:
        while True:
            now = loop.time()
            timeout: float | None = None
            if held is not None:
                timeout = max(held_at + grace - now, 0.0)
            elif slow_at is not None and not stilled:
                timeout = max(slow_at + still - now, 0.0)
            try:
                item = await asyncio.wait_for(queue.get(), timeout)
            except TimeoutError:
                if held is not None:
                    yield held
                    slow_at, note, held = held_at, held.note, None
                else:
                    stilled = True
                    yield Thinking(
                        turn_id=turn_id,
                        elapsed_s=round(loop.time() - (slow_at or now), 1),
                        phase="still",
                        note=_STILL_FOR.get(note or "", STILL_DEFAULT),
                    )
                continue
            if item is _END:
                return
            if item is _CANCELLED:
                yield ErrorEvent(code="cancelled", message=CANCELLED_MESSAGE)
                yield TurnDone(turn_id=turn_id, message_id=a._save(cid, "system_note", "Turn cancelled."))
                return
            if isinstance(item, Exception):
                raise item
            if isinstance(item, Thinking) and item.phase == "slow":
                continue  # one acknowledgement a turn, never two
            if isinstance(item, _ENDS_ACK):
                if held is not None and fast_phase is not None:
                    yield Thinking(turn_id=turn_id, elapsed_s=0.0, phase=fast_phase)
                held = None  # the answer (or a card, or an error) is already here: nothing to announce
                slow_at = None  # ... and nothing to be "still" about
            yield item
    finally:
        _runs(a).pop(turn_id, None)
        if not task.done():
            task.cancel()
        with contextlib.suppress(BaseException):
            await asyncio.wait_for(asyncio.shield(asyncio.gather(task, return_exceptions=True)), 2.0)
