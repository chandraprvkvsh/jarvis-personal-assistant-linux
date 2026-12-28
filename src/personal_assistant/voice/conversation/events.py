"""Conversation state events: idle / listening / thinking / speaking / followup / ended.

Each change goes to the voice client over /ws/voice as {"type": "conversation", ...} (additive message) and to an
in-process hub the app shell can subscribe to (`HUB.subscribe` -> an asyncio.Queue; `HUB.snapshot` for a poll).
No transcript or answer text is ever put on this channel: only the state, the reason code and timing.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
from typing import Any

STATES = ("idle", "listening", "thinking", "speaking", "followup", "ended")
QUEUE_MAX = 64


class EventHub:
    def __init__(self) -> None:
        self._subs: list[asyncio.Queue[dict[str, Any]]] = []
        self._last: dict[str, Any] = {"type": "conversation", "state": "idle", "at": 0.0}

    def subscribe(self) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(QUEUE_MAX)
        self._subs.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        with contextlib.suppress(ValueError):
            self._subs.remove(q)

    def publish(self, ev: dict[str, Any]) -> None:
        self._last = dict(ev)
        for q in list(self._subs):
            if q.full():  # a slow reader loses the oldest state, never blocks speech
                with contextlib.suppress(asyncio.QueueEmpty):
                    q.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                q.put_nowait(dict(ev))

    def snapshot(self) -> dict[str, Any]:
        return dict(self._last)


HUB = EventHub()


def state_event(
    state: str, *, reason: str = "", followup_s: float | None = None, turns: int = 0
) -> dict[str, Any]:
    if state not in STATES:
        raise ValueError(f"unknown conversation state {state!r}")
    ev: dict[str, Any] = {
        "type": "conversation",
        "state": state,
        "reason": reason[:40],
        "turns": turns,
        "at": time.time(),
    }
    if followup_s is not None:
        ev["followup_s"] = round(float(followup_s), 2)
    return ev
