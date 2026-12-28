# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Cancelling a named reminder always goes through a card.

Live: "cancel the reminder to call the CA" ran momentum.ack_reminder at once on the fast path (its tier allows that
for "done" on a reminder that has fired). A cancel has no undo, so it is dispatched like a tainted write: card first.
"""

from __future__ import annotations

import time

import pytest

from personal_assistant.tools.base import ToolEnv

from .helpers import collect, make_runtime

pytestmark = pytest.mark.anyio


class Planner:
    def __init__(self):
        self.acked: list[int] = []

    async def reminders(self):
        due = int(time.time()) + 3600
        return [
            {
                "id": 4,
                "reminder_id": 2,
                "title": "call the CA",
                "due_utc": due,
                "status": "pending",
                "repeats": False,
            }
        ]

    async def ack_reminder(self, instance_id):
        self.acked.append(instance_id)
        return {"already": False}


async def test_a_cancel_always_goes_through_a_card(tmp_path):
    mom = Planner()
    rt = make_runtime(tmp_path, None, env=ToolEnv(momentum=mom))
    evs = await collect(rt, "cancel the reminder to call the CA")
    shown = "".join(e.text for e in evs if e.type == "text_delta")
    assert mom.acked == [], shown
    assert "approval" in shown.lower() and "call the CA" in shown, shown
    assert any(e.type == "approval_required" for e in evs), [e.type for e in evs]
