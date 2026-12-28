# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
""" "cancel the reminder to call the CA".

Live: the model answered "I can't delete reminders. You'll need to remove it from your reminder app directly", though
"remove all my reminders" dismisses every one of them through momentum.ack_reminder; and "stop the standup reminder"
(a repeating one) was answered "The standup reminder is cancelled and waiting for your approval" for a card that
only dismissed today's occurrence. Now one named reminder is dismissed through the same tool and the same approval
card, and a repeating one is not: the reply says what can be done instead.
"""

from __future__ import annotations

import time
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from personal_assistant.agent import router
from personal_assistant.contracts.tools import ToolResult

pytestmark = pytest.mark.anyio
NOW = datetime(2026, 12, 24, 14, 5, tzinfo=ZoneInfo("Asia/Kolkata"))
SOON = int(time.time()) + 3600


class Mom:
    def __init__(self, rows):
        self.rows = rows

    async def reminders(self):
        return self.rows


class Env:
    def __init__(self, rows):
        self.momentum = Mom(rows)


ROWS = [
    {
        "id": 4,
        "reminder_id": 2,
        "title": "call the CA",
        "due_utc": SOON,
        "status": "pending",
        "repeats": False,
    },
    {
        "id": 9,
        "reminder_id": 5,
        "title": "do standup",
        "due_utc": SOON + 60,
        "status": "pending",
        "repeats": True,
    },
    {"id": None, "reminder_id": 7, "title": "water the plants", "due_utc": SOON + 90, "status": "scheduled"},
]


def route(text):
    return router.route(text, today=NOW.date(), now=NOW)


@pytest.mark.parametrize(
    "text, query",
    [
        ("cancel the reminder to call the CA", "call the CA"),
        ("delete my reminder about the CA call", "CA call"),
        ("remove the call the CA reminder", "call the CA"),
        ("cancel the CA reminder", "CA"),
        ("drop the reminder for call the CA", "call the CA"),
    ],
)
async def test_one_named_reminder_is_dismissed_through_the_card(text, query):
    m = route(text)
    assert isinstance(m, router.Match), m
    assert (m.tool, m.args, m.kind, m.lookup, m.query) == (
        "momentum.ack_reminder",
        {},
        "reminder_cancel",
        "reminder",
        query,
    )
    r = await router.resolve(m, Env(ROWS))
    assert isinstance(r, router.Match) and r.args == {"instance_id": 4} and r.extra["title"] == "call the CA"
    waiting = router.render(
        r, ToolResult(ok=True, summary="Awaiting your approval: Acknowledge reminder 4"), pending=True
    )
    assert waiting == "I need your approval for that: cancel the reminder 'call the CA'."
    done = router.render(r, ToolResult(ok=True, summary="Acknowledged the reminder."), pending=False)
    assert done == "Cancelled the reminder: it will not fire. [call the CA]"


@pytest.mark.parametrize("text", ["stop the standup reminder", "cancel the reminder to do standup"])
async def test_a_repeating_reminder_is_not_called_cancelled(text):
    r = await router.resolve(route(text), Env(ROWS))
    assert isinstance(r, router.Reply)
    assert "repeats" in r.text and "Planner" in r.text and "cancelled" not in r.text.lower()


async def test_a_reminder_the_service_has_not_picked_up_is_said_so():
    r = await router.resolve(route("cancel the reminder to water the plants"), Env(ROWS))
    assert isinstance(r, router.Reply) and "has not been picked up" in r.text and "snoozed" not in r.text


async def test_no_such_reminder_and_no_reminders_at_all():
    r = await router.resolve(route("cancel the reminder to feed the unicorn"), Env(ROWS))
    assert isinstance(r, router.Reply) and "no reminder like" in r.text
    r = await router.resolve(route("cancel the reminder to call the CA"), Env([]))
    assert isinstance(r, router.Reply) and "snooze" not in r.text


@pytest.mark.parametrize(
    "text",
    [
        "cancel all my reminders",
        "remove all reminders for tomorrow",
        "cancel tomorrow's reminders",
        "cancel that reminder",  # "that" is the one that fired or is in the conversation: not guessed here
        "stop reminding me",
        "cancel the meeting",
    ],
)
def test_other_cancels_are_left_to_their_own_paths(text):
    m = route(text)
    assert not (isinstance(m, router.Match) and m.kind == "reminder_cancel")
