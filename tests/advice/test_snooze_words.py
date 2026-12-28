# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""A snooze says how long, and says so when the asked time was rounded.

Seen (router probe): "snooze drink water for 15 minutes" and "snooze that for 30 mins" snooze for 10 minutes, "snooze
for 2 hours" for 1 hour (the Planner knows 10 minutes, 1 hour, evening, tomorrow), and the reply was only "Snoozed the
reminder. [drink water]": the user expects 30 minutes and is reminded after 10.
"""

from __future__ import annotations

from datetime import datetime

import pytest

from personal_assistant.agent import router
from personal_assistant.contracts.tools import ToolResult

NOW = datetime(2026, 12, 23, 21, 40)
OK = ToolResult(ok=True, summary="Snoozed the reminder.")


class Mom:
    async def reminders(self):
        return [{"id": 7, "title": "drink water", "status": "pending"}]


class Env:
    momentum = Mom()


async def said(text: str) -> str:
    m = router.route(text, today=NOW.date(), now=NOW)
    assert isinstance(m, router.Match), m
    r = await router.resolve(m, Env())
    assert isinstance(r, router.Match), r
    return router.render(r, OK, pending=False)


pytestmark = pytest.mark.anyio


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("snooze the water reminder", "Snoozed the reminder for 10 minutes. [drink water]"),
        ("snooze drink water for 10 minutes", "Snoozed the reminder for 10 minutes. [drink water]"),
        ("snooze drink water for an hour", "Snoozed the reminder for 1 hour. [drink water]"),
        ("snooze the water reminder till tomorrow", "Snoozed the reminder until tomorrow. [drink water]"),
        ("snooze drink water until tonight", "Snoozed the reminder until this evening. [drink water]"),
    ],
)
async def test_the_reply_says_how_long(text, want):
    assert await said(text) == want


@pytest.mark.parametrize(
    ("text", "asked", "got"),
    [
        ("snooze drink water for 15 minutes", "15 minutes", "for 10 minutes"),
        ("snooze drink water for 30 mins", "30 minutes", "for 10 minutes"),
        ("snooze drink water for 2 hours", "2 hours", "for 1 hour"),
        ("snooze drink water for 45 minutes", "45 minutes", "for 1 hour"),
        ("snooze drink water for 90 minutes", "1 hour 30 minutes", "for 1 hour"),
    ],
)
async def test_a_rounded_snooze_says_so(text, asked, got):
    out = await said(text)
    assert out.startswith(f"Snoozed the reminder {got}. [drink water]")
    assert f"You asked for {asked}" in out and "10 minutes, 1 hour" in out


async def test_the_receipt_shape_is_still_a_receipt():
    from personal_assistant.agent.loop import CLAIMS_RECEIPT

    assert CLAIMS_RECEIPT.search(await said("snooze drink water for 15 minutes"))
