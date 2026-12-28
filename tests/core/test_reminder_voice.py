# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
""" "snooze that for 10 minutes" and "done with that reminder" act on the LAST FIRED reminder."""

from __future__ import annotations

import time

import pytest

from personal_assistant.agent import router

pytestmark = pytest.mark.anyio


def _rows(now: float) -> list[dict[str, object]]:
    return [  # the read path's order: soonest first, from the start of today
        {
            "id": 1,
            "reminder_id": 1,
            "title": "stretch",
            "due_utc": int(now - 3 * 3600),
            "status": "delivered",
        },
        {
            "id": 2,
            "reminder_id": 2,
            "title": "call the bank",
            "due_utc": int(now - 60),
            "status": "delivered",
        },
        {"id": 3, "reminder_id": 3, "title": "pay rent", "due_utc": int(now + 3600), "status": "pending"},
    ]


class Env:
    def __init__(self, rows):
        class Mom:
            async def reminders(self_inner):
                return [dict(r) for r in rows]

        self.momentum = Mom()


@pytest.mark.parametrize("text", ["snooze that for 10 minutes", "snooze it 10 minutes", "snooze the reminder for 10m",
                                  "snooze that"])  # fmt: skip
async def test_snooze_that_picks_the_last_fired_reminder(text):
    m = router.route(text)
    if isinstance(m, router.Reply):  # "snooze that" with no duration asks how long; nothing to resolve
        assert "how long" in m.text.lower()
        return
    res = await router.resolve(m, Env(_rows(time.time())))
    assert isinstance(res, router.Match) and res.args["instance_id"] == 2, res


async def test_snooze_that_with_nothing_fired_picks_the_next_one():
    now = time.time()
    rows = [r for r in _rows(now) if r["id"] == 3]
    res = await router.resolve(router.route("snooze that for 10 minutes"), Env(rows))
    assert isinstance(res, router.Match) and res.args["instance_id"] == 3


async def test_a_named_snooze_still_uses_the_title():
    res = await router.resolve(router.route("snooze pay rent for 1h"), Env(_rows(time.time())))
    assert isinstance(res, router.Match) and res.args["instance_id"] == 3


@pytest.mark.parametrize(
    "text",
    ["done with that reminder", "mark that reminder done", "reminder done", "dismiss that reminder",
     "that reminder is done", "dismiss the reminder"],
)  # fmt: skip
async def test_done_with_that_reminder_acknowledges_the_last_fired(text):
    m = router.route(text)
    assert isinstance(m, router.Match) and m.tool == "momentum.ack_reminder", m
    res = await router.resolve(m, Env(_rows(time.time())))
    assert isinstance(res, router.Match) and res.args == {"instance_id": 2}, res


async def test_done_with_nothing_fired_says_so():
    now = time.time()
    res = await router.resolve(
        router.route("dismiss that reminder"), Env([r for r in _rows(now) if r["id"] == 3])
    )
    assert isinstance(res, router.Reply) and "no reminder has fired" in res.text.lower()


def test_bare_done_is_not_routed_outside_the_window():
    assert router.route("done") is None or not (
        isinstance(router.route("done"), router.Match)
        and router.route("done").tool == "momentum.ack_reminder"
    )


def test_mark_a_task_done_is_still_a_task():
    m = router.route("mark the invoice task done")
    assert isinstance(m, router.Match) and m.tool == "momentum.mark_done"
