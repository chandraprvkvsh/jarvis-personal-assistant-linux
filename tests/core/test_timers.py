# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Timer amounts, the nearest snooze, relative times across a clock change, and fired reminders with no occurrence yet."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

from personal_assistant.agent import router
from personal_assistant.console import reminders_api

NOW = datetime(2026, 12, 24, 10, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
NY = ZoneInfo("America/New_York")


@pytest.mark.parametrize(
    "said, clock",
    [
        ("set a timer for four minutes", "10:04"),
        ("set a timer for eleven minutes", "10:11"),
        ("set a timer for twenty five minutes", "10:25"),
        ("set a forty-five minute timer", "10:45"),
        ("set a 10-minute timer", "10:10"),
        ("set a timer for half an hour", "10:30"),
        ("set a half hour timer", "10:30"),
        ("set a timer for an hour", "11:00"),
        ("set a timer for an hour and a half", "11:30"),
        ("set a timer for one and a half hours", "11:30"),
        ("set a timer for 1.5 hours", "11:30"),
        ("set a timer for 1 hour and 30 minutes", "11:30"),
        ("set a timer for two hours fifteen minutes", "12:15"),
    ],
)
def test_timer_amounts(said, clock):
    m = router.route(said, today=NOW.date(), now=NOW)
    assert isinstance(m, router.Match) and m.tool == "momentum.add_reminder", m
    assert m.args == {"title": "the timer is up", "when": f"2026-12-24T{clock}"}


@pytest.mark.parametrize("said", ["set a timer for zero minutes", "set a timer for a minute and a half"])
def test_a_timer_that_is_not_whole_minutes_is_not_rounded(said):
    assert not isinstance(router.route(said, today=NOW.date(), now=NOW), router.Match)


@pytest.mark.parametrize("mins, option", [(5, "10m"), (34, "10m"), (35, "1h"), (44, "1h"), (45, "1h")])
def test_snooze_takes_the_nearer_option(mins, option):
    assert router._snooze_option(f"for {mins} minutes") == option


@pytest.mark.parametrize(
    "now, said, want",
    [
        (datetime(2026, 11, 1, 0, 30, tzinfo=NY), "in 3 hours", "02:30"),  # 01:00 to 02:00 happens twice
        (datetime(2026, 11, 1, 1, 30, tzinfo=NY), "in 1 hour", "02:00"),  # 01:30 again would be read as now
        (datetime(2026, 11, 1, 1, 30, tzinfo=NY, fold=1), "in 1 hour", "02:30"),
        (datetime(2026, 3, 8, 1, 30, tzinfo=NY), "in 1 hour", "03:30"),  # 02:00 to 03:00 does not happen
    ],
)
def test_relative_time_across_a_clock_change(now, said, want):
    assert router.split_reminder_when(f"call Sam {said}", now.date(), now) == (
        "call Sam", now.date().isoformat(), want)  # fmt: skip


class Planner:
    def __init__(self) -> None:
        self.calls: list[tuple[object, ...]] = []

    async def due_since(self, since):
        return [{"id": None, "reminder_id": 3, "title": "stretch", "due_utc": 900, "due_local": "x",
                 "status": "not_delivered"},
                {"id": 8, "reminder_id": 4, "title": "call", "due_utc": 900, "due_local": "x",
                 "status": "delivered"}]  # fmt: skip

    async def pick_up(self, rid):
        self.calls.append(("pick_up", rid))
        return {"reminder_id": rid, "instance_id": 41}

    async def ack(self, iid):
        self.calls.append(("ack", iid))
        return {"id": iid, "already": False}

    async def snooze(self, iid, option):
        self.calls.append(("snooze", iid, option))
        return {"id": iid}


@pytest.mark.anyio
async def test_fired_keeps_a_reminder_with_no_occurrence():
    items = await reminders_api.fired(Planner(), now=1000)
    assert [(i["instance_id"], i["reminder_id"]) for i in items] == [(8, 4), (None, 3)]


@pytest.mark.anyio
async def test_unpicked_reminder_is_picked_up_then_answered():
    mom, moved = Planner(), []
    rows = [SimpleNamespace(kind="reminder.due", key=k, payload=p)
            for k, p in [("mine", {"reminder_id": 3}), ("other", {"reminder_id": 4, "instance_id": 8})]]  # fmt: skip
    store = SimpleNamespace(
        by_state=lambda s: rows if s == "pending" else [],
        transition=lambda k, s, reason: moved.append((k, s)),
    )
    state = SimpleNamespace(
        runtime=SimpleNamespace(env=SimpleNamespace(momentum=mom), conn=None),
        announcer=SimpleNamespace(store=store),
    )
    req = SimpleNamespace(app=SimpleNamespace(state=state))
    assert (await reminders_api.done_unpicked(3, req))["ok"]
    assert (await reminders_api.snooze_unpicked(3, req, None))["option"] == "10m"
    assert mom.calls == [("pick_up", 3), ("ack", 41), ("pick_up", 3), ("snooze", 41, "10m")]
    assert moved == [("mine", "acked"), ("mine", "snoozed")]
