# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Move or rename a reminder or task, undo the last health log. Every write is a card."""

from __future__ import annotations

import time
from uuid import uuid4

import pytest

from personal_assistant.tools.base import ToolEnv

from .helpers import collect, make_runtime

pytestmark = pytest.mark.anyio


class Planner:
    def __init__(self):
        self.writes: list[tuple] = []
        self.titles = ["call the CA"]

    async def reminders(self):
        due = int(time.time()) + 3600
        return [
            {
                "id": 4 + i,
                "reminder_id": 2 + i,
                "title": t,
                "due_utc": due,
                "status": "pending",
                "repeats": False,
            }
            for i, t in enumerate(self.titles)
        ]

    async def tasks(self, limit=20):
        return [{"id": 7, "title": "pitch deck", "due_date": None, "priority": 2}]

    async def snooze(self, *a):
        self.writes.append(a)
        return {}

    async def set_task_date(self, *a):
        self.writes.append(a)
        return {"via": "direct"}


class LifeLog:
    def __init__(self):
        self.undone: list[str] = []

    async def up(self):
        return True

    async def undo(self, batch_id, key):
        self.undone.append(batch_id)
        return {"entries": [{"status": "deleted"}], "projections": []}


async def say(rt, text):
    evs = await collect(rt, text)
    shown = "".join(e.text for e in evs if e.type == "text_delta")
    return shown, [e.action for e in evs if e.type == "approval_required"]


def runtime(tmp_path, **env):
    return make_runtime(tmp_path, None, env=ToolEnv(**env))


@pytest.mark.parametrize(
    ("text", "tool"),
    [
        ("move my call the CA reminder to tomorrow", "momentum.snooze_reminder"),
        ("push the reminder to call the CA to this evening", "momentum.snooze_reminder"),
        ("move the pitch deck task to friday", "momentum.set_task_date"),
    ],
)
async def test_a_move_is_a_card_and_nothing_is_written(tmp_path, text, tool):
    mom = Planner()
    shown, cards = await say(runtime(tmp_path, momentum=mom), text)
    assert [c.tool for c in cards] == [tool], shown
    assert mom.writes == []


@pytest.mark.parametrize(
    ("text", "words"),
    [
        ("rename the pitch deck task to investor deck", "can't rename"),
        ("reschedule the reminder to call the CA to 5pm", "new exact time"),
        ("move the dentist reminder to tomorrow", "no reminder like"),
    ],
)
async def test_what_cannot_be_done_is_said_and_nothing_is_queued(tmp_path, text, words):
    mom = Planner()
    shown, cards = await say(runtime(tmp_path, momentum=mom), text)
    assert words in shown and cards == [] and mom.writes == [], shown


async def test_two_reminders_of_one_name_are_not_guessed(tmp_path):
    mom = Planner()
    mom.titles = ["call the CA", "call the CA"]
    shown, cards = await say(runtime(tmp_path, momentum=mom), "move the call the CA reminder to tomorrow")
    assert "changed nothing" in shown and cards == [], shown


def logged(rt, tool, batch="b1"):
    store = rt.assistant.store
    rec = store.create(uuid4(), "c", tool, {}, "x", store.registry.get("daybook.undo").spec.tier, "succeeded")
    store.conn.execute(
        "UPDATE actions SET executed_utc=?, undo_json=? WHERE id=?",
        (int(time.time()), f'{{"payload": {{"batch_id": "{batch}"}}}}', str(rec.id)),
    )


async def test_undo_of_the_last_health_log_is_a_card(tmp_path):
    ll = LifeLog()
    rt = runtime(tmp_path, daybook=ll)
    logged(rt, "daybook.log_health")
    shown, cards = await say(rt, "undo my last health log")
    assert [c.tool for c in cards] == ["daybook.undo"] and ll.undone == [], shown


async def test_no_health_log_or_a_vitalis_one_is_said_plainly(tmp_path):
    ll = LifeLog()
    rt = runtime(tmp_path, daybook=ll)
    shown, cards = await say(rt, "undo my last health log")
    assert "no health log" in shown and cards == [], shown
    logged(rt, "vitalis.quick_log")
    shown, cards = await say(rt, "undo my last health log")
    assert "no undo" in shown and cards == [] and ll.undone == [], shown


@pytest.mark.parametrize(
    ("text", "mine"),
    [
        ("move the dentist reminder to tomorrow", True),
        ("push the reminder to call the CA to this evening", True),
        ("move send reminder to friday", False),  # a task called "send reminder"
        ("move the dentist reminder to tomorrow and the deck to friday", False),
    ],
)
def test_only_one_named_reminder_is_taken_from_the_task_mover(text, mine):
    from personal_assistant.agent import edit_nl

    assert edit_nl.is_reminder_move(text) is mine
