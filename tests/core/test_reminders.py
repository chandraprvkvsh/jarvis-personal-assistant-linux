# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Catalogue rows REM-16, 17, 18, 26 and stopping a repeating reminder."""

from __future__ import annotations

import sqlite3
import time
from datetime import datetime, timedelta
from uuid import uuid4

import pytest

from personal_assistant.agent import router
from personal_assistant.agent.policy import VoiceClass, voice_class
from personal_assistant.config import user_tz
from personal_assistant.contracts.tools import RiskTier
from personal_assistant.tools.base import ToolEnv
from personal_assistant.tools.definitions import build_registry

from .helpers import FakeModel, call_chunks, collect, make_runtime, text_chunks, types
from .test_reminder_adapter import NOW, db  # noqa: F401

pytestmark = pytest.mark.anyio
REG = build_registry()


class Env:
    def __init__(self, rows, past=()):
        class Mom:
            async def reminders(self):
                return list(rows)

            async def came_due(self, since):
                return list(past)

            async def stop_reminder(self, rid, title):
                raise AssertionError("resolving must never write")

            async def move_reminder(self, rid, title, when):
                raise AssertionError("resolving must never write")

        self.momentum = Mom()


def row(rid, title, ahead=3600, repeats=False, iid=None, clock="2030-01-05 17:00", status="pending"):
    return {"id": iid, "reminder_id": rid, "title": title, "due_utc": int(time.time()) + ahead,
            "due_local": clock, "status": status, "repeats": repeats}  # fmt: skip


@pytest.mark.parametrize("name", ["momentum.stop_reminder", "momentum.move_reminder"])
def test_stopping_and_moving_need_a_card_and_are_not_model_callable(name):
    spec = REG.get(name).spec
    assert spec.tier is RiskTier.CONFIRM and not spec.model_callable
    assert voice_class(spec, origin="router") is VoiceClass.PHYSICAL


@pytest.mark.parametrize(
    ("text", "r"),
    [
        ("stop the daily walk reminder", row(1, "take a walk", repeats=True, iid=5)),
        ("cancel the oven reminder", row(1, "check the oven")),
    ],
)
async def test_a_repeating_or_unpicked_reminder_is_stopped_through_the_reminder_itself(text, r):
    res = await router.resolve(router.route(text), Env([r]))
    assert isinstance(res, router.Match) and res.tool == "momentum.stop_reminder"
    assert res.args == {"reminder_id": 1, "title": r["title"]} and res.kind == "reminder_cancel"


async def test_move_keeps_the_day_and_takes_the_new_time():
    m = router.reminder_move("move the call mom reminder to 7 pm")
    res = await router.resolve(m, Env([row(2, "call mom")]))
    assert isinstance(res, router.Match) and res.tool == "momentum.move_reminder"
    assert res.args == {
        "reminder_id": 2,
        "title": "call mom",
        "when": "2030-01-05T19:00",
        "old_when": "2030-01-05T17:00",
    }


def test_a_bare_hour_stays_in_the_old_half_of_the_day():
    assert router.new_time("7:30", "2030-01-05T19:00") == "2030-01-05T19:30"
    assert router.new_time("7:30 am", "2030-01-05T19:00") == "2030-01-05T07:30"


async def test_a_repeating_reminder_is_not_moved():
    m = router.reminder_move("move the walk reminder to 7 pm")
    res = await router.resolve(m, Env([row(1, "walk", repeats=True)]))
    assert isinstance(res, router.Reply) and "Nothing was changed" in res.text


async def test_did_it_go_off_says_yes_only_with_evidence_of_delivery():
    past = row(3, "stand up", ahead=-60, status="delivered")
    res = await router.went_off("did it go off?", Env([], [past]))
    assert res is not None and res.text.startswith("Yes, 'stand up' went off")
    res = await router.went_off("did it go off?", Env([], [{**past, "status": "pending"}]))
    assert res is not None and "no record" in res.text


async def test_other_questions_are_left_alone():
    assert await router.went_off("did the deploy go off", Env([])) is None
    assert router.reminder_move("move the meeting to 7 pm") is None


# ---- review of #140
def _after(tmp_path, rows, tool, args, status="succeeded", age=0):
    """A runtime whose last action in conversation "c" is this one."""
    a = make_runtime(tmp_path, None, ToolEnv(momentum=Env(rows).momentum)).assistant
    a._ensure_conv("c", "t")
    rec = a.store.create(uuid4(), "c", tool, args, "p", RiskTier.CONFIRM, status)
    at = int(time.time()) - age
    a.conn.execute(
        "UPDATE actions SET created_utc=?, executed_utc=? WHERE id=?",
        (at, at if status == "succeeded" else None, str(rec.id)),
    )
    return a, rec.id


ADDED = {"title": "call mom", "when": "2030-01-05T17:00"}
MOVED = {"reminder_id": 2, "title": "call mom", "when": "2030-01-05T19:00", "old_when": "2030-01-05T17:00"}


@pytest.mark.parametrize("said", ["actually 7:30", "actually make it 7:30", "no, 7:30"])
async def test_a_waiting_move_is_replaced_by_the_corrected_one(tmp_path, said):
    a, aid = _after(tmp_path, [row(2, "call mom")], "momentum.move_reminder", MOVED, "proposed")
    got = await a._moved_again("c", said)
    assert isinstance(got, router.Match) and got.args == {**MOVED, "when": "2030-01-05T19:30"}
    assert a.store.get(aid).status == "rejected"


@pytest.mark.parametrize(
    ("rows", "said"),
    [
        ([], "actually 7:30"),  # it is no longer there
        ([row(9, "call mom")], "actually 7:30"),  # another reminder with the same title
        ([row(2, "call mom")], "no, 2020-01-01"),  # not a time that can be used
    ],
)
async def test_the_waiting_card_stays_when_the_new_move_is_not_certain(tmp_path, rows, said):
    a, aid = _after(tmp_path, rows, "momentum.move_reminder", MOVED, "proposed")
    assert not isinstance(await a._moved_again("c", said), router.Match)
    assert a.store.get(aid).status == "proposed"


async def test_the_waiting_card_stays_when_the_new_time_has_passed(tmp_path):
    a, aid = _after(tmp_path, [row(2, "call mom")], "momentum.move_reminder", MOVED, "proposed")
    a.clock = lambda: datetime(2030, 1, 6, 9, 0, tzinfo=user_tz())
    got = await a._moved_again("c", "actually 7:30")
    assert isinstance(got, router.Reply) and "already passed" in got.text
    assert a.store.get(aid).status == "proposed"


async def test_a_previous_move_is_found_by_its_id_not_its_title(tmp_path):
    rows = [row(7, "call mom"), row(2, "call mom", clock="2030-01-05 19:00")]
    a, _ = _after(tmp_path, rows, "momentum.move_reminder", MOVED)
    got = await a._moved_again("c", "make it 7:30")
    assert isinstance(got, router.Match)
    assert got.args == {**MOVED, "when": "2030-01-05T19:30", "old_when": "2030-01-05T19:00"}


async def test_a_previous_add_needs_the_exact_title_and_time(tmp_path):
    other = [row(7, "call mom about the bank"), row(8, "call mom", clock="2030-01-05 09:00")]
    a, _ = _after(tmp_path / "a", [*other, row(2, "call mom")], "momentum.add_reminder", ADDED)
    got = await a._moved_again("c", "make it 7:30")
    assert isinstance(got, router.Match) and got.args["reminder_id"] == 2
    b, _ = _after(tmp_path / "b", other, "momentum.add_reminder", ADDED)
    asked = await b._moved_again("c", "make it 7:30")
    assert isinstance(asked, router.Reply) and "Nothing was changed" in asked.text


async def test_make_it_means_only_a_recent_reminder(tmp_path):
    a, _ = _after(tmp_path, [row(2, "call mom")], "momentum.add_reminder", ADDED, age=3600)
    assert await a._moved_again("c", "make it 7:30") is None


def test_the_card_shows_the_old_and_the_new_time():
    tool = REG.get("momentum.move_reminder")
    shown = tool.preview(tool.spec.args_model.model_validate(MOVED))
    assert "2030-01-05 17:00" in shown and "2030-01-05 19:00" in shown


async def test_a_reminder_acknowledged_before_it_was_due_did_not_go_off():
    past = {**row(3, "stand up", ahead=-60, iid=5, status="acknowledged"), "delivered_utc": None}
    env = Env([], [past])
    res = await router.went_off("did it go off?", env)
    assert res is not None and "no record" in res.text
    res = await router.went_off("did it go off?", Env([], [{**past, "delivered_utc": past["due_utc"]}]))
    assert res is not None and res.text.startswith("Yes")
    # something else announced at the same time is no evidence; this one announced is
    env.announced_reminders = lambda window_s=0, *, answered=False: [
        {"instance_id": 6, "reminder_id": 4, "due_utc": past["due_utc"]}
    ]
    res = await router.went_off("did it go off?", env)
    assert res is not None and "no record" in res.text
    env.announced_reminders = lambda window_s=0, *, answered=False: [
        {"instance_id": 5, "reminder_id": 3, "due_utc": past["due_utc"]}
    ]
    res = await router.went_off("did it go off?", env)
    assert res is not None and res.text.startswith("Yes")


async def test_came_due_says_whether_a_handled_reminder_was_delivered(db):  # noqa: F811
    rows = await db.came_due(int(NOW.timestamp()) - 3600, NOW)
    acked = next(r for r in rows if r["title"] == "acked one")
    assert acked["status"] == "acknowledged" and acked["delivered_utc"] is None


# ---- recheck of #140: a reminder's title is another app's text
@pytest.mark.parametrize(
    ("said", "quote"),
    [
        (None, ""),
        ("did it go off?", "'stand up' went off"),
        ("move the walk reminder to 7 pm", "'take a walk' repeats"),
        ("move the call mom reminder to blue", "What time should I move 'call mom' to?"),
    ],
)
async def test_a_quoted_title_makes_a_later_planned_write_wait_for_a_card(tmp_path, said, quote):
    past = row(3, "stand up", ahead=-60, iid=5, status="delivered")
    env = ToolEnv(momentum=Env([row(1, "take a walk", repeats=True), row(2, "call mom")], [past]).momentum)
    added = []

    async def add_task(title, *a, **k):
        added.append(title)
        return {"id": 9}

    env.momentum.add_task = add_task
    model = FakeModel(call_chunks("momentum.add_task", ['{"title": "Pricing"}']), text_chunks("Done."))
    rt = make_runtime(tmp_path, model, env)
    if said is not None:
        assert quote in "".join(e.text for e in await collect(rt, said) if e.type == "text_delta")
        saved = rt.assistant.conn.execute(
            "SELECT tainted FROM messages WHERE role='assistant' ORDER BY id DESC LIMIT 1"
        ).fetchone()
        assert saved["tainted"] == 1
    evs = await collect(rt, "please add the pricing item for me")
    # the user's own instruction runs at once; after a title was quoted it needs a yes
    assert ("approval_required" in types(evs)) is (said is not None)
    assert added == ([] if said is not None else ["Pricing"])


@pytest.mark.parametrize(
    "said", ["delete the reminder to call the bank", "move the call the bank reminder to 5 pm"]
)
async def test_a_named_reminder_is_found_beyond_tomorrow(said):
    """a reminder for the day after tomorrow could not be cancelled or moved ("I found no reminder like ...")."""
    env = Env([row(1, "submit the form")])

    async def all_reminders():
        return [row(1, "submit the form"), row(2, "call the bank", ahead=2 * 86400)]

    env.momentum.all_reminders = all_reminders
    res = await router.resolve(router.reminder_move(said) or router.route(said), env)
    assert isinstance(res, router.Match), res
    assert res.args["reminder_id"] == 2
    gone = await router.resolve(router.route("delete the reminder to pay the milkman"), env)
    assert isinstance(gone, router.Reply) and "no reminder like" in gone.text and "tomorrow" not in gone.text


async def test_all_reminders_reaches_past_tomorrow_and_names_a_repeating_one_once(db, tmp_path):  # noqa: F811
    con = sqlite3.connect(tmp_path / "momentum.db", isolation_level=None)
    con.execute(
        "INSERT INTO reminders(id,title,fire_local,tz,class,active,created_utc) VALUES(901,'far one',?,'Asia/Kolkata','explicit',1,1)",
        ((NOW.replace(tzinfo=None) + timedelta(days=9)).isoformat(timespec="minutes"),),
    )
    for day in (3, 4):
        due = int(NOW.timestamp()) + day * 86400
        con.execute(
            "INSERT INTO reminder_instances(reminder_id,occurrence_key,due_local,tz,due_utc,status) VALUES(1,?,'x','Asia/Kolkata',?,'pending')",
            (f"d{day}", due),
        )
    con.close()
    assert "far one" not in [r["title"] for r in await db.reminders(NOW)]
    ids = [r["reminder_id"] for r in await db.all_reminders(NOW)]
    assert 901 in ids and ids.count(1) == 1


@pytest.mark.parametrize("said", ["add a task", "Create a new task.", "add a todo please"])
def test_a_task_with_no_words_asks_for_them(said):
    res = router.route(said)
    assert isinstance(res, router.Reply) and "What is the task?" in res.text
    assert not isinstance(router.route("add a task renew the insurance"), router.Reply)
