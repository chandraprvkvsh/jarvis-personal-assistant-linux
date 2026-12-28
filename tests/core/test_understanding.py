# mypy: allow-untyped-defs, allow-incomplete-defs
"""everyday reminder wordings that were set at the wrong time, filed as a task with the time
in its title, or sent to a model that has no reminder tool for them; and a forgotten memory can be taken back."""

from __future__ import annotations

from datetime import datetime

import pytest

from personal_assistant.agent import router
from personal_assistant.config import user_tz
from personal_assistant.tools.definitions import build_registry

from .helpers import FakeModel, collect, make_runtime

NOW = datetime(2026, 12, 28, 10, 0, tzinfo=user_tz())  # a Monday


def ask(text, now=NOW):
    return router.route(text, now.date(), now)


@pytest.mark.parametrize(
    ("text", "title", "when"),
    [
        # was set for the start of the meeting
        ("remind me 10 minutes before my 3 pm meeting", "my 3 pm meeting", "2026-12-28T14:50"),
        ("remind me 10 minutes before my meeting at 3", "my meeting at 3", "2026-12-28T14:50"),
        ("remind me an hour before my flight at 6 am tomorrow", "my flight at 6 am", "2026-12-29T05:00"),
        ("remind me 10 minutes before 3 pm to join", "join", "2026-12-28T14:50"),
        # were tasks called "after 20 minutes to check the oven", "in 45 to check the build"
        ("remind me after 20 minutes to check the oven", "check the oven", "2026-12-28T10:20"),
        ("remind me after an hour to check the oven", "check the oven", "2026-12-28T11:00"),
        ("remind me in 45 to check the build", "check the build", "2026-12-28T10:45"),
        ("remind me on the third at 10 to pay rent", "pay rent", "2027-01-03T10:00"),
        # went to the model
        ("remind me of the dentist tomorrow at 4", "the dentist", "2026-12-29T16:00"),
        ("I need a reminder to call the dentist at 5", "call the dentist", "2026-12-28T17:00"),
        ("I want to be reminded to call the dentist at 5", "call the dentist", "2026-12-28T17:00"),
        ("give me a reminder at 5 pm to call the dentist", "call the dentist", "2026-12-28T17:00"),
        ("new reminder: call dentist at 5 pm", "call dentist", "2026-12-28T17:00"),
        ("reminder call dentist 5 pm", "call dentist", "2026-12-28T17:00"),
        ("reminder for tomorrow 5 pm call dentist", "call dentist", "2026-12-29T17:00"),
        ("tell me at 5 pm to leave", "leave", "2026-12-28T17:00"),
        ("tell me to leave at 5 pm", "leave", "2026-12-28T17:00"),
        ("let me know at 5 pm to leave", "leave", "2026-12-28T17:00"),
        ("timer 10 minutes", "the timer is up", "2026-12-28T10:10"),
        ("10 minute timer", "the timer is up", "2026-12-28T10:10"),
        # an alarm clock's reading of the hour
        ("set an alarm for 6 tomorrow", "alarm", "2026-12-29T06:00"),
        ("set an alarm for 6 am", "alarm", "2026-12-29T06:00"),
        ("set an alarm for 5 pm", "alarm", "2026-12-28T17:00"),
        ("set an alarm for 6 pm tomorrow", "alarm", "2026-12-29T18:00"),
        ("set an alarm for 6 tomorrow evening", "alarm", "2026-12-29T18:00"),
    ],
)
def test_the_reminder_and_its_time(text, title, when):
    got = ask(text)
    assert isinstance(got, router.Match) and got.tool == "momentum.add_reminder", got
    assert got.args == {"title": title, "when": when}


def test_an_alarm_at_night_is_the_next_morning():
    got = ask("set an alarm for 6", NOW.replace(hour=22))
    assert isinstance(got, router.Match) and got.args["when"] == "2026-12-29T06:00"


@pytest.mark.parametrize(
    ("text", "title", "due"),
    [
        ("remind me on the first to pay rent", "pay rent", "2027-01-01"),
        ("remind me this weekend to clean the desk", "clean the desk", "2027-01-02"),
        ("remind me to clean the desk this weekend", "clean the desk", "2027-01-02"),
        ("make a task to call mom tomorrow", "call mom", "2026-12-29"),
    ],
)
def test_the_day_is_not_part_of_the_title(text, title, due):
    got = ask(text)
    assert isinstance(got, router.Match) and got.tool == "momentum.add_task"
    assert got.args == {"title": title, "due_date": due}


@pytest.mark.parametrize(
    ("text", "title"),
    [
        ("remind me to stretch after 2 hours of work", "stretch after 2 hours of work"),
        ("remind me on the first floor to look for Ravi", "on the first floor to look for Ravi"),
        ("remind me to plan this weekend", "plan this weekend"),
    ],
)
def test_words_that_are_no_time_stay_in_the_title(text, title):
    got = ask(text)
    assert isinstance(got, router.Match) and got.args == {"title": title}


@pytest.mark.parametrize(
    "text",
    ["tell me a joke at 5 pm", "tell me to calm down", "reminder settings", "remind me of my goals",
     "give me a reminder to call the dentist", "let me know at 5 pm", "start a 25 minute timer"],
)  # fmt: skip
def test_no_timed_reminder_is_made_of_anything_else(text):
    assert ask(text) is None


# ---- a forgotten memory can be taken back
@pytest.mark.anyio
async def test_undo_brings_a_forgotten_memory_back(tmp_path):
    rt = make_runtime(tmp_path, FakeModel())
    assert rt.services.memory is not None
    item = await rt.services.memory.create("I like green tea")
    await collect(rt, "forget that I like green tea")
    rows = rt.conn.execute(
        "SELECT id FROM actions WHERE tool='memory.forget' AND status='proposed'"
    ).fetchall()
    assert len(rows) == 1
    from uuid import UUID

    done = await rt.services.approvals.approve(UUID(rows[0][0]), via="click")
    assert done.status == "succeeded" and "undo that" in done.result.summary
    assert await rt.services.memory.list_items() == []
    evs = await collect(rt, "undo that")
    assert "Restored" in "".join(getattr(e, "text", "") for e in evs)
    assert [m.id for m in await rt.services.memory.list_items()] == [item.id]


@pytest.mark.anyio
async def test_a_purged_memory_stays_gone(tmp_path):
    rt = make_runtime(tmp_path, FakeModel())
    item = await rt.services.memory.create("I like green tea")
    with pytest.raises(KeyError):
        await rt.services.memory.restore(item.id)  # not deleted
    await rt.services.memory.delete(item.id)
    rt.services.memory.purge_deleted(0)
    with pytest.raises(KeyError):
        await rt.services.memory.restore(item.id)


def test_forgetting_is_approved_as_strictly_as_before():
    from personal_assistant.agent.policy import cannot_be_undone

    assert cannot_be_undone(build_registry().get("memory.forget").spec)
