# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Defects found by running (synthetic data)."""

from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

import pytest

from personal_assistant.agent import router

from .helpers import FakeModel, collect, make_runtime, text_chunks, types

NOW = dt.datetime(2026, 12, 24, 20, 30, tzinfo=ZoneInfo("Asia/Kolkata"))


def route(text):
    return router.route(text, NOW.date(), NOW)


def tool(text):
    return getattr(route(text), "tool", None)


@pytest.mark.parametrize(
    "text",
    [
        "did my oven reminder go off?",
        "did the water reminder fire",
        "did 30 pushups",
        "did 25 squats this morning",
        "I did twenty minutes of yoga this morning",
    ],
)
def test_a_question_or_an_exercise_is_not_a_task_marked_done(text):
    assert tool(text) != "momentum.mark_done"


def test_did_something_still_marks_it():
    assert tool("did the laundry") == "momentum.mark_done"


@pytest.mark.parametrize(
    "text",
    [
        "remind me about it the evening before",
        "remind me about that an hour before",
        "remind me of it a day before",
    ],
)
def test_a_pronoun_reminder_goes_to_the_model(text):
    assert route(text) is None


def test_follow_up_with_a_pronoun_goes_to_the_model():
    assert route("add a follow-up with them next tuesday") is None
    assert tool("add a follow-up with Priya next tuesday") == "business_hub.add_task"


def test_filler_is_not_part_of_the_task_title():
    got = route("umm so basically add a task you know to update the website")
    assert got.args["title"] == "update the website"


@pytest.mark.parametrize(
    ("text", "when"),
    [
        ("set a reminder for 7 tomorrow to pack the bag", "2026-12-25T07:00"),
        ("set a reminder for 7:30 tomorrow to pack the bag", "2026-12-25T07:30"),
        ("set a reminder for 9 pm tomorrow to pack the bag", "2026-12-25T21:00"),
    ],
)
def test_set_a_reminder_for_a_bare_hour_is_a_reminder(text, when):
    got = route(text)
    assert got.tool == "momentum.add_reminder"
    assert got.args == {"title": "pack the bag", "when": when}


def test_a_number_that_is_not_a_clock_keeps_its_words():
    got = route("set a reminder for 7 people tomorrow at 8 pm")
    assert got.args == {"title": "7 people", "when": "2026-12-25T20:00"}


# -- voice 80, g04: "I did twenty minutes of yoga" -> "That 20 minutes of yoga is still ... waiting for your approval",
# with no card for it. Other cards were waiting, so the words passed as a recap of them.
YOGA = "That 20 minutes of yoga is still sitting there waiting for your approval before it gets written."


@pytest.mark.anyio
async def test_a_report_of_something_done_is_not_answered_with_a_card_that_does_not_exist(tmp_path):
    model = FakeModel(text_chunks(YOGA), text_chunks(YOGA))
    rt = make_runtime(tmp_path, model)
    assert "approval_required" in types(await collect(rt, "remind me to call the bank tomorrow at 11"))
    evs = await collect(rt, "I read for a while this morning")
    assert "waiting for your approval" not in "".join(e.text for e in evs if e.type == "text_delta")


@pytest.mark.parametrize(
    "text",
    [
        "add a task ship the build and remind me at 5 pm to test it",
        "note that the demo went well, then remind me tomorrow to send the recap",
    ],
)
def test_a_second_request_is_not_swallowed_into_the_first(text):
    assert route(text) is None  # the model reads the whole sentence and makes both


def test_remind_me_inside_a_task_title_is_kept():
    assert tool("add a task to remind me about the lease") == "momentum.add_task"
