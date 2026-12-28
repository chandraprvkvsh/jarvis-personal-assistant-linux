# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Live acceptance run 1f523f8:
- d3.11: "mood check: feeling focused, 4 out of 5" skipped the life log and went straight to Vitalis, so the day's log
  had no mood. It is now a life-log entry (still health: one physical tap) whose copy goes to Vitalis.
- d3.15: "how many minutes of exercise this week?" had no answer. It is a sum over stored entries, by code."""

from __future__ import annotations

from datetime import datetime

import pytest
from tests.daybook.helpers import TZ, click, make_rt, needs_daybook, proposals, reply, say

from personal_assistant.agent.daybook import moodwords, readback, route

NOW = datetime(2026, 12, 24, 19, 0, tzinfo=TZ)  # a Thursday


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("mood check: feeling focused, 4 out of 5", (4, "focused")),
        ("Mood check - 3/5", (3, "3/5")),
        ("mood: low, 2 out of 5", (2, "low")),
        ("my mood: 5 out of 5", (5, "5 out of 5")),
    ],
)
def test_a_rated_mood_check_is_read(text, want):
    assert moodwords.read_check(text) == want
    assert route.classify(text) == "log"


@pytest.mark.parametrize(
    "text",
    [
        "mood check: feeling focused, 4 out of 10",
        "mood check: 7 out of 5",
        "mood check: not good, 4 out of 5",
        "mood check: 4 out of 5 yesterday",
        "mood check: 4 out of 5 and 2 out of 5",
        "mood check: feeling low, 5 out of 5",  # the word and the rating disagree
        "mood check: feeling focused",
        "mood check: 4 out of 5?",
        "mood check: 4 out of 5 then add a task to call Ravi and delete my notes",
        "moody chart rated 4 out of 5",
        "the mood of the room was 4 out of 5",
        "mood " + "4 out of 5 " * 2000,
    ],
)
def test_other_sentences_are_not_a_mood_check(text):
    assert moodwords.read_check(text) is None


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("how many minutes of exercise this week?", ("2026-12-21", "2026-12-24", "this week")),
        ("How many minutes did I exercise today", ("2026-12-24", "2026-12-24", "today")),
        ("how much exercise did I do last week?", ("2026-12-14", "2026-12-20", "last week")),
        ("how long did I work out yesterday?", ("2026-12-23", "2026-12-23", "yesterday")),
    ],
)
def test_the_exercise_question_and_its_days(text, want):
    assert route.exercise_range(text, NOW) == want
    assert route.classify(text) == "query"


@pytest.mark.parametrize(
    "text",
    [
        "how many minutes of exercise should I do this week?",
        "how many minutes of exercise did Ravi do this week?",
        "how much exercise is healthy",
        "how many minutes of deep work this week?",
        "add 30 minutes of exercise this week",
    ],
)
def test_other_questions_are_not_that_sum(text):
    assert route.exercise_range(text, NOW) is None


def test_minutes_count_a_run_logged_in_km_and_say_what_has_none():
    rows = [
        {"type": "exercise.run", "qty": 5, "unit": "km", "attrs": {"minutes": 32}, "status": "live"},
        {"type": "exercise.gym", "qty": 45, "unit": "min", "attrs": {}, "status": "live"},
        {"type": "exercise.swim", "qty": None, "unit": None, "attrs": {}, "status": "live"},
        {"type": "exercise.gym", "qty": 90, "unit": "min", "attrs": {}, "status": "draft"},
        {"type": "work.deep", "qty": 60, "unit": "min", "attrs": {}, "status": "live"},
    ]
    assert readback.exercise_minutes(rows, "this week") == (
        "You logged 77 minutes of exercise this week (3 entries; 1 of them has no minutes)."
    )
    assert readback.exercise_minutes([], "today") == "No exercise is logged for today."
    assert "no minutes given" in readback.exercise_minutes(rows[2:3], "today")


@pytest.mark.anyio
@pytest.mark.enable_socket
@needs_daybook
async def test_the_mood_check_waits_for_one_tap_then_is_in_the_log_and_in_vitalis(tmp_path, srv):
    rt, model, srv, _ = make_rt(tmp_path, srv, purpose=False)
    out = reply(await say(rt, "mood check: feeling focused, 4 out of 5"))
    assert "mood" in out.lower(), out
    assert model.requests == [] and model.other == []
    assert [p["tool"] for p in proposals(rt)] == ["daybook.log_health"]
    await say(rt, "yes")
    assert srv.live() == []  # a typed yes never approves health
    assert (await click(rt)).status == "succeeded"
    assert [(e["type"], e["qty"]) for e in srv.live()] == [("mood", 4.0)]
    assert [(p["target"], p["state"]) for p in srv.projections()] == [("vitalis", "written")]


@pytest.mark.anyio
@pytest.mark.enable_socket
@needs_daybook
async def test_the_weeks_exercise_minutes_come_from_the_log_without_the_model(tmp_path, srv):
    rt, model, srv, _ = make_rt(tmp_path, srv)
    await say(rt, "log a 5 km run this morning, took 32 minutes")
    await say(rt, "yes")
    await say(rt, "hit the gym, 45 minutes")
    await say(rt, "yes")
    out = reply(await say(rt, "how many minutes of exercise this week?"))
    assert "77 minutes" in out, out
    assert model.other == []


@pytest.mark.anyio
@pytest.mark.enable_socket
@needs_daybook
@pytest.mark.parametrize(
    "text", ["mood check: stopped sertraline, 2 out of 5", "mood check: skipped my insulin, 3 out of 5"]
)
async def test_medicine_words_beside_the_rating_are_not_logged_as_a_mood(tmp_path, srv, text):
    rt, model, srv, _ = make_rt(tmp_path, srv, purpose=False)
    await say(rt, text)
    assert proposals(rt) == [] and srv.live() == [] and model.requests == []
