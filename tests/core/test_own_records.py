"""The user's own records are read, never made up; two requests in one breath both count."""

from datetime import date, datetime
from zoneinfo import ZoneInfo

import pytest

from personal_assistant.agent import router
from personal_assistant.agent.assist import changes as ch
from personal_assistant.agent.assist.world import World
from personal_assistant.agent.quality import render as R
from personal_assistant.agent.quality.data_intents import detect
from personal_assistant.agent.quality.hook import _typos_fixed

from .helpers import FakeModel, collect, make_runtime, text_chunks

pytestmark = pytest.mark.anyio
TZ = ZoneInfo("Asia/Kolkata")
TODAY = date(2026, 12, 25)
NOW = datetime(2026, 12, 25, 14, 0, tzinfo=TZ)
BOTH = "add a task to buy milk and then remind me to call mom"


def resolved(text, now=NOW):
    ops = ch.parse_rules(text, now.date(), now)
    return ch.resolve(ops.ops, World(now=now, tasks=[]), default_time="10:00")


def test_a_task_and_a_reminder_after_ten_are_both_made():
    res = resolved(BOTH)
    assert [c.tool for c in res.changes] == ["momentum.add_task", "momentum.add_reminder"], res
    assert res.changes[1].args == {"title": "call mom", "when": "2026-12-26T10:00"}
    assert "I picked the time" in res.changes[1].say and not res.notes


def test_before_ten_it_is_still_today():
    res = resolved(BOTH, NOW.replace(hour=8))
    assert res.changes[1].args["when"] == "2026-12-25T10:00"


def test_today_with_no_time_left_asks_for_one():
    res = ch.resolve(
        [ch.Op(op="add_task", title="buy milk"), ch.Op(op="remind", title="call mom", date="2026-12-25")],
        World(now=NOW, tasks=[]),
        default_time="10:00",
    )
    assert len(res.changes) == 1
    assert res.notes == ["What time today should I remind you to call mom? No reminder is set for that yet."]


def test_a_said_time_that_is_over_is_never_moved():
    res = ch.resolve(
        [ch.Op(op="remind", title="call mom", date="2026-12-25", time="10:00")], World(now=NOW, tasks=[])
    )
    assert not res.changes and "already passed" in res.notes[0] and "call mom" in res.notes[0]


@pytest.mark.parametrize(
    "text, parts, title",
    [
        ("what's still pending", ("open_tasks",), ""),
        ("what's left for today", ("due_day", "undated"), ""),
        ("what did I finish today", ("done", "log"), ""),
        ("what did I get done today", ("done", "log"), ""),
        ("is renewing the insurance still pending?", ("about",), "renewing the insurance"),
        ("do I have anything about rent?", ("about",), "rent"),
        ("what decisions have I logged", ("decisions",), ""),
        ("when did I make the fundraising decision", ("decision",), "fundraising"),
        ("why did I decide to hire the contractor?", ("decision",), "hire the contractor"),
    ],
)
def test_questions_about_own_records_are_lookups(text, parts, title):
    ask = detect(text, TODAY)
    assert ask is not None and ask.parts == parts and ask.title == title and ask.tools


@pytest.mark.parametrize(
    "text",
    ["is it still open", "do I have anything today", "mark what I finished today", "what decision should I make",
     "why did I decide", "do I have any deals about rent"],
)  # fmt: skip
def test_other_questions_are_not_taken(text):
    ask = detect(text, TODAY)
    assert ask is None or not set(ask.parts) & {"about", "decision", "decisions", "done"}


@pytest.mark.parametrize(
    "text",
    ["do I have anything on Saturday?", "do I have anything for Friday", "do I have any tasks for next week",
     "is there anything on Tuesday morning", "do I have anything for the 28th", "do I have anything on 28 December",
     "do I have anything on my calendar", "is there anything for me"],
)  # fmt: skip
def test_a_day_or_a_list_is_not_looked_up_as_a_task_name(text):
    """These answered 'I found no open task about "saturday"' while tasks were due that day."""
    assert detect(text, TODAY) is None


def test_my_plate_is_still_the_whole_plate():
    assert detect("do I have anything on my plate", TODAY).parts == ("plate", "next")


@pytest.mark.parametrize("title", ["the friday demo", "12 invoices", "monday newsletter"])
def test_a_title_with_a_day_or_a_number_in_it_is_still_looked_up(title):
    ask = detect(f"do I have anything about {title}", TODAY)
    assert ask is not None and ask.parts == ("about",)


@pytest.mark.parametrize("text", ["waht reminders do i hve", "shwo my taks"])
def test_a_typo_still_finds_the_lookup(text):
    assert detect(_typos_fixed(text), TODAY) is not None


def facts(**kw):
    return R.Facts(today=TODAY, now=NOW, **kw)


def test_a_named_task_is_only_what_the_planner_holds():
    f = facts(tasks=[{"title": "renew the car insurance"}, {"title": "pay rent", "due_date": "2026-12-26"}])
    assert (
        R.s_about(f, "renewing the insurance") == "1 open task about that: renew the car insurance (no date)."
    )
    assert R.s_about(f, "rent") == "1 open task about that: pay rent (tomorrow)."
    assert "no open task about" in R.s_about(f, "passport")


def test_decisions_carry_no_figure_that_was_not_saved():
    row = {"decision": "hire the contractor because the deadline is tight", "confidence": None, "check_back": None,
           "category": "general", "created_utc": int(NOW.timestamp())}  # fmt: skip
    f = facts(decisions=[row, {**row, "decision": "secret thing", "category": "health"}])
    out = R.s_decisions(f)
    assert (
        "hire the contractor" in out and "logged today" in out and "%" not in out and "check back" not in out
    )
    assert "secret" not in out and "1 private one" in out
    assert "deadline is tight" in R.s_decisions(f, "hire the contractor")
    assert "no logged decision about" in R.s_decisions(f, "office move")


def test_the_wake_word_twice_still_reads_the_clock():
    got = router.route("jarvis jarvis what time is it", TODAY, NOW)
    assert isinstance(got, router.Match) and got.tool == "time.now"


async def test_logged_decisions_are_read_without_the_model(tmp_path):
    model = FakeModel(*[text_chunks("Two decisions, confidence 70%.")] * 3)
    rt = make_runtime(tmp_path, model)
    from personal_assistant.rituals import bind_runtime

    svc = bind_runtime(rt)
    assert svc is not None
    svc.decisions.add_decision("drop the Android app", [], None, None)
    out = "".join(e.text for e in await collect(rt, "what decisions have I logged") if e.type == "text_delta")
    assert "drop the Android app" in out and "70%" not in out and not model.requests


async def test_only_question_marks_is_no_request(tmp_path):
    model = FakeModel(text_chunks("Your Business-hub shows 4 deals total."))
    rt = make_runtime(tmp_path, model)
    out = "".join(e.text for e in await collect(rt, "???") if e.type == "text_delta")
    assert "didn't get a request" in out and not model.requests
