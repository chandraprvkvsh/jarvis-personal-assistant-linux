# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""questions about what Momentum and the life log hold that got a question
back, a guess or only today's part. All data here is made up."""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import date, datetime

import pytest

from personal_assistant.adapters.base import SourceCfg
from personal_assistant.adapters.momentum import MomentumAdapter, cadence
from personal_assistant.agent import app_reads, momentum_reads
from personal_assistant.agent.daybook import readback, route
from personal_assistant.contracts.tools import ToolResult
from personal_assistant.tools.definitions import build_registry

TODAY = date(2026, 12, 27)  # a Sunday
NOW = datetime(2026, 12, 27, 21, 0)


@pytest.mark.parametrize(
    ("text", "what"),
    [
        ("Which tasks are overdue?", "overdue"),
        ("what's overdue", "overdue"),
        ("is anything overdue", "overdue"),
        ("show me my overdue tasks", "overdue"),
        ("What projects am I working on in Momentum?", "projects"),
        ("list my projects", "projects"),
        ("Which habits am I building?", "habits"),
        ("what habits do I have", "habits"),
        ("What did I finish recently in Momentum?", "done"),
        ("what tasks have I completed this week", "done"),
        ("What have I written about myself in Momentum?", "about"),
    ],
)
def test_the_question_reaches_its_read(text, what):
    m = momentum_reads.match(text, TODAY)
    assert m is not None and m.kind == f"mom_{what}"


@pytest.mark.parametrize(
    "text",
    [
        "mark my overdue tasks done",
        "should I drop my overdue tasks",
        "what habits should I build",
        "how do I finish what I start",
        "what did I finish recently in Momentum and what is next",
        "add a project called garden",
    ],
)
def test_writes_and_advice_stay_with_their_paths(text):
    assert momentum_reads.match(text, TODAY) is None


ROWS = [
    {"id": 1, "title": "Return the library book to Kavya", "due_date": "2027-01-01"},
    {"id": 2, "title": "Write the garden plan", "due_date": None},
    {"id": 3, "title": "Book the hall", "due_date": "2026-12-28"},
]


def test_a_question_that_names_a_task_is_answered_from_it():
    said = momentum_reads.named("What do I have to return to Kavya, and by when?", ROWS, TODAY)
    assert said is not None and "library book to Kavya" in said and "due Friday" in said
    assert "Friday" in (momentum_reads.named("When do I need to return the library book?", ROWS, TODAY) or "")


@pytest.mark.parametrize(
    "text",
    ["How do I write a good book?", "what is a garden plan", "Should I return it?", "Why am I so tired of the garden?",
     "return the library book to Kavya", "Do I love Kavya?"],
)  # fmt: skip
def test_a_question_that_only_shares_a_word_is_left_alone(text):
    assert momentum_reads.named(text, ROWS, TODAY) is None


@pytest.fixture
def planner(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    p = tmp_path / "app.db"
    c = sqlite3.connect(p)
    c.executescript(
        """PRAGMA user_version=2;
        CREATE TABLE tasks(id INTEGER PRIMARY KEY,title,next_action,due_date,due_time,priority,estimate_min,status,created_utc,completed_utc);
        CREATE TABLE projects(id INTEGER PRIMARY KEY,title,status);
        CREATE TABLE recurrences(id INTEGER PRIMARY KEY,rrule,dtstart_local,tz,time_mode);
        CREATE TABLE reminders(id INTEGER PRIMARY KEY,title,fire_local,tz,time_mode,recurrence_id,active,created_utc);
        CREATE TABLE reminder_instances(id INTEGER PRIMARY KEY,reminder_id,due_utc,status,snooze_count,delivered_utc);
        CREATE TABLE context_sections(id INTEGER PRIMARY KEY,section,body,updated_utc);
        INSERT INTO tasks(title,due_date,priority,status) VALUES('Old thing','2020-01-02',1,'active'),('Later','2999-01-01',1,'active');
        INSERT INTO tasks(title,status,completed_utc) VALUES('Sent the parcel','done',strftime('%s','now'));
        INSERT INTO projects(title,status) VALUES('Garden','active'),('Shed','done');
        INSERT INTO recurrences VALUES(1,'FREQ=DAILY','2026-12-01T21:00','Asia/Kolkata','floating');
        INSERT INTO reminders(title,recurrence_id,active) VALUES('Play the flute',1,1),('Once',NULL,1);
        INSERT INTO reminder_instances(reminder_id,due_utc,status) VALUES(1,strftime('%s','now'),'acknowledged');
        INSERT INTO context_sections(section,body) VALUES('values','I care about my wife and my garden.'),('energy','');"""
    )
    c.commit()
    c.close()
    return MomentumAdapter(SourceCfg(name="momentum", url="http://127.0.0.1:1", db=p))


def _answer(planner, what, voice=False):
    rows = asyncio.run(planner.records(what))
    q = {"overdue": "what's overdue", "projects": "list my projects", "habits": "what habits do I have",
         "done": "what did I finish recently", "about": "what does momentum know about me"}[what]  # fmt: skip
    m = momentum_reads.match(q, date.today(), voice=voice)
    return m, ToolResult(ok=True, summary="", data=rows)


def test_each_read_is_answered_from_the_database(planner):
    said = {
        w: momentum_reads.render(*_answer(planner, w))
        for w in ("overdue", "projects", "habits", "done", "about")
    }
    assert "Old thing" in said["overdue"] and "Later" not in said["overdue"]
    assert "Garden" in said["projects"] and "Shed" not in said["projects"]
    assert (
        "Play the flute (every day at 21:00, done 1 time this week)" in said["habits"]
        and "Once" not in said["habits"]
    )
    assert "Sent the parcel (today)" in said["done"]
    assert "my garden" in said["about"] and "energy" not in said["about"].lower()


def test_notes_about_oneself_are_not_for_the_model_and_carry_their_category(planner):
    reg = build_registry()
    assert reg.get("momentum.about_me").spec.model_callable is False
    m, res = _answer(planner, "about", voice=True)
    assert "wife" not in momentum_reads.render(m, res)
    # the mark keeps the reply out of what the planner model is given later
    assert app_reads.extra_categories(m, res, False) == ["relationship", "wellbeing_answer"]


def test_cadence_in_words():
    assert cadence("FREQ=WEEKLY;BYDAY=MO,TH", "2026-12-07T07:30") == "every Monday and Thursday at 07:30"
    assert cadence("FREQ=WEEKLY", "2026-12-07T07:30") == "every Monday at 07:30"


def test_the_log_of_a_month_lists_its_days():
    lst = route.listing("What is in my life log this month?", NOW)
    assert lst == {"day": "2026-12-01", "to": "2026-12-27", "kind": "all", "slot": None}
    rows = [
        {"type": "exercise.walk", "qty": 20, "unit": "min", "date": "2026-12-05", "attrs": {}},
        {"type": "food.meal", "date": "2026-12-27", "attrs": {"slot": "lunch"}},
    ]
    said = readback.span_list(rows, lst["day"], lst["to"], TODAY, "all", None)
    assert "walk 20 min" in said and "lunch" in said
    assert route.listing("what did I log last month", NOW)["to"] == "2026-11-30"
    assert route.listing("what did I log today", NOW)["day"] == "2026-12-27"
