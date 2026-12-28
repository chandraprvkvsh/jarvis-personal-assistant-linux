# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""The installed build on a laptop, live model.
- "what's on my list?" reached the model with no lookup: it named a task that does not exist; with the planner down it
  invented eleven; with two tasks saved it said there were none.
- "what did I note about the wifi?" was answered with a remark about undoing notes. The note was saved."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from personal_assistant.agent import app_reads, router
from personal_assistant.agent.daybook import route
from personal_assistant.agent.quality.data_intents import detect
from personal_assistant.contracts.tools import ToolResult

TODAY = date(2026, 12, 24)


@pytest.mark.parametrize(
    "text",
    ["what's on my list?", "whats on my list", "What is on my list", "what's on my to do list", "what's on the to-do list",
     "show me my list", "show my list", "read me my list", "what's left on my list", "what's still on my list",
     "what do I need to do", "what do I have to do?", "what do I still need to get done", "jarvis, what's on my todo list right now"],
)  # fmt: skip
def test_my_list_is_looked_up(text):
    ask = detect(text, TODAY)
    assert ask is not None and ask.parts == ("open_tasks",) and ask.tools == ("momentum.tasks",)


@pytest.mark.parametrize(
    "text", ["what's on my list today?", "what do I need to do today", "what do I have to do today?"]
)
def test_my_list_for_today_is_the_plate(text):
    ask = detect(text, TODAY)
    assert ask is not None and ask.parts[0] == "plate" and ask.day == TODAY


@pytest.mark.parametrize("text", ["what's on my list tomorrow", "what do I have to do tomorrow?"])
def test_my_list_for_another_day(text):
    ask = detect(text, TODAY)
    assert ask is not None and ask.parts == ("due_day",) and ask.day == TODAY + timedelta(days=1)


@pytest.mark.parametrize(
    "text",
    ["what's on my shopping list", "what's on my list of regrets", "what do I need to do to renew my passport",
     "what do I have to do about the visa", "add milk to my list", "put this on my list", "what do I need to do to feel better",
     "clear my list", "what's on my list and email it to Sam", "I'm exhausted, what do I need to do",
     "what do I have to do tomorrow to get the visa"],
)  # fmt: skip
def test_other_lists_and_requests_are_left_alone(text):
    ask = detect(text, TODAY)
    assert ask is None or ask.parts not in (("open_tasks",), ("due_day",))


@pytest.mark.parametrize(
    "text, query",
    [
        ("what did I note about the wifi?", "wifi"),
        ("what did I note down about the office wifi password", "office wifi password"),
        ("what did I write down about Northwind", "northwind"),
        ("what do my notes say about pricing?", "pricing"),
        ("search my notes for wifi", "wifi"),
        ("find my note about the wifi", "wifi"),
    ],
)
def test_a_question_about_my_notes_searches_them(text, query):
    m = app_reads.match(text, TODAY)
    assert m is not None and (m.tool, m.args["query"]) == ("notes.search", query)


@pytest.mark.parametrize(
    "text",
    ["note that the wifi password changed", "delete my note about the wifi", "what did I note", "what did I log about sleep",
     "what did Sam note about the wifi", "what did I note about the wifi and email it to Sam",
     "what did I write about Priya in my notes"],
)  # fmt: skip
def test_other_note_sentences_are_left_alone(text):
    assert app_reads.match(text, TODAY) is None


def _notes(hits, text="what did I note about the wifi?", voice=False):
    m = app_reads.match(text, TODAY, voice=voice)
    assert m is not None
    return app_reads.render(m, ToolResult(ok=True, summary=f"{len(hits)} note passages.", data=hits), False)


def test_the_note_is_read_back():
    hit = {"heading": "Quick note 2026-12-24 20:26", "text": "the office wifi password changed on Tuesday"}
    said = _notes([hit])
    assert "the office wifi password changed on Tuesday" in said and "today" in said


def test_no_note_is_said_plainly_and_private_notes_are_mentioned():
    said = _notes([])
    assert "no note" in said.lower() and "private" in said.lower()


@pytest.mark.parametrize(
    "text, want",
    [
        ("how did I sleep last night?", "how much did I sleep last night?"),
        ("jarvis, how did I sleep", "how much did I sleep last night?"),
        ("How did I sleep this week?", "how much did I sleep this week?"),
        ("how did I sleep through that alarm", None),
        ("how did Sam sleep last night", None),
    ],
)
def test_how_did_i_sleep_reads_the_log(text, want):
    assert route.sleep_question(text) == (want or text)
    if want:
        assert route.classify(want) == "query"


@pytest.mark.parametrize(
    "text, day",
    [
        ("what's my day look like tomorrow?", 25),
        ("what does tomorrow look like?", 25),
        ("what do I have tomorrow?", 25),
        ("what's on my plate on monday?", 28),
    ],
)
def test_a_day_that_is_not_today_is_not_answered_with_today(text, day):
    ask = detect(text, date(2026, 12, 24))
    assert ask is not None and ask.parts == ("plan",) and ask.day == date(2026, 12, day)


@pytest.mark.parametrize("text", ["what's my day look like?", "what do I have today?", "what's on my plate?"])
def test_today_keeps_its_answer(text):
    ask = detect(text, date(2026, 12, 24))
    assert ask is not None and ask.parts == ("plate", "next") and ask.day == date(2026, 12, 24)


@pytest.mark.parametrize(
    "text, title, when",
    [
        ("set a timer for 1 minute", "the timer is up", "2026-12-24T20:46"),
        ("Set a 10 minute timer.", "the timer is up", "2026-12-24T20:55"),
        ("set a timer for 20 minutes for the pasta", "the pasta timer is up", "2026-12-24T21:05"),
        ("set a timer for one hour", "the timer is up", "2026-12-24T21:45"),
    ],
)
def test_a_timer_is_a_reminder(text, title, when):
    now = datetime(2026, 12, 24, 20, 45, tzinfo=ZoneInfo("Asia/Kolkata"))
    m = router.route(text, today=now.date(), now=now)
    assert isinstance(m, router.Match) and m.tool == "momentum.add_reminder"
    assert m.args == {"title": title, "when": when}


@pytest.mark.parametrize(
    "text", ["start the timer", "set a timer for 30 seconds", "set the timer", "start a 25 minute timer"]
)
def test_other_timer_words_are_left_alone(text):
    now = datetime(2026, 12, 24, 20, 45, tzinfo=ZoneInfo("Asia/Kolkata"))
    assert not isinstance(router.route(text, today=now.date(), now=now), router.Match)


@pytest.mark.parametrize(
    "text",
    [
        "turn on the kill switch",
        "Turn the kill switch off.",
        "press the kill switch",
        "where is the kill switch?",
    ],
)
def test_the_kill_switch_has_a_fixed_true_answer(text):
    r = router.route(text, today=TODAY)
    assert isinstance(r, router.Reply) and "pa kill on" in r.text and "can't turn it" in r.text


def test_a_task_about_the_kill_switch_is_still_a_task():
    m = router.route("add a task to test the kill switch", today=TODAY)
    assert isinstance(m, router.Match) and m.tool == "momentum.add_task"
