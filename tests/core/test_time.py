"""Dates and times that `nl_when` misread, one table per reader. Friday 25 December 2026, 10:00."""

from __future__ import annotations

from datetime import date, datetime
from types import SimpleNamespace
from typing import Any, cast

import pytest

from personal_assistant.agent import loop, nl_when, router, spoken_when

NOW = datetime(2026, 12, 25, 10, 0)
TODAY = date(2026, 12, 25)

READ = [
    # (said, title, due, clock)
    ("submit the taxes by 30 June", "submit the taxes", "2027-06-30", None),
    ("pay the invoice by 31 December", "pay the invoice", "2026-12-31", None),
    ("order the 50th anniversary cake", "order the 50th anniversary cake", None, None),
    (
        "book a hall for the party on the 50th birthday",
        "book a hall for the party on the 50th birthday",
        None,
        None,
    ),
    ("renew the licence on 29 Feb 2028", "renew the licence", "2028-02-29", None),
    ("take meds quarter to 1 pm", "take meds", "2026-12-25", "12:45"),
    ("take meds quarter to 1", "take meds", "2026-12-25", "12:45"),
    ("take meds at quarter to 12 pm", "take meds", "2026-12-25", "11:45"),
    ("take meds at half past 6 am", "take meds", "2026-12-25", "06:30"),
    ("pay rent in eight days", "pay rent", "2027-01-02", None),
    ("pay rent in 8 days", "pay rent", "2027-01-02", None),
    ("pay rent in twelve weeks", "pay rent", "2027-03-19", None),
    ("tomorrow noon call mom", "call mom", "2026-12-26", "12:00"),
    ("call mom noon tomorrow", "call mom", "2026-12-26", "12:00"),
    ("prepare the noon meeting", "prepare the noon meeting", None, None),
    ("buy cream for sun damage", "buy cream for sun damage", None, None),
    ("book a table for Sun at 8 pm", "book a table", "2026-12-27", "20:00"),
    ("finish the deck by wed", "finish the deck", "2026-12-30", None),
    ("Sunday school prep", "Sunday school prep", None, None),
    ("Monday standup notes", "Monday standup notes", None, None),
    ("Monday standup at 9 am", "standup", "2026-12-28", "09:00"),
    ("Friday pay rent", "pay rent", "2027-01-01", None),
    ("call mom at 4 in the morning", "call mom", "2026-12-25", "04:00"),
    ("call mom at 7:15 in the evening", "call mom", "2026-12-25", "19:15"),
    ("call mom at 9 at night", "call mom", "2026-12-25", "21:00"),
    ("call mom at 2 at night", "call mom", "2026-12-25", "02:00"),
    ("7 in the evening", "", "2026-12-25", "19:00"),
    ("call mom at 4", "call mom", "2026-12-25", "16:00"),
    ("at 5 decorate the hall", "decorate the hall", "2026-12-25", "17:00"),
    # review of #156: a short weekday before another word is still the day
    ("book a cab for Sat dinner at 6 pm", "book a cab dinner", "2026-12-26", "18:00"),
    ("prepare slides for Wed standup", "prepare slides standup", "2026-12-30", None),
    ("buy fruit before Sat lunch", "buy fruit lunch", "2026-12-26", None),
    ("prep for SAT maths", "prep for SAT maths", None, None),
    ("read about cover from sun exposure", "read about cover from sun exposure", None, None),
    # a morning makes the hour am only when it belongs to the clock
    ("review the notes from this morning at 4", "review the notes from this morning", "2026-12-25", "16:00"),
    ("book the Friday midnight show at 5 pm", "book the Friday midnight show", "2026-12-25", "17:00"),
]


@pytest.mark.parametrize(("said", "title", "due", "clock"), READ)
def test_read(said: str, title: str, due: str | None, clock: str | None) -> None:
    w = nl_when.parse(said, NOW, "reminder", today=TODAY)
    assert (w.problem, w.title, w.due, w.clock) == (None, title, due, clock)


MORNING = [
    ("call mom tomorrow morning at 5", "2026-12-26", "05:00"),
    ("tomorrow morning call mom at 5", "2026-12-26", "05:00"),
    ("call mom at 5 this morning", "2026-12-25", "05:00"),
    ("call mom this morning at 5", "2026-12-25", "05:00"),
]


@pytest.mark.parametrize(("said", "due", "clock"), MORNING)
def test_a_morning_that_belongs_to_the_clock(said: str, due: str, clock: str) -> None:
    w = nl_when.parse(said, NOW, "reminder", today=TODAY)
    assert (w.problem, w.due, w.clock) == (None, due, clock)


ASKED = [
    ("renew the licence on 29 Feb", "29 February 2028, or 28 February 2027"),
    ("renew the licence on 30 Feb", "February has no 30th"),
    ("call mom tomorrow midnight", "start of tomorrow"),
    ("pay rent on the 32nd", "No month has a 32nd"),
    ("pay rent the 45th at 5 pm", "No month has a 45th"),
    ("call mom by 30", "isn't a time on the clock"),
]


@pytest.mark.parametrize(("said", "question"), ASKED)
def test_asked_not_guessed(said: str, question: str) -> None:
    w = nl_when.parse(said, NOW, "reminder", today=TODAY)
    assert question in (w.problem or "")
    assert (w.due, w.clock) == (None, None)


def test_question_keeps_the_title() -> None:
    m = router._remind_any("call mom tomorrow midnight", TODAY, NOW)
    assert isinstance(m, router.Reply)
    assert m.pending_title == "call mom"


def test_task_by_a_date() -> None:
    m = router._task_match("submit the taxes by 30 June", TODAY)
    assert isinstance(m, router.Match)
    assert m.args == {"title": "submit the taxes", "due_date": "2027-06-30"}


SPOKEN = [
    ("quarter to 12 pm", "at 11:45 am"),
    ("quarter to 12 am", "at 11:45 pm"),
    ("quarter to 1 pm", "at 12:45 pm"),
    ("quarter to 5", "at 4:45"),
    ("half past 12 pm", "at 12:30 pm"),
]


@pytest.mark.parametrize(("said", "out"), SPOKEN)
def test_spoken_quarter(said: str, out: str) -> None:
    assert spoken_when.tidy(said) == out


ANSWERS = [
    ("7", ("Is that 7 am or 7 pm? Please say the whole time, like 7 pm.", "")),
    ("7:30", ("Is that 7:30 am or 7:30 pm? Please say the whole time, like 7:30 pm.", "")),
    ("19:30", ("", "2026-12-25T19:30")),
    ("45", ("45 isn't a time on the clock. What time should I use?", "")),
    ("7 pm", ("", "2026-12-25T19:00")),
    ("7 in the evening", ("", "2026-12-25T19:00")),
    ("add milk to the list", None),
]


@pytest.mark.parametrize(("said", "answer"), ANSWERS)
def test_answer_to_when(said: str, answer: tuple[str, str] | None) -> None:
    assert loop.Assistant._when_answer(cast(Any, SimpleNamespace(clock=lambda: NOW)), said) == answer
