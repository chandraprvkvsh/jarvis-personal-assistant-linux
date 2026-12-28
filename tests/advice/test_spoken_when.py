# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Times as people say them in a reminder.

Seen (router probe on main with merged, Thursday 14, 05): "remind me in an hour and a half to stretch" was set
for one hour with the title "and a half to stretch"; "in 1 hour 30 minutes" the same; "at half past six", "at seven",
"at 7ish", "at quarter to five", "at 1630", "in two and a half hours", "in a couple of hours" became an undated task
whose title held the time; "at 4.30 pm" answered "'30 pm' isn't a time"; "5 minutes before 4 pm" was set for 4 pm;
"at 8" at 2 pm answered "08:00 has already passed today" though 8 pm was still ahead; "at midnight" the same;
"remind me yesterday at 5 to call mom" was set for today with the title "yesterday to call mom".
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from personal_assistant.agent import router, spoken_when

NOW = datetime(2026, 12, 24, 14, 5, tzinfo=ZoneInfo("Asia/Kolkata"))  # a Thursday


def route(text: str):
    return router.route(text, today=NOW.date(), now=NOW)


@pytest.mark.parametrize(
    "text, title, when",
    [
        ("remind me in an hour and a half to stretch", "stretch", "2026-12-24T15:35"),
        ("remind me in 1 hour 30 minutes to stretch", "stretch", "2026-12-24T15:35"),
        ("remind me in 1 hour and 15 mins to stretch", "stretch", "2026-12-24T15:20"),
        ("remind me in two and a half hours to stretch", "stretch", "2026-12-24T16:35"),
        ("remind me in a couple of hours to call back", "call back", "2026-12-24T16:05"),
        ("remind me in 90 seconds to flip the dosa", "flip the dosa", "2026-12-24T14:07"),
        ("remind me at half past six to water the plants", "water the plants", "2026-12-24T18:30"),
        ("remind me at quarter to five to leave", "leave", "2026-12-24T16:45"),
        (
            "remind me at half past 6 in the evening to water the plants",
            "water the plants",
            "2026-12-24T18:30",
        ),
        ("remind me tomorrow at quarter to 1 to eat", "eat", "2026-12-25T12:45"),
        ("remind me tomorrow at seven to call dad", "call dad", "2026-12-25T07:00"),
        ("remind me at 7ish tomorrow to call dad", "call dad", "2026-12-25T07:00"),
        ("uh remind me um at like five ish to call dad", "call dad", "2026-12-24T17:00"),
        ("remind me at half past seven tomorrow to leave", "leave", "2026-12-25T07:30"),
        ("remind me at 1630 to call the CA", "call the CA", "2026-12-24T16:30"),
        ("remind me at 4.30 pm to call the CA", "call the CA", "2026-12-24T16:30"),
        ("remind me 5 minutes before 4 pm to join the call", "join the call", "2026-12-24T15:55"),
        ("remind me at midnight to sleep", "sleep", "2026-12-25T00:00"),
        ("remind me end of day to send the report", "send the report", "2026-12-24T17:00"),
        ("remind me first thing tomorrow to email Ravi", "email Ravi", "2026-12-25T09:00"),
        ("remind me on Christmas at 10 to call grandma", "call grandma", "2026-12-25T10:00"),
    ],
)
def test_spoken_times_are_read(text, title, when):
    m = route(text)
    assert isinstance(m, router.Match), m
    assert (m.tool, m.args) == ("momentum.add_reminder", {"title": title, "when": when})


@pytest.mark.parametrize(
    "text",
    [
        "remind me yesterday at 5 to call mom",
        "remind me last Monday to call the bank",
        "remind me to call mom yesterday",
    ],
)
def test_a_day_that_is_over_is_asked_about_and_never_set_for_today(text):
    r = route(text)
    assert isinstance(r, router.Reply) and "already passed" in r.text and "Which day" in r.text


@pytest.mark.parametrize(
    "text, hint",
    [
        ("remind me at 8 to take meds", "Do you mean 8 pm today, or another day?"),
        ("remind me to take meds at 8", "Do you mean 8 pm today, or another day?"),
        ("remind me at seven to call dad", "Do you mean 7 pm today, or another day?"),
        ("remind me at half past seven to leave", "Do you mean 7 pm today, or another day?"),
        (
            "remind me at 8 am to take meds",
            "Which day should I remind you?",
        ),  # said "am": the evening is not offered
        ("remind me at 08:00 to take meds", "Which day should I remind you?"),
        (
            "remind me at 2 to call the bank",
            "Which day should I remind you?",
        ),  # 2 is 14:00 (working hours): over
    ],
)
def test_a_bare_morning_hour_that_is_over_is_asked_about_with_the_evening_offered(text, hint):
    """Never assumed: tests/core/test_router_v2.py pins "asks which day" for "at 10" said at 6 pm."""
    r = route(text)
    assert isinstance(r, router.Reply) and "has already passed today" in r.text and r.text.endswith(hint), r


def test_an_afternoon_hour_still_ahead_is_set():
    r = route("remind me at 3 to call the bank")
    assert isinstance(r, router.Match) and r.args["when"] == "2026-12-24T15:00"


@pytest.mark.parametrize(
    "text",
    [
        "send the report I promised yesterday",
        "call the half past club",
        "buy a seven seater",
        "study for an hour and a half",  # a duration with no "in": not a delay
        "review the 2030 plan",
        "ask about version 4.30",
        "one to one with Priya",
    ],
)
def test_titles_are_left_alone(text):
    assert spoken_when.tidy(text, NOW) == text and spoken_when.day_is_over(text) is False


def test_the_patterns_are_linear():
    import time

    for s in (
        "at " * 30000,
        "in a " * 30000,
        "half past " * 20000,
        "1 hour " * 30000,
        "seven " * 30000,
        "9 " * 40000,
    ):
        t = time.perf_counter()
        spoken_when.tidy(s, NOW)
        spoken_when.day_is_over(s)
        assert time.perf_counter() - t < 2.0


def test_a_hinglish_repeating_reminder_keeps_no_particle_in_its_title():
    m = route("har somvar subah 10 baje team meeting ka reminder")
    assert isinstance(m, router.Match) and m.args == {
        "title": "team meeting",
        "when": "2026-12-28T10:00",
        "repeat": "weekly:MO",
    }


@pytest.mark.parametrize(
    "text, level, query",
    [
        ("bump the investor update to p1", 1, "investor update"),
        ("make the GST return a P2", 2, "GST return"),
        ("set buy milk to priority 3", 3, "buy milk"),
    ],
)
def test_a_priority_said_as_a_number(text, level, query):
    m = route(text)
    assert isinstance(m, router.Match) and (m.tool, m.args, m.query) == (
        "momentum.set_task_priority",
        {"priority": level},
        query,
    )


@pytest.mark.parametrize(
    "text", ["move the meeting to 3", "set the alarm to 1", "put it at p1", "make it a p2"]
)
def test_a_time_or_a_pronoun_is_not_a_priority(text):
    m = route(text)
    assert not (isinstance(m, router.Match) and m.tool == "momentum.set_task_priority")
