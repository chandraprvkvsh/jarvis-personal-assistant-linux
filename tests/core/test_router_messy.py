"""Router: reminders phrased with the time first, ordinal days ("by the 15th"), and short commands (stage V1c)."""

from datetime import date

import pytest

from personal_assistant.agent import router

T = date(2026, 12, 10)  # a Thursday (not the wall-clock date, so the passed-time check does not apply)


def routed(text: str) -> router.Match:
    m = router.route(text, T)
    assert isinstance(m, router.Match), m
    return m


@pytest.mark.parametrize(
    ("text", "title", "when"),
    [
        ("remind me at 4:30 pm to call Priya", "call Priya", "2026-12-10T16:30"),
        ("remind me at 5:45 pm to leave for the airport", "leave for the airport", "2026-12-10T17:45"),
        ("remind me tomorrow at 9:00 to call the dentist", "call the dentist", "2026-12-11T09:00"),
        ("remind me tomorrow at 7:15 am to take the cab", "take the cab", "2026-12-11T07:15"),
    ],
)
def test_remind_me_with_the_time_first_is_a_timed_reminder(text, title, when):
    m = routed(text)
    assert m.tool == "momentum.add_reminder"
    assert (m.args["title"], m.args["when"]) == (title, when)


@pytest.mark.parametrize(
    ("text", "title", "due"),
    [
        ("remind me tomorrow to call Priya", "call Priya", "2026-12-11"),
        ("remind me on Monday to send the deck", "send the deck", "2026-12-14"),
    ],
)
def test_remind_me_with_only_a_day_first_is_a_task(text, title, due):
    m = routed(text)
    assert m.tool == "momentum.add_task"
    assert (m.args["title"], m.args["due_date"]) == (title, due)


@pytest.mark.parametrize(
    ("text", "title", "due"),
    [
        ("add a task to pay the rent by the 15th", "pay the rent", "2026-12-15"),
        ("add a task to renew the insurance on the 22nd", "renew the insurance", "2026-12-22"),
        ("add a task to file the return due the 11th", "file the return", "2026-12-11"),
        (
            "add a task to send the invoice by the 5th",
            "send the invoice",
            "2027-01-05",
        ),  # past this month: next month
        ("add a task to pay the rent by the 31st", "pay the rent", "2026-12-31"),
    ],
)
def test_ordinal_days(text, title, due):
    m = routed(text)
    assert (m.args["title"], m.args["due_date"]) == (title, due)


def test_ordinal_that_is_not_a_date_stays_in_the_title():
    m = routed("add a task to call the 3rd floor receptionist")
    assert "due_date" not in m.args and "3rd" in m.args["title"]


def test_parse_date_ordinals():
    assert router.parse_date("the 15th", T) == "2026-12-15"
    assert router.parse_date("15th", T) == "2026-12-15"
    assert router.parse_date("the 10th", T) == "2026-12-10"
    assert router.parse_date("the 1st", T) == "2027-01-01"
    assert router.parse_date("the 31st", date(2026, 11, 30)) == "2026-12-31"


@pytest.mark.parametrize(
    "text",
    [
        "aaj gym ho gaya, 45 minutes",
        "Aaj gym ho gaya 45 minutes",
        "gym kiya 45 minutes",
        "aaj gym ho gaya, an hour",
    ],
)
def test_hinglish_gym_log(text):
    m = routed(text)
    assert m.tool == "focus_shield.log_life" and m.args["kind"] == "gym" and m.args["minutes"] in (45, 60)


@pytest.mark.parametrize(
    ("text", "minutes"),
    [
        ("ten minutes", 10),
        ("an hour", 60),
        ("forty five minutes", 45),
        ("twenty minutes", 20),
        ("two hours", 120),
        ("half an hour", 30),
    ],
)
def test_parse_duration_number_words(text, minutes):
    assert router.parse_duration(text) == minutes


def test_snooze_with_a_spelled_out_duration():
    m = routed("snooze my reminder for ten minutes")
    assert m.tool == "momentum.snooze_reminder" and m.args["option"] == "10m"
    assert routed("snooze it for an hour").args["option"] == "1h"
