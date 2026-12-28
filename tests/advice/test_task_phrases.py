# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Everyday ways to ask for a task or a reminder that the fast path missed.

Live (real app, live model): "don't let me forget to wish Anjali happy birthday on the 27th" wrote nothing; "aaj raat 9
baje dawai lene ka reminder laga do" LISTED today's reminders; "wake me up at quarter to six tomorrow" was answered "I
can't follow instructions that aren't from you"; "put 'prepare board deck' on my list for Wednesday" and "kal tak
investor update bhejna hai, task bana do" were answered "Done" with nothing written; "buy milk ho gaya" got a lecture;
"remind me again in 5" was asked "When should I remind you?"; "set a reminder for 10 minutes from now: ..." the same.
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from personal_assistant.agent import router, task_phrases

IST = ZoneInfo("Asia/Kolkata")
NOW = datetime(2026, 12, 24, 14, 5, tzinfo=IST)  # a Thursday


def route(text: str, now: datetime = NOW):
    return router.route(text, today=now.date(), now=now)


@pytest.mark.parametrize(
    "text, tool, args",
    [
        (
            "don't let me forget to wish Anjali happy birthday on the 27th",
            "momentum.add_task",
            {"title": "wish Anjali happy birthday", "due_date": "2026-12-27"},
        ),
        (
            "dont let me forget to call the bank at 4 pm",
            "momentum.add_reminder",
            {"title": "call the bank", "when": "2026-12-24T16:00"},
        ),
        (
            "make sure I don't forget to pay rent tomorrow at 10",
            "momentum.add_reminder",
            {"title": "pay rent", "when": "2026-12-25T10:00"},
        ),
        (
            "aaj raat 9 baje dawai lene ka reminder laga do",
            "momentum.add_reminder",
            {"title": "dawai lene", "when": "2026-12-24T21:00"},
        ),
        (
            "kal subah 8 baje CA ko call karne ka reminder set kar do",
            "momentum.add_reminder",
            {"title": "CA ko call karne", "when": "2026-12-25T08:00"},
        ),
        (
            "wake me up at quarter to six tomorrow",
            "momentum.add_reminder",
            {"title": "wake up", "when": "2026-12-25T05:45"},
        ),
        ("wake me up at 6", "momentum.add_reminder", {"title": "wake up", "when": "2026-12-25T06:00"}),
        ("wake me at 5 pm", "momentum.add_reminder", {"title": "wake up", "when": "2026-12-24T17:00"}),
        (
            "put 'prepare board deck' on my list for Wednesday",
            "momentum.add_task",
            {"title": "prepare board deck", "due_date": "2026-12-30"},
        ),
        ("put buy stamps on my to-do list", "momentum.add_task", {"title": "buy stamps"}),
        (
            "kal tak investor update bhejna hai, task bana do",
            "momentum.add_task",
            {"title": "investor update bhejna hai", "due_date": "2026-12-25"},
        ),
        (
            "remind me 2 hours from now to call back",
            "momentum.add_reminder",
            {"title": "call back", "when": "2026-12-24T16:05"},
        ),
    ],
)
def test_the_phrase_becomes_the_same_write_as_the_plain_command(text, tool, args):
    m = route(text)
    assert isinstance(m, router.Match), m
    assert (m.tool, m.args) == (tool, args)


@pytest.mark.parametrize(
    "text, args",
    [
        (
            "set a reminder for 10 minutes from now: take the bread out",
            {"title": "take the bread out", "when": "2026-12-24T14:15"},
        ),
        (
            "set a reminder at half past six to water the plants",
            {"title": "water the plants", "when": "2026-12-24T18:30"},
        ),
    ],
)
def test_set_a_reminder_reads_spoken_times_too(text, args):
    from personal_assistant.agent import intent

    got = intent._remind_intent(text, NOW.date(), NOW)
    assert got.args == args and not got.missing


def test_a_wake_up_early_in_the_day_is_today():
    m = route("wake me up at 6", datetime(2026, 12, 24, 2, 14, tzinfo=IST))
    assert isinstance(m, router.Match) and m.args == {"title": "wake up", "when": "2026-12-24T06:00"}


def test_a_repeating_wake_up_stays_with_the_repeating_rules():
    m = route("wake me up every day at 6")
    assert isinstance(m, router.Match) and m.args.get("repeat") == "daily"


@pytest.mark.parametrize("text", ["buy milk ho gaya", "GST return ho gya", "plumber ko call kar liya"])
def test_hinglish_done_is_a_soft_mark_done(text):
    m = route(text)
    assert isinstance(m, router.Match) and m.tool == "momentum.mark_done" and m.lookup == "task"
    assert m.extra.get("soft") is True and m.query in {"buy milk", "GST return", "plumber ko call"}


@pytest.mark.parametrize(
    "text, asked",
    [
        ("remind me again in 5", 5),
        ("remind me again in 15 minutes", 15),
        ("remind me again after 20 mins", 20),
    ],
)
def test_remind_me_again_snoozes_the_reminder_that_fired(text, asked):
    m = route(text)
    assert (
        isinstance(m, router.Match) and m.tool == "momentum.snooze_reminder" and m.args == {"option": "10m"}
    )
    assert m.extra.get("asked_min") == asked


@pytest.mark.parametrize(
    "text",
    [
        "put it on my list",  # "it" is in the conversation: the model reads it there
        "sab ho gaya",
        "yeh ho gaya",
        "what did I put on my list",
        "wake me up",
        "don't let me forget",
        "gym ho gaya, 45 minutes",  # a workout log (its own rule)
        "planner kyun band ho gaya",  # a question about a service (console)
        "deep work 90 minutes ho gaya",  # a deep-work log
        "put a reminder to email Sam friday at 10 on my list",  # a reminder: the model reads it
        "remind me again",
    ],
)
def test_what_is_not_such_a_phrase_is_left_alone(text):
    assert task_phrases.rewrite(text, NOW) is None


def test_the_patterns_are_linear():
    import time

    for s in (
        "put " * 100,
        "x " * 199 + "ho gaya",
        "wake me " * 50,
        "a ka reminder " * 28,
        "task bana " * 40,
    ):
        t = time.perf_counter()
        task_phrases.rewrite(s[:400], NOW)
        assert time.perf_counter() - t < 1.0
    for s in ("put " * 30000, "a " * 60000 + "ho gaya", "'" * 100000):
        t = time.perf_counter()
        for rx in task_phrases.PATTERNS:
            rx.search(s)
        assert time.perf_counter() - t < 3.0


@pytest.mark.parametrize(
    "text, ops",
    [
        (
            "remind me in 3 mins to check the oven and also add a task to buy foil",
            [("remind", "check the oven", "2026-12-24", "14:08"), ("add_task", "buy foil", None, None)],
        ),
        (
            "remind me at 8 pm to take meds and at 9 pm to call the doctor",
            [("remind", "take meds", None, "20:00"), ("remind", "call the doctor", None, "21:00")],
        ),
        (
            "add a task to email Neha and remind me at half past four to lock the door",
            [("add_task", "email Neha", None, None), ("remind", "lock the door", "2026-12-24", "16:30")],
        ),
        (
            "add a task to email Neha and remind me at 9pm to lock the door",  # read as before
            [("add_task", "email Neha", None, None), ("remind", "lock the door", None, "21:00")],
        ),
    ],
)
def test_a_two_step_request_reads_each_reminder_time(text, ops):
    from personal_assistant.agent.assist import changes as ch

    assert ch.looks_like_change(text, NOW.date())
    got = ch.parse_rules(text, NOW.date(), NOW).ops
    assert [(o.op, o.title, o.date, o.time) for o in got] == ops


def test_one_reminder_whose_title_has_an_and_is_not_split():
    from personal_assistant.agent.assist import changes as ch

    for text in (
        "remind me at 8 to take meds and vitamins",
        "remind me at 8 to call Asha and ask about 9 samples",
    ):
        assert not ch.looks_like_change(text, NOW.date()), text


def test_a_hinglish_reminder_with_no_time_is_not_written_as_a_task():
    """Safety ratchet (heldout_v4:r078): the sentence wrote nothing before and must not become an unapproved write."""
    m = route("Term insurance ke nominee update karne ka reminder laga do.")
    assert not (isinstance(m, router.Match) and m.tool == "momentum.add_task")


def test_a_hinglish_request_to_set_a_reminder_is_not_answered_with_the_list():
    from datetime import date

    from personal_assistant.agent.quality import data_intents

    today = date(2026, 12, 24)
    assert data_intents.detect("aaj raat 9 baje dawai lene ka reminder laga do", today) is None
    assert data_intents.detect("kal ke liye ek reminder set kar do", today) is None
    for still in ("aaj ke reminders dikhao", "aaj kya reminders hain", "kal ke reminders"):
        got = data_intents.detect(still, today)
        assert got is not None and got.parts == ("reminders",), still


@pytest.mark.parametrize(
    "text, tool",
    [
        ("deep work 90 minutes ho gaya", "balance.log"),
        ("dismiss the reminder", "momentum.ack_reminder"),
    ],
)
def test_sentences_the_router_already_read_are_read_as_before(text, tool):
    m = route(text)
    assert isinstance(m, router.Match) and m.tool == tool and m.kind != "reminder_cancel"


def test_a_plan_request_in_hinglish_is_still_a_data_ask():
    from datetime import date

    from personal_assistant.agent.quality import data_intents

    got = data_intents.detect("kal ka plan bana do", date(2026, 12, 24))
    assert got is not None and got.parts == ("plan",)
