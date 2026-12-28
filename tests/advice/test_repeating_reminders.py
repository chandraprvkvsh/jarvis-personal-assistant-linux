# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Repeating reminders.

Seen live: "remind me every Monday at 9am to send the weekly report" answered "09:00 has already passed today. Which
day should I remind you?"; "har somvar subah 10 baje team sync yaad dilana" became a ONE-OFF reminder for tomorrow
titled "har somvar team sync"; "... on the 5th of every month" became a task titled "... of every month".

Now: the repeat is read by rules (agent/recur.py), the approval says it in words, and one approval writes a repeating
reminder in the Planner (closed vocabulary: daily, weekdays, weekly on named days, monthly on a day). What cannot be
repeated ("every 2 hours") is refused in plain words and nothing is written.
"""

from __future__ import annotations

import json
from datetime import datetime

import pytest

from personal_assistant import rituals
from personal_assistant.agent import recur, router
from personal_assistant.config import user_tz
from personal_assistant.tools import repeating

from .advice_helpers import NOW, Model, make_adv_rt, reply, say

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def _tool_clock_pinned(monkeypatch):
    from personal_assistant.tools import access

    monkeypatch.setattr(access, "_now", lambda: NOW)
    monkeypatch.setattr(router, "_today_for_words", lambda: NOW.date())


def _rt(tmp_path):
    rt, model = make_adv_rt(tmp_path, model=Model())
    rituals.bind_runtime(rt)

    async def add_repeating_reminder(title, when, repeat):
        rt.env.momentum.reminders.append((title, when, repeat))
        return {"reminder_id": 7, "repeat": repeat, "via": "direct"}

    rt.env.momentum.add_repeating_reminder = add_repeating_reminder
    return rt, model


def acts(rt):
    return [
        {**dict(r), "args": json.loads(r["args_json"])}
        for r in rt.conn.execute(
            "SELECT id, tool, status, args_json FROM actions ORDER BY created_utc, rowid"
        )
    ]


# NOW is Tuesday 2026-12-22 15:00
CASES = [
    (
        "remind me every Monday at 9am to send the weekly report",
        "send the weekly report",
        "2026-12-28T09:00",
        "weekly:MO",
    ),
    ("remind me every day at 7am to meditate", "meditate", "2026-12-23T07:00", "daily"),
    ("remind me to take my vitamins every day at 8 pm", "take my vitamins", "2026-12-22T20:00", "daily"),
    ("remind me daily at 21:30 to lock the door", "lock the door", "2026-12-22T21:30", "daily"),
    ("har somvar subah 10 baje team sync yaad dilana", "team sync", "2026-12-28T10:00", "weekly:MO"),
    ("roz raat 9 baje dawai lena yaad dilana", "dawai lena", "2026-12-22T21:00", "daily"),
    (
        "remind me to pay the electricity bill on the 5th of every month at 10 am",
        "pay the electricity bill",
        "2027-01-05T10:00",
        "monthly:5",
    ),
    (
        "remind me every weekday at 9:30 am to join the standup",
        "join the standup",
        "2026-12-23T09:30",
        "weekdays",
    ),
    (
        "remind me every monday and thursday at 6 pm to go to the gym",
        "go to the gym",
        "2026-12-24T18:00",
        "weekly:MO,TH",
    ),
    ("set a reminder every evening at 7 to call mom", "call mom", "2026-12-22T19:00", "daily"),
    ("remind me every morning at 6 to go for a run", "go for a run", "2026-12-23T06:00", "daily"),
    (
        "remind me every friday at 5pm to submit the timesheet",
        "submit the timesheet",
        "2026-12-25T17:00",
        "weekly:FR",
    ),
    (
        "every sunday at 10 am remind me to water the plants",
        "water the plants",
        "2026-12-27T10:00",
        "weekly:SU",
    ),
    (
        "remind me on tuesdays at 4 pm to review the pipeline",
        "review the pipeline",
        "2026-12-22T16:00",
        "weekly:TU",
    ),
    (
        "remind me on the last day of every month at 6 pm to send invoices",
        "send invoices",
        "2026-12-31T18:00",
        "monthly:-1",
    ),
]


@pytest.mark.parametrize(("text", "title", "when", "repeat"), CASES)
def test_the_repeat_the_time_and_the_title_are_read_by_rules(text, title, when, repeat):
    m = router.route(text, today=NOW.date(), now=NOW)
    assert isinstance(m, router.Match), m
    assert m.tool == "momentum.add_reminder"
    assert m.args == {"title": title, "when": when, "repeat": repeat}


@pytest.mark.parametrize(
    "text",
    [
        "remind me every 2 hours to drink water",
        "remind me every other day at 9 am to water the plants",
        "remind me hourly to stretch",
        "remind me every year on 5 march at 9 am about the anniversary",
        "remind me every 3 weeks at 10 am to back up the laptop",
    ],
)
def test_a_repeat_that_cannot_be_set_is_refused_in_plain_words(text):
    m = router.route(text, today=NOW.date(), now=NOW)
    assert isinstance(m, router.Reply), m
    assert "can't" in m.text and "Nothing was set" in m.text


def test_a_repeat_with_no_time_asks_for_the_time_and_writes_nothing():
    m = router.route("remind me every monday to send the weekly report", today=NOW.date(), now=NOW)
    assert isinstance(m, router.Reply) and "what time" in m.text.lower()
    assert "every Monday" in m.text


@pytest.mark.parametrize(
    "text",
    [
        "remind me to call the bank tomorrow at 4 pm",
        "add a task to water the plants every sunday",
        "what do i do every monday",
        "remind me to read everyday hero at 9 pm",
        "I feel tired every day",
    ],
)
def test_sentences_that_are_not_repeating_reminders_are_left_alone(text):
    assert recur.match(text, NOW.date(), NOW) is None


async def test_one_yes_sets_the_repeating_reminder_and_the_approval_says_the_repeat(tmp_path):
    rt, _m = _rt(tmp_path)
    out = reply(await say(rt, "remind me every Monday at 9am to send the weekly report"))
    assert "every Monday at 9:00 am" in out and "send the weekly report" in out and "Say yes" in out
    assert "2026-12-28T09:00" not in out  # words, never the machine form
    (a,) = acts(rt)
    assert a["status"] == "proposed" and a["args"]["repeat"] == "weekly:MO"
    out = reply(await say(rt, "yes"))
    (a,) = acts(rt)
    assert a["status"] == "succeeded"
    assert rt.env.momentum.reminders == [("send the weekly report", "2026-12-28T09:00", "weekly:MO")]
    assert "every Monday" in out


async def test_a_planner_too_old_for_repeats_is_said_plainly(tmp_path):
    rt, _m = _rt(tmp_path)

    async def old(title, when, repeat):
        return {"reminder_id": 7, "repeat": None, "via": "direct"}

    rt.env.momentum.add_repeating_reminder = old
    await say(rt, "remind me every day at 7am to meditate")
    out = reply(await say(rt, "yes"))
    assert "once" in out and "too old" in out


async def test_a_correction_never_silently_drops_the_repeat(tmp_path):
    rt, _m = _rt(tmp_path)
    await say(rt, "remind me every day at 7am to meditate")
    await say(rt, "actually make that 8")
    live = [
        a
        for a in acts(rt)
        if a["tool"] == "momentum.add_reminder" and a["status"] in {"proposed", "succeeded"}
    ]
    assert all(a["args"].get("repeat") for a in live), live


def test_repeat_words_and_first_occurrence():
    assert repeating.words("weekly:MO,TH") == "every Monday and Thursday"
    assert repeating.words("monthly:-1") == "on the last day of every month"
    assert repeating.words("monthly:22") == "on the 22nd of every month"
    tz = user_tz()
    now = datetime(2026, 12, 23, 20, 50, tzinfo=tz)
    assert repeating.first_occurrence("monthly:31", "09:00", now) == datetime(2026, 12, 31, 9, 0, tzinfo=tz)
    assert repeating.first_occurrence(
        "monthly:30", "09:00", datetime(2027, 1, 31, 9, 0, tzinfo=tz)
    ) == datetime(2027, 3, 30, 9, 0, tzinfo=tz)
    assert repeating.first_occurrence(
        "weekdays", "09:00", datetime(2026, 12, 25, 10, 0, tzinfo=tz)
    ) == datetime(2026, 12, 28, 9, 0, tzinfo=tz)
    with pytest.raises(ValueError):
        repeating.words("hourly")


def test_a_one_off_reminder_approval_is_said_in_words_too():
    m = router.route("remind me to call Rohan tomorrow at 12 pm", today=NOW.date(), now=NOW)
    assert isinstance(m, router.Match)
    from personal_assistant.contracts.tools import ToolResult

    text = router.render(
        m,
        ToolResult(
            ok=True, summary="Awaiting your approval: Add momentum reminder 'call Rohan' at 2026-12-23T12:00"
        ),
        True,
    )
    assert text == "Set a reminder for tomorrow at 12:00 pm: call Rohan?"


class _Mom:
    def __init__(self, tasks, rems=()):
        self._tasks, self._rems = tasks, list(rems)

    async def tasks(self, limit=50):
        return self._tasks

    async def reminders(self):
        return self._rems


class _Env:
    def __init__(self, mom):
        self.momentum = mom


TASKS = [
    {"id": i, "title": t}
    for i, t in enumerate(["call the landlord", "buy printer paper", "call the vendor about the invoice"], 1)
]


async def test_a_task_that_resembles_nothing_is_not_answered_with_unrelated_candidates():
    """Live: "mark the unicorn task as done" -> "Which one: call the landlord; buy printer paper; call the vendor ...?"."""
    m = router.route("mark the unicorn task as done", today=NOW.date(), now=NOW)
    out = await router.resolve(m, _Env(_Mom(TASKS)))
    assert isinstance(out, router.Reply) and "no active task" in out.text and "landlord" not in out.text


async def test_a_really_ambiguous_task_still_gets_the_question():
    m = router.route("mark the call task as done", today=NOW.date(), now=NOW)
    out = await router.resolve(m, _Env(_Mom(TASKS)))
    assert isinstance(out, router.Reply) and out.text.startswith("Which one:") and "landlord" in out.text


async def test_a_reminder_that_resembles_nothing_is_not_answered_with_unrelated_candidates():
    rems = [
        {"id": 1, "title": "drink water", "status": "pending"},
        {"id": 2, "title": "stretch", "status": "pending"},
    ]
    m = router.route("snooze the unicorn reminder by 10 minutes", today=NOW.date(), now=NOW)
    out = await router.resolve(m, _Env(_Mom([], rems)))
    assert isinstance(out, router.Reply) and "no reminder like" in out.text and "water" not in out.text


def test_an_empty_today_card_is_said_in_words():
    from personal_assistant.contracts.tools import ToolResult

    m = router.Match("ops.snapshot", {}, "today")
    out = router.render(
        m,
        ToolResult(
            ok=True, summary="Read the ops board.", data=[{"id": "today", "state": "ok", "items": []}]
        ),
        False,
    )
    assert out == "Nothing with a date is on today's card right now."


# ---- second pass (same run): "daily" / "weekly" / "monthly" as a plain adjective is not a repeat ----
@pytest.mark.parametrize(
    "text",
    [
        "remind me about the daily standup at 10",
        "remind me to review the weekly report at 4pm",
        "remind me tomorrow at 9 to cancel the monthly subscription",
        "remind me in 20 minutes to check the every day deals",
        "remind me at 6pm to read my daily horoscope",
        "remind me at 5 to send our weekly newsletter",
    ],
)
def test_an_adjective_is_not_a_repeat(text):
    assert recur.match(text, NOW.date(), NOW) is None


@pytest.mark.parametrize(
    ("text", "title", "repeat"),
    [
        ("set a daily reminder at 9pm to journal", "journal", "daily"),
        ("daily reminder 6:30am gym", "gym", "daily"),
        ("remind me daily at 8pm to take a walk", "take a walk", "daily"),
        ("remind me every 15th at noon to pay the credit card", "pay the credit card", "monthly:15"),
        (
            "remind me on the 15th every month at noon to pay the credit card",
            "pay the credit card",
            "monthly:15",
        ),
    ],
)
def test_a_real_repeat_next_to_those_words_is_still_read(text, title, repeat):
    m = recur.match(text, NOW.date(), NOW)
    assert isinstance(m, router.Match), m
    assert (m.args["title"], m.args["repeat"]) == (title, repeat)


@pytest.mark.parametrize(
    "text",
    ["remind me every 2nd monday at 9 to pay the maid", "remind me every first friday at 5pm to review OKRs"],
)
def test_the_nth_weekday_of_a_month_is_refused_not_rounded(text):
    out = recur.match(text, NOW.date(), NOW)
    assert isinstance(out, router.Reply) and "Nothing was set" in out.text


def test_three_days_are_listed_with_commas():
    assert repeating.words("weekly:MO,WE,FR") == "every Monday, Wednesday and Friday"
    assert repeating.words("weekly:MO,TH") == "every Monday and Thursday"
    assert repeating.words("weekly:SU") == "every Sunday"


# ---- review pass: words that only look like a repeat ----
@pytest.mark.parametrize(
    "text",
    [
        "remind me to send the quarterly report tomorrow at 9",  # was refused as a repeat that cannot be set
        "remind me at 4pm to pay the yearly subscription",
        "remind me to send quarterly reports to the board at 5pm",
        "remind me to call Roz at 5 pm",  # a name, not the Hinglish "every day"
        "remind me to send weekly updates on Friday at 3pm",
        "My alarm goes off every morning at 6",  # a statement, not a request
        "the reminder app crashes every day at 9",
    ],
)
def test_lookalikes_are_not_repeats(text):
    assert recur.match(text, NOW.date(), NOW) is None


@pytest.mark.parametrize(
    "text",
    [
        "remind me quarterly to file the GST return",
        "remind me every weekend at 10 to call home",
        "remind me twice a week to water the plants",
        "remind me every fortnight to pay the maid",
        "remind me to back up the laptop yearly",
    ],
)
def test_repeats_outside_the_vocabulary_are_refused_not_turned_into_a_one_off(text):
    out = recur.match(text, NOW.date(), NOW)
    assert isinstance(out, router.Reply) and "Nothing was set" in out.text, out


@pytest.mark.parametrize(
    ("text", "title", "clock"),
    [
        (
            "remind me every Monday at 9 to review the night shift roster",
            "review the night shift roster",
            "09:00",
        ),
        ("remind me every day at 8 to send the morning update", "send the morning update", "08:00"),
        ("remind me every day at 7 in the evening to water the plants", "water the plants", "19:00"),
        ("remind me each weekday morning at 8 to check email", "check email", "08:00"),
        ("remind me every day at night to lock the door", "lock the door", "21:00"),
        ("mujhe roz subah 7 baje paani peena yaad dilana", "paani peena", "07:00"),
        ("set an alarm every day at 6 am to wake up", "wake up", "06:00"),
    ],
)
def test_a_day_part_in_the_title_does_not_move_the_clock(text, title, clock):
    m = recur.match(text, NOW.date(), NOW)
    assert isinstance(m, router.Match), m
    assert (m.args["title"], m.args["when"][-5:]) == (title, clock)


@pytest.mark.parametrize(
    ("text", "title", "when"),
    [
        (
            "wake me up every day at 6",
            "wake up",
            "2026-12-24T06:00",
        ),  # a wake-up at a bare hour is in the morning
        ("wake me up every weekday at 5:30", "wake up", "2026-12-24T05:30"),
        ("wake me every day at 9 pm for the night shift", "wake up for the night shift", "2026-12-23T21:00"),
        (
            "i need a reminder every friday at 4pm to send the timesheet",
            "send the timesheet",
            "2026-12-25T16:00",
        ),
        ("please set a reminder every day at 8 am for my medicine", "my medicine", "2026-12-24T08:00"),
    ],
)
def test_wake_ups_and_wordy_requests(text, title, when):
    now = datetime(2026, 12, 23, 20, 0, tzinfo=user_tz())
    m = recur.match(text, now.date(), now)
    assert isinstance(m, router.Match), m
    assert (m.args["title"], m.args["when"]) == (title, when)


@pytest.mark.parametrize(
    "text",
    [
        "make the gym reminder weekly",  # an edit of a reminder that exists: not something these rules can do
        "change the water reminder to daily",
        "turn off the daily water reminder",
        "delete the daily water reminder",
        "stop the reminder every monday",
        "cancel my reminder for every morning",
    ],
)
def test_changing_or_removing_a_reminder_is_not_a_new_repeating_reminder(text):
    assert recur.match(text, NOW.date(), NOW) is None


@pytest.mark.parametrize(
    ("text", "title", "when", "repeat"),
    [
        ("har hafte somvar ko 9 baje meeting yaad dilana", "meeting", "2026-12-28T09:00", "weekly:MO"),
        (
            "remind me every week on friday at 5pm to submit the timesheet",
            "submit the timesheet",
            "2026-12-25T17:00",
            "weekly:FR",
        ),
        ("every monday 9am standup reminder", "standup", "2026-12-28T09:00", "weekly:MO"),
        ("remind me every weeknight at 10 to sleep", "sleep", "2026-12-23T22:00", "weekdays"),
        ("remind me mondays and thursdays at 6pm gym", "gym", "2026-12-24T18:00", "weekly:MO,TH"),
        (
            "har mahine ke aakhri din shaam 6 baje kiraya dena yaad dilana",
            "kiraya dena",
            "2026-12-31T18:00",
            "monthly:-1",
        ),
    ],
)
def test_more_ways_to_say_a_repeat(text, title, when, repeat):
    now = datetime(2026, 12, 23, 20, 0, tzinfo=user_tz())
    m = recur.match(text, now.date(), now)
    assert isinstance(m, router.Match), m
    assert (m.args["title"], m.args["when"], m.args["repeat"]) == (title, when, repeat)
