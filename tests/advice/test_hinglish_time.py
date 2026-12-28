# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls
"""Hinglish and relative times for reminders ("6 baje", "shaam ko 7 baje", "kal subah", "do ghante baad")."""

from __future__ import annotations

from datetime import date, datetime

import pytest

from personal_assistant.agent import intent, router
from personal_assistant.config import user_tz

TODAY = date(2026, 12, 22)  # a Tuesday
NOW = datetime(2026, 12, 22, 10, 0, tzinfo=user_tz())


@pytest.mark.parametrize(
    ("text", "title", "due", "clock"),
    [
        ("call Mum 6 baje", "call Mum", "2026-12-22", "18:00"),
        ("shaam ko 7 baje call Mum", "call Mum", "2026-12-22", "19:00"),
        ("call Mum shaam ko 7 baje", "call Mum", "2026-12-22", "19:00"),
        ("subah 8 baje gym jaana", "gym jaana", "2026-12-23", "08:00"),  # 08:00 has passed: the next morning
        ("kal subah Priya ko call", "Priya ko call", "2026-12-23", "09:00"),
        ("kal subah 8 baje Priya ko call", "Priya ko call", "2026-12-23", "08:00"),
        ("kal shaam 5 baje meeting", "meeting", "2026-12-23", "17:00"),
        ("aaj shaam gym", "gym", "2026-12-22", "18:00"),
        ("raat ko 9 baje dawai", "dawai", "2026-12-22", "21:00"),
        ("dopahar 2 baje lunch", "lunch", "2026-12-22", "14:00"),
        ("sade teen baje call Raj", "call Raj", "2026-12-22", "15:30"),
        ("dedh baje call Raj", "call Raj", "2026-12-22", "13:30"),
        ("parso subah 7 baje flight", "flight", "2026-12-24", "07:00"),
        ("do ghante baad Mum ko call", "Mum ko call", "2026-12-22", "12:00"),
        ("Mum ko call do ghante baad", "Mum ko call", "2026-12-22", "12:00"),
        ("call Mum in 2 hours", "call Mum", "2026-12-22", "12:00"),
        ("call Mum in 30 minutes", "call Mum", "2026-12-22", "10:30"),
        ("30 minute baad chai", "chai", "2026-12-22", "10:30"),
        ("aadha ghanta baad chai", "chai", "2026-12-22", "10:30"),
        ("teen ghante baad standup", "standup", "2026-12-22", "13:00"),
    ],
)
def test_hinglish_and_relative_times(text, title, due, clock):
    assert router.split_reminder_when(text, TODAY, NOW) == (title, due, clock)


@pytest.mark.parametrize("text", ["call Mum", "buy milk kal", "ghante ki baat", "baje wala gana sunna"])
def test_no_time_means_no_clock(text):
    assert router.split_reminder_when(text, TODAY, NOW)[2] is None


def test_english_times_are_unchanged():
    assert router.split_reminder_when("call Sam tomorrow at 10", TODAY, NOW) == (
        "call Sam",
        "2026-12-23",
        "10:00",
    )
    assert router.split_reminder_when("email Raj on friday by 4 pm", TODAY, NOW) == (
        "email Raj",
        "2026-12-25",
        "16:00",
    )


def test_the_old_splitter_still_reads_a_day_word():
    # split_when stays what it was; the new function only adds
    assert router.split_when("call Mum kal", TODAY) == ("call Mum", "2026-12-23", None)


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("text", "args"),
    [
        (
            "shaam ko 7 baje mujhe Priya ko call karna yaad dila do",
            {"title": "Priya ko call karna", "when": "2026-12-22T19:00"},
        ),
        ("remind me to call Mum in 2 hours", {"title": "call Mum", "when": "2026-12-22T12:00"}),
        ("mujhe kal subah dawai ke liye yaad dilana", {"title": "dawai ke liye", "when": "2026-12-23T09:00"}),
    ],
)
async def test_classify_reminder_with_these_times(text, args):
    got = await intent.classify(text, today=TODAY, now=NOW)
    assert got.kind == "REMIND" and got.tool == "momentum.add_reminder" and got.missing == ()
    assert dict(got.args) == args


@pytest.mark.anyio
async def test_reminder_without_a_time_asks_one_question():
    got = await intent.classify("mujhe Priya ko call karna yaad dila do", today=TODAY, now=NOW)
    assert got.kind == "REMIND" and got.missing == ("when",)
