# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""At 02:12, "remind me at 02:15 today" was proposed for 14:15.

A clock without am/pm and an hour of 1-6 was always read as the afternoon ("a bare hour is a working hour"), even when
it was written the 24-hour way ("02:15", leading zero) and even when the morning time was still ahead today. Now:
- "HH:MM" with a leading zero (and any hour of 0 or 13-23) is a 24-hour time, taken as written;
- a bare 1-6 whose morning time is still ahead today means that one (the nearest one coming), not the afternoon;
- the approval question reads the interpreted time back ("... for today at 2:15 am ...") before anything is saved.
"""

from __future__ import annotations

from datetime import datetime

import pytest

from personal_assistant.agent import router
from personal_assistant.config import user_tz


def at(h: int, m: int = 0) -> datetime:
    return datetime(2026, 12, 24, h, m, tzinfo=user_tz())


def when(text: str, now: datetime):
    m = router.route(text, today=now.date(), now=now)
    return m.args.get("when") if isinstance(m, router.Match) else m


@pytest.mark.parametrize(
    "text",
    [
        "remind me at 02:15 today to stretch",
        "remind me at 02:15 to stretch",
        "remind me to stretch at 02:15 today",
    ],
)
def test_a_leading_zero_clock_is_a_24_hour_time_and_still_ahead_today(text):
    assert when(text, at(2, 12)) == "2026-12-24T02:15"


def test_a_leading_zero_clock_is_never_moved_to_the_afternoon():
    assert when("remind me tomorrow at 06:30 to stretch", at(15)) == "2026-12-25T06:30"
    assert when("remind me tomorrow at 03:05 to stretch", at(15)) == "2026-12-25T03:05"
    got = when("remind me at 02:15 today to stretch", at(15))  # already gone: a question, never 14:15
    assert isinstance(got, router.Reply) and "02:15 has already passed today" in got.text


@pytest.mark.parametrize(
    ("text", "now", "want"),
    [
        ("remind me at 2:15 today to stretch", at(2, 12), "2026-12-24T02:15"),
        ("remind me at 5 to stretch", at(2, 12), "2026-12-24T05:00"),
        ("remind me at 2 to stretch", at(1, 30), "2026-12-24T02:00"),
        # the morning one is gone: the afternoon, as before
        ("remind me at 2:15 today to stretch", at(2, 16), "2026-12-24T14:15"),
        ("remind me at 2 to stretch", at(10), "2026-12-24T14:00"),
        ("remind me at 5 to stretch", at(9), "2026-12-24T17:00"),
        # another day: a bare hour is a working hour, as before
        ("remind me tomorrow at 2 to stretch", at(1), "2026-12-25T14:00"),
        # am / pm said: unchanged
        ("remind me at 2:15 pm to stretch", at(2, 12), "2026-12-24T14:15"),
        ("remind me at 2:15 am to stretch", at(2, 12), "2026-12-24T02:15"),
        ("remind me at 14:15 to stretch", at(2, 12), "2026-12-24T14:15"),
        ("remind me at 9 to stretch", at(2, 12), "2026-12-24T09:00"),
    ],
)
def test_a_bare_early_hour_means_the_nearest_one_still_coming_today(text, now, want):
    assert when(text, now) == want


def test_parse_clock_takes_a_leading_zero_as_written():
    assert router.parse_clock("at 02:15") == "02:15" and router.parse_clock("by 06:00") == "06:00"
    assert router.parse_clock("at 2:15") == "14:15" and router.parse_clock("at 4") == "16:00"  # unchanged


def test_the_interpreted_time_is_read_back_before_saving(monkeypatch):
    monkeypatch.setattr(router, "_today_for_words", lambda: at(2, 12).date())
    m = router.route("remind me at 02:15 today to stretch", today=at(2, 12).date(), now=at(2, 12))
    assert router.reminder_words(m.args) == "Set a reminder for today at 2:15 am: stretch?"
    from personal_assistant.agent.policy import OWNER_ONLY_VOICE
    from personal_assistant.contracts.tools import RiskTier
    from personal_assistant.tools.definitions import build_registry

    spec = build_registry().get("momentum.add_reminder").spec
    assert spec.tier == RiskTier.CONFIRM and "momentum.add_reminder" in OWNER_ONLY_VOICE  # asked, then saved
