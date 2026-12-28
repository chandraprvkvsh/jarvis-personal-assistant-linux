# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Typed review of MUL-03, MTH-15, COR-02, COR-07."""

from __future__ import annotations

from datetime import date, datetime

import pytest

from personal_assistant.agent import loop, router
from personal_assistant.config import user_tz
from personal_assistant.tools import extra

from .test_assist_flows import approvals, rt_with, say, text

pytestmark = pytest.mark.anyio


@pytest.mark.parametrize(
    ("said", "want"),
    [
        ("remind me at 9 to take meds and at 10 to sleep", ["2026-12-25T21:00", "2026-12-25T22:00"]),
        ("remind me at 9 am to take meds and at 10 am to sleep", ["2026-12-26T09:00", "2026-12-26T10:00"]),
        (
            "remind me at 9 in the morning to take meds and at 10 to sleep",
            ["2026-12-26T09:00", "2026-12-25T22:00"],
        ),
        (
            "remind me tomorrow at 9 to take meds and tomorrow at 10 to call mom",
            ["2026-12-26T09:00", "2026-12-26T10:00"],
        ),
    ],
)
async def test_a_bare_hour_that_is_over_means_tonight(tmp_path, said, want):
    rt, _mom = rt_with(tmp_path)
    rt.assistant.clock = lambda: datetime(2026, 12, 25, 17, 41, tzinfo=user_tz())
    evs = await say(rt, said)
    assert [a.args["when"] for a in approvals(evs)] == want
    if "T21" in want[0]:
        assert "today at 9 pm" in text(evs)


def test_until_a_month_is_until_its_first_day():
    assert extra._calendar_day("march", date(2026, 12, 25)) == date(2027, 3, 1)
    assert extra._calendar_day("marching", date(2026, 12, 25)) is None


async def test_how_many_weeks_is_counted_by_code(tmp_path, monkeypatch):
    monkeypatch.setattr(extra, "_today", lambda: date(2026, 12, 25))
    assert router.route("how many weeks until march").tool == "ops.days_until"
    rt, _mom = rt_with(tmp_path)
    assert (
        text(await say(rt, "how many weeks until march")) == "9 weeks and 3 days: 66 days, until 2027-03-01."
    )


@pytest.mark.parametrize("said", ["no, I meant the electrician", "that's wrong", "No that is not right"])
def test_a_correction_is_not_asked_to_be_said_again(said):
    line = loop.honest_line(said, frozenset())
    assert line == loop.NOTHING_CORRECTED and "changed nothing" in line


def test_other_requests_keep_the_old_line():
    assert loop.honest_line("add a task to call Rahul", frozenset()) == loop.NOTHING_DONE


def test_a_correction_still_counts_as_asking_for_a_change():
    """The claim guard holds a reply back only then: a second pattern of the same name once switched that off."""
    assert loop.asked_to_write("no wait, it was 20 minutes")
