"""Spelled numbers 8 to 12, the next reminder that is still ahead, long snoozes and repeating tasks."""

from __future__ import annotations

import time
from datetime import date, datetime, timedelta
from typing import Any

import pytest

from personal_assistant.agent import router
from personal_assistant.config import user_tz
from personal_assistant.contracts.tools import ToolResult

TODAY = date(2026, 12, 25)


@pytest.mark.parametrize(("word", "n"), [("eight", 8), ("nine", 9), ("eleven", 11), ("twelve", 12)])
def test_spelled_numbers(word: str, n: int) -> None:
    assert router.parse_date(f"in {word} days", TODAY) == (TODAY + timedelta(days=n)).isoformat()
    assert router._num_word(word) == float(n)
    now = datetime(2026, 12, 25, 9, 0, tzinfo=user_tz())
    later = now + timedelta(hours=n)
    got = router.split_reminder_when(f"call Ravi in {word} hours", TODAY, now)
    assert got == ("call Ravi", later.date().isoformat(), later.strftime("%H:%M"))


def _next(rows: list[dict[str, Any]]) -> str:
    match = router.route("next reminder")
    assert isinstance(match, router.Match)
    return router.render(match, ToolResult(ok=True, summary="", data=rows), False)


def test_next_reminder_is_never_a_past_one() -> None:
    now = int(time.time())
    past = {"title": "old pill", "due_utc": now - 3600, "status": "fired"}
    ahead = {"title": "standup", "due_utc": now + 3600, "status": "scheduled"}
    said = _next([past, ahead])
    assert "standup" in said and "old pill" not in said
    assert said.endswith(f"{datetime.fromtimestamp(now + 3600, user_tz()):%Z}.")
    assert _next([past]) == "No more reminders today or tomorrow."


@pytest.mark.parametrize("said", ["snooze for 2 days", "snooze my next reminder for 2 weeks"])
def test_long_snooze_is_refused_honestly(said: str) -> None:
    got = router.route(said)
    assert isinstance(got, router.Reply)
    assert "can't snooze for that long" in got.text and "Nothing was changed" in got.text


@pytest.mark.parametrize(
    "said", ["add task pay rent every month", "add task water the plants every other day"]
)
def test_repeating_task_says_it_does_not_repeat(said: str) -> None:
    match = router.route(said, TODAY)
    assert isinstance(match, router.Match) and match.tool == "momentum.add_task"
    for pending in (False, True):
        out = router.render(match, ToolResult(ok=True, summary="Added the task."), pending)
        assert router.NO_TASK_REPEAT in out
    assert router.NO_TASK_REPEAT not in router.render(match, ToolResult(ok=False, summary="Failed."), False)


@pytest.mark.parametrize("said", ["add task pay rent", "add task write the monthly report"])
def test_single_task_gets_no_repeat_note(said: str) -> None:
    match = router.route(said, TODAY)
    assert isinstance(match, router.Match)
    assert "no_repeat" not in match.extra
