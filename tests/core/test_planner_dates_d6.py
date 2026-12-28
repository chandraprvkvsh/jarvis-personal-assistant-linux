# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""On the planner path the model invented dates ("the deck is overdue since Monday" for a task due
tomorrow). The tool results now carry today's local date and weekday and, per item, the exact ISO due date with its
weekday; a reply sentence that names a date the Planner did not return (today/tomorrow/yesterday/overdue/a weekday/an
ISO or written date) is replaced by the grounded list of what the Planner did return."""

from __future__ import annotations

import json
from datetime import datetime

import pytest

from personal_assistant.agent import date_grounding as dg
from personal_assistant.config import user_tz
from personal_assistant.tools.base import ToolEnv

from .helpers import FakeModel, call_chunks, collect, make_runtime, text_chunks

pytestmark = pytest.mark.anyio
NOW = datetime(2026, 12, 22, 10, 0, tzinfo=user_tz())  # a Tuesday
TASKS = [
    {
        "id": 1,
        "title": "Send the deck",
        "due_date": "2026-12-23",
        "due_time": None,
        "priority": 1,
        "status": "active",
    },
    {
        "id": 2,
        "title": "Pay rent",
        "due_date": "2026-12-20",
        "due_time": None,
        "priority": 2,
        "status": "active",
    },
]


class Mom:
    async def tasks(self, limit: int = 20):
        return [dict(t) for t in TASKS]


def _text(evs):
    return "".join(e.text for e in evs if e.type == "text_delta")


def _rt(tmp_path, reply):
    m = FakeModel(call_chunks("momentum__tasks", ["{}"]), text_chunks(reply))
    rt = make_runtime(tmp_path, m, ToolEnv(momentum=Mom()), clock=lambda: NOW)
    return rt, m


async def test_tool_result_carries_today_and_exact_dates(tmp_path):
    rt, m = _rt(tmp_path, "Send the deck is due tomorrow, 2026-12-23.")
    rt.assistant.quality_hooks = False  # the planner's date grounding is tested
    await collect(rt, "which tasks are due this week?")
    tool_msg = next(x for x in m.requests[1]["messages"] if x["role"] == "tool")["content"]
    assert "2026-12-22" in tool_msg and "Tuesday" in tool_msg
    assert "Wednesday" in tool_msg  # the weekday, next to the ISO date


async def test_wrong_date_sentence_is_replaced_by_the_grounded_list(tmp_path):
    rt, _m = _rt(tmp_path, "Send the deck was overdue since Monday 2026-12-21. Keep going!")
    rt.assistant.quality_hooks = False  # the planner's date grounding is tested
    out = _text(await collect(rt, "which tasks are due this week?"))
    assert "2026-12-21" not in out and "since Monday" not in out
    assert "Send the deck" in out and "2026-12-23" in out and "Pay rent" in out and "2026-12-20" in out
    assert "Keep going!" in out  # a sentence with no date is kept


async def test_correct_dates_are_left_alone(tmp_path):
    reply = "Send the deck is due tomorrow (2026-12-23). Pay rent is overdue since Sunday."
    rt, _m = _rt(tmp_path, reply)
    rt.assistant.quality_hooks = False  # the planner's date grounding is tested
    out = _text(await collect(rt, "which tasks are due this week?"))
    assert reply in out and "From the Planner" not in out


async def test_today_claim_without_a_task_today_is_replaced(tmp_path):
    rt, _m = _rt(tmp_path, "Send the deck is due today.")
    rt.assistant.quality_hooks = False  # the planner's date grounding is tested
    out = _text(await collect(rt, "which tasks are due this week?"))
    assert "due today" not in out and "2026-12-23" in out


def test_unit_ground_reply():
    src = [json.dumps({"data": TASKS})]
    txt, changed = dg.ground_reply("Pay rent is due on 25 December.", src, NOW.date())
    assert changed and "25 December" not in txt and "2026-12-20" in txt
    txt, changed = dg.ground_reply("Pay rent was due on 20 December.", src, NOW.date())
    assert not changed
    txt, changed = dg.ground_reply("No dates here at all.", src, NOW.date())
    assert not changed
