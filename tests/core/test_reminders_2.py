# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Catalogue rows REM-05, REM-19, REM-20 and REM-28."""

from __future__ import annotations

import time
from datetime import date, datetime
from types import SimpleNamespace
from uuid import uuid4

import pytest

from personal_assistant.agent import router
from personal_assistant.agent.loop import EVENING_WAIT_S, Assistant
from personal_assistant.config import user_tz
from personal_assistant.contracts.tools import RiskTier
from personal_assistant.tools.base import ToolEnv

from .helpers import collect, make_runtime

pytestmark = pytest.mark.anyio


class Env:
    def __init__(self, rows):
        class Mom:
            async def reminders(self):
                return list(rows)

        self.momentum = Mom()


def row(rid, title, ago=-3600, repeats=False):
    return {"id": rid, "reminder_id": rid, "title": title, "due_utc": int(time.time() - ago), "status": "pending",
            "repeats": repeats}  # fmt: skip


async def test_a_bare_done_acknowledges_the_reminder_that_just_fired():
    res = await router.bare_done("Done.", Env([row(4, "stand up", ago=60)]))
    assert (
        isinstance(res, router.Match)
        and res.tool == "momentum.ack_reminder"
        and res.args == {"instance_id": 4}
    )


@pytest.mark.parametrize("rows", [[], [row(4, "stand up")], [row(4, "stand up", ago=3 * 3600)]])
async def test_a_bare_done_with_nothing_just_fired_is_left_alone(rows):
    assert await router.bare_done("done", Env(rows)) is None


async def test_more_than_the_bare_word_is_left_alone():
    assert await router.bare_done("done with the invoice task", Env([row(4, "stand up", ago=60)])) is None


def test_an_alarm_is_a_reminder_called_alarm():
    now = datetime(2026, 12, 25, 6, 0, tzinfo=user_tz())
    m = router.route("set an alarm for 7 am", date(2026, 12, 25), now)
    assert isinstance(m, router.Match) and m.tool == "momentum.add_reminder"
    assert m.args == {"title": "alarm", "when": "2026-12-25T07:00"}


async def cancel(text, rows):
    m = router.route(text)
    assert isinstance(m, router.Match) and m.kind == "reminder_cancel", m
    return await router.resolve(m, Env(rows))


async def test_a_shared_common_verb_offers_no_wrong_reminders():
    res = await cancel("delete the reminder to call the bank", [row(1, "call mom"), row(2, "take a walk")])
    assert isinstance(res, router.Reply) and "no reminder like" in res.text and "mom" not in res.text


async def test_daily_names_the_repeating_reminder():
    rows = [row(1, "take a walk", repeats=True), row(2, "wake up"), row(3, "Start: call the accountant")]
    res = await cancel("stop the daily walk reminder", rows)
    assert (
        isinstance(res, router.Reply)
        and "'take a walk' repeats" in res.text
        and "Nothing was changed" in res.text
    )


async def test_the_full_title_wins_over_the_word_daily():
    rows = [row(1, "daily report"), row(2, "weekly report", repeats=True)]
    res = await cancel("cancel the daily report reminder", rows)
    assert isinstance(res, router.Match) and res.args == {"instance_id": 1}


@pytest.mark.parametrize(
    ("said", "when"),
    [
        ("10 minutes", "06:10"),
        ("2 hours", "08:00"),
        ("half an hour", "06:30"),
        ("1 hour 30 minutes", "07:30"),
        ("1 hour, 30 minutes", "07:30"),
        ("1 hour and 30 minutes", "07:30"),
        ("one hour thirty minutes", "07:30"),
        ("one hour forty minutes", "07:40"),
        ("1.5 hours", "07:30"),
        ("0.5 hours", "06:30"),
        ("1.5 hours from now", "07:30"),
    ],
)
def test_an_alarm_for_a_duration_counts_from_now(said, when):
    now = datetime(2026, 12, 25, 6, 0, tzinfo=user_tz())
    m = router.route(f"set an alarm for {said}", date(2026, 12, 25), now)
    assert isinstance(m, router.Match) and m.args == {"title": "alarm", "when": f"2026-12-25T{when}"}


@pytest.mark.parametrize("text", ["set an alarm for 6 am each day", "set an alarm for 7 am on Mondays"])
def test_a_repeating_alarm_is_never_made_a_one_off(text):
    assert router._alarm(text, date(2026, 12, 25), datetime(2026, 12, 25, 5, 0, tzinfo=user_tz())) is None


async def test_a_bare_done_after_a_question_is_left_alone():
    env = Env([row(4, "stand up", ago=60)])
    assert await router.bare_done("done", env, "Shall I send it?") is None
    assert await router.bare_done("done", env, "Remind you to call mom at 5? Say yes to set it.") is None
    assert await router.bare_done("done", env, "Shall I mark it done? Nothing is changed yet.") is None
    assert await router.bare_done("done", env, "Reminder: stand up.") is not None


def test_an_expired_review_no_longer_waits():
    now = time.monotonic()
    loop = SimpleNamespace(_evening_wait={"new": ([], now), "old": ([], now - EVENING_WAIT_S - 1)})
    assert Assistant._review_waiting(loop, "new")
    assert not Assistant._review_waiting(loop, "old")
    assert not Assistant._review_waiting(loop, "none")


@pytest.mark.parametrize("cid", ["c", "other"])
async def test_a_bare_done_is_left_alone_while_a_card_of_this_conversation_waits(tmp_path, cid):
    env = ToolEnv(momentum=Env([row(4, "stand up", ago=60)]).momentum)
    acked = []

    async def ack(instance_id):
        acked.append(instance_id)
        return {"ok": True}

    env.momentum.ack = ack
    rt = make_runtime(tmp_path, None, env)
    a = rt.assistant
    a._ensure_conv(cid, "t")
    a.store.create(uuid4(), cid, "momentum.add_task", {"title": "x"}, "p", RiskTier.CONFIRM, "proposed")
    assert a._card_waiting(cid) and not a._card_waiting("third")
    await collect(rt, "done", cid="c")
    assert acked == ([4] if cid == "other" else [])
