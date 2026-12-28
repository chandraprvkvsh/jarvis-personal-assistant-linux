# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Task and reminder language through the turn loop (acceptance defects 1, 2, 3, 7, 8). No model is needed
for any of these: `m.calls == 0` is part of each check. Clock: Tue 2026-12-22 15:00 (advice_helpers.NOW)."""

from __future__ import annotations

import pytest

from personal_assistant.tools.base import ToolEnv

from .advice_helpers import FG, FH, Mom, kinds, make_adv_rt, reply, say

pytestmark = pytest.mark.anyio


class MomP(Mom):
    """The Planner fake priority field."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.rows: list[dict] = []

    async def add_task(self, title, next_action, est, due, priority=None):
        self.added.append(title)
        self.rows.append({"title": title, "due": due, "priority": priority, "next_action": next_action})
        return {"id": 9}


def _rt(tmp_path):
    mom = MomP()
    rt, m = make_adv_rt(tmp_path, "x", env=ToolEnv(momentum=mom, business_hub=FH(), focus_shield=FG()))
    return rt, m, mom


async def _pending(rt):
    return [(p.tool, p.args) for p in await rt.services.approvals.pending()]


# ---- defect 1: the time first
async def test_time_first_reminder_is_proposed_without_a_question(tmp_path):
    rt, m, mom = _rt(tmp_path)
    evs = await say(rt, "remind me at 6 pm today to call the CA about advance tax")
    assert await _pending(rt) == [
        ("momentum.add_reminder", {"title": "call the CA about advance tax", "when": "2026-12-22T18:00"})
    ]
    assert "When should I remind you" not in reply(evs) and "approval_required" in kinds(evs) and m.calls == 0


async def test_date_first_reminder_with_a_month(tmp_path):
    rt, m, mom = _rt(tmp_path)
    await say(rt, "remind me on the 5th of January at 11 am to pay the GST")
    assert await _pending(rt) == [
        ("momentum.add_reminder", {"title": "pay the GST", "when": "2027-01-05T11:00"})
    ]
    assert m.calls == 0


async def test_noisy_spoken_reminder(tmp_path):
    rt, m, mom = _rt(tmp_path)
    await say(rt, "remind me too call ravi at for pm tomorrow", source="voice")
    assert await _pending(rt) == [
        ("momentum.add_reminder", {"title": "call ravi", "when": "2026-12-23T16:00"})
    ]


# ---- defect 2: an unanswered "when?" never leaks into the next reminder
async def test_unanswered_question_does_not_leak_its_title(tmp_path):
    rt, m, mom = _rt(tmp_path)
    assert reply(await say(rt, "remind me to call the CA about advance tax")) == "When should I remind you?"
    await say(rt, "kal subah 9 baje yaad dilana ki gym jaana hai")
    pend = await _pending(rt)
    assert len(pend) == 1 and pend[0][0] == "momentum.add_reminder", pend
    assert "gym" in pend[0][1]["title"] and "CA" not in pend[0][1]["title"], pend
    assert pend[0][1]["when"] == "2026-12-23T09:00"


async def test_an_unrelated_request_drops_the_question(tmp_path):
    rt, m, mom = _rt(tmp_path)
    assert reply(await say(rt, "remind me to call Sam")) == "When should I remind you?"
    await say(rt, "what time is it")
    await say(rt, "at 6")
    assert not [a for t, a in await _pending(rt) if "Sam" in str(a)]


async def test_the_question_is_per_conversation(tmp_path):
    rt, m, mom = _rt(tmp_path)
    assert reply(await say(rt, "remind me to call Sam", cid="a")) == "When should I remind you?"
    await say(rt, "at 6", cid="b")
    assert not [a for t, a in await _pending(rt) if "Sam" in str(a)]


async def test_the_next_turn_still_answers_the_question(tmp_path):
    rt, m, mom = _rt(tmp_path)
    await say(rt, "remind me to call Sam")
    await say(rt, "tomorrow at 9 am")
    assert await _pending(rt) == [
        ("momentum.add_reminder", {"title": "call Sam", "when": "2026-12-23T09:00"})
    ]


# ---- defect 3: dates and priority leave the title
async def test_task_date_and_priority_become_fields(tmp_path):
    rt, m, mom = _rt(tmp_path)
    evs = await say(rt, "add a task to review the pricing page tomorrow, it's high priority")
    pend = await _pending(rt)
    rows = mom.rows or [
        dict(title=a["title"], due=a.get("due_date"), priority=a.get("priority")) for _, a in pend
    ]
    assert rows and rows[0]["title"] == "review the pricing page", (rows, reply(evs))
    assert rows[0]["due"] == "2026-12-23" and rows[0]["priority"] == 1
    assert m.calls == 0


async def test_task_by_weekday_abbreviation(tmp_path):
    rt, m, mom = _rt(tmp_path)
    await say(rt, "add a task: GST filing by Thu")
    pend = await _pending(rt)
    rows = mom.rows or [dict(title=a["title"], due=a.get("due_date")) for _, a in pend]
    assert rows and rows[0]["title"] == "GST filing" and rows[0]["due"] == "2026-12-24"


# ---- defect 8: an impossible time is asked about, nothing is written
@pytest.mark.parametrize(
    "text",
    [
        "remind me at 25:00 to check the server",
        "remind me at 13 pm to check the server",
        "remind me on 31 February to check the server",
        "add a task to check the server on 31 February",
        "kal 25 baje yaad dilana ki server check karna hai",
    ],
)
async def test_impossible_time_asks_and_writes_nothing(tmp_path, text):
    rt, m, mom = _rt(tmp_path)
    evs = await say(rt, text)
    assert "?" in reply(evs), reply(evs)
    assert await _pending(rt) == [] and mom.added == [] and mom.reminders == []
    assert m.calls == 0


async def test_impossible_time_then_a_real_one(tmp_path):
    rt, m, mom = _rt(tmp_path)
    await say(rt, "remind me at 25:00 to check the server")
    await say(rt, "at 11 pm")
    assert await _pending(rt) == [
        ("momentum.add_reminder", {"title": "check the server", "when": "2026-12-22T23:00"})
    ]


# ---- defect 7: a noisy data question is a read of the data, never a model answer from memory
async def test_noisy_plate_question_reads_the_data(tmp_path):
    rt, m, mom = _rt(tmp_path)
    evs = await say(rt, "whats on my plat today")
    assert "Write the investor update" in reply(
        evs
    )  # FakeOpsService's today card: the data, not a model guess
    assert m.calls == 0


async def test_data_questions_use_the_wave16_prefetch_when_present(tmp_path):
    di = pytest.importorskip("personal_assistant.agent.quality.data_intents")
    from datetime import date

    from personal_assistant.agent import nl_when

    for q in (
        "what are my tasks",
        "wat r my tasks",
        "mere tasks dikhao",
        "anything overdue?",
        "what do i have this week",
    ):
        assert di.detect(nl_when.canon_question(q), date(2026, 12, 22)) is not None, q
