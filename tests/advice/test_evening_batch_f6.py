# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Typing the three evening answers and then one "yes" saved only the LAST answer; the other two stayed
pending. After the last question the assistant now reads back every pending answer of the review in one message
(numbered); one typed "yes" saves all of them (class A, origin "evening", the user's own typed words), "no 2" drops one,
"change 2 to ..." replaces one, "yes 2" saves only that one. Private (health / relationship) answers are never in the
typed batch. The opening summary no longer says "Focus shield: schema version 1, inbox unread 1"."""

from __future__ import annotations

import json

import pytest

from personal_assistant import rituals
from personal_assistant.rituals.evening import Evenings

from .advice_helpers import Model, make_adv_rt, reply, say

pytestmark = pytest.mark.anyio
A1, A2, A3 = "Shipped the onboarding fix", "Stuck on the pricing page copy", "Tomorrow: finish the cap table"


def _rt(tmp_path):
    rt, model = make_adv_rt(tmp_path, model=Model())
    rituals.bind_runtime(rt)
    return rt, model


def saved(rt):
    return {r[0]: r[1] for r in rt.conn.execute("SELECT question, text FROM rit_evenings")}


def pending(rt):
    return [
        json.loads(r[0])["text"]
        for r in rt.conn.execute(
            "SELECT args_json FROM actions WHERE tool='rituals.evening_answer' AND status='proposed' ORDER BY created_utc, rowid"
        )
    ]


async def _three(rt):
    await say(rt, "start evening review")
    await say(rt, A1)
    await say(rt, A2)
    return reply(await say(rt, A3))


async def test_one_yes_saves_every_pending_answer_of_the_review(tmp_path):
    rt, model = _rt(tmp_path)
    out = await _three(rt)
    for n, text in ((1, A1), (2, A2), (3, A3)):  # one read-back lists all three, numbered
        assert f"{n}." in out and text in out, out
    assert "yes" in out.lower()
    out = reply(await say(rt, "yes"))
    assert saved(rt) == {"well": A1, "open": A2, "letgo": A3}, out
    assert pending(rt) == []
    assert "3" in out and "saved" in out.lower()
    assert model.calls == 0


async def test_no_2_drops_one_answer_and_yes_saves_the_rest(tmp_path):
    rt, _ = _rt(tmp_path)
    await _three(rt)
    out = reply(await say(rt, "no 2"))
    assert A2 in out and pending(rt) == [A1, A3]
    out = reply(await say(rt, "yes"))
    assert saved(rt) == {"well": A1, "letgo": A3}, out


async def test_change_2_replaces_that_answer(tmp_path):
    rt, _ = _rt(tmp_path)
    await _three(rt)
    out = reply(await say(rt, "change 2 to Pricing copy goes to Monday"))
    assert "Pricing copy goes to Monday" in out and pending(rt) == [A1, A3, "Pricing copy goes to Monday"]
    await say(rt, "yes")
    assert saved(rt) == {"well": A1, "open": "Pricing copy goes to Monday", "letgo": A3}


async def test_yes_2_saves_only_that_one(tmp_path):
    rt, _ = _rt(tmp_path)
    await _three(rt)
    await say(rt, "yes 2")
    assert saved(rt) == {"open": A2} and pending(rt) == [A1, A3]


async def test_a_private_answer_is_not_in_the_typed_batch(tmp_path):
    rt, _ = _rt(tmp_path)
    await say(rt, "start evening review")
    await say(rt, A1)
    await say(rt, "my migraine was bad all day")  # health-flavoured: private, screen approval only
    out = reply(await say(rt, A3))
    assert "migraine" not in out
    await say(rt, "yes")
    assert saved(rt) == {"well": A1, "letgo": A3}
    assert pending(rt) == ["my migraine was bad all day"]


async def test_the_single_mid_review_yes_still_works(tmp_path):
    rt, _ = _rt(tmp_path)
    await say(rt, "start evening review")
    await say(rt, A1)
    out = reply(await say(rt, "haan"))
    assert saved(rt) == {"well": A1} and "What is still open" in out


def test_summary_has_no_focus_shield_bookkeeping(tmp_path):
    ev = Evenings.__new__(Evenings)
    text = ev._summary({"focus_shield": {"schema version": 1, "inbox unread": 1}}, [])
    assert "schema version" not in text and "inbox unread" not in text and "Focus shield" not in text


async def test_start_ignores_schema_version_from_the_status_body(tmp_path):
    rt, _ = _rt(tmp_path)

    async def fg(_q):
        return {"schema_version": 1, "inbox_unread": 1, "date": "2026-12-23", "targets": []}

    view = await rituals.bound().evening.start({"focus_shield": fg})
    assert "schema version" not in view["summary"] and "inbox unread" not in view["summary"]
