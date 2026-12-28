# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""A typed "yes" never approved anything although replies said "Say yes to save it"; the evening "yes"
was taken as the next answer and saved nothing.

Rule now: in typed chat a plain "yes" / "haan" / "ok save it" approves ONLY a pending class-A action ("say yes" class,
policy.voice_class) proposed in the immediately preceding turn of the SAME conversation, and only when it is the single
one; with several, the reply lists them by number ("yes 2" picks one). Never a health, relationship or class-B action:
those keep the screen / typed-code rule, and the reply says so.
"""

from __future__ import annotations

import json
from uuid import UUID, uuid4

import pytest

from personal_assistant import rituals
from personal_assistant.contracts.tools import RiskTier

from .advice_helpers import Model, make_adv_rt, reply, say

pytestmark = pytest.mark.anyio


@pytest.fixture(autouse=True)
def _tool_clock_pinned(monkeypatch):
    """The assistant clock is pinned to NOW  but the reminder tool's "already passed" check read the
    wall clock, so "tomorrow at 4 pm" failed once 2026-12-23 16:00 went by (a time bomb). Same frozen time for both."""
    from personal_assistant.tools import access

    from .advice_helpers import NOW

    monkeypatch.setattr(access, "_now", lambda: NOW)


def _rt(tmp_path):
    rt, model = make_adv_rt(tmp_path, model=Model())
    rituals.bind_runtime(rt)
    return rt, model


def acts(rt):
    return [
        dict(r)
        for r in rt.conn.execute(
            "SELECT id, tool, status, args_json FROM actions ORDER BY created_utc, rowid"
        )
    ]


async def test_typed_yes_approves_the_reminder_just_proposed(tmp_path):
    rt, _m = _rt(tmp_path)
    out = reply(await say(rt, "remind me to call the bank tomorrow at 4 pm"))
    assert "Say yes" in out
    out = reply(await say(rt, "yes"))
    a = acts(rt)
    assert [x["status"] for x in a] == ["succeeded"], a
    assert "set" in out.lower() or "done" in out.lower()


@pytest.mark.parametrize("word", ["Yes", "haan", "ok save it", "yes please", "Haan ji"])
async def test_yes_variants(tmp_path, word):
    rt, _m = _rt(tmp_path)
    await say(rt, "remind me to call the bank tomorrow at 4 pm")
    await say(rt, word)
    assert [x["status"] for x in acts(rt)] == ["succeeded"]


async def test_yes_replayed_does_nothing_more(tmp_path):
    rt, _m = _rt(tmp_path)
    await say(rt, "remind me to call the bank tomorrow at 4 pm")
    await say(rt, "yes")
    out = reply(await say(rt, "yes"))
    assert [x["status"] for x in acts(rt)] == ["succeeded"]
    assert "nothing" in out.lower()


async def test_yes_in_another_conversation_is_denied(tmp_path):
    rt, _m = _rt(tmp_path)
    await say(rt, "remind me to call the bank tomorrow at 4 pm", cid="a")
    out = reply(await say(rt, "yes", cid="b"))
    assert [x["status"] for x in acts(rt)] == ["proposed"]
    assert "nothing" in out.lower()


async def test_yes_two_turns_later_is_denied(tmp_path):
    rt, _m = _rt(tmp_path)
    await say(rt, "remind me to call the bank tomorrow at 4 pm")
    await say(rt, "what time is it")
    await say(rt, "yes")
    assert [x["status"] for x in acts(rt)] == ["proposed"]


async def test_health_log_is_never_approved_by_a_typed_yes(tmp_path):
    rt, _m = _rt(tmp_path)
    await say(rt, "log sleep 6 hours")
    pend = [x for x in acts(rt) if x["status"] == "proposed"]
    if not pend:
        pytest.skip("this router did not propose a health log here")
    out = reply(await say(rt, "yes"))
    assert all(x["status"] == "proposed" for x in acts(rt))
    assert "screen" in out.lower()


async def test_evening_yes_saves_the_answer_instead_of_answering_the_next_question(tmp_path):
    rt, _m = _rt(tmp_path)
    await say(rt, "wrap up my day")
    out = reply(await say(rt, "closed the loop with the vendor"))
    assert "Say yes to save it" in out
    out = reply(await say(rt, "yes"))
    a = acts(rt)
    assert [x["tool"] for x in a] == ["rituals.evening_answer"] and a[0]["status"] == "succeeded", a
    row = rt.conn.execute("SELECT question, text FROM rit_evenings").fetchone()
    assert tuple(row) == ("well", "closed the loop with the vendor")
    assert "What is still open" in out  # the review goes on with the same next question
    await say(rt, "the pricing page")
    assert json.loads(acts(rt)[-1]["args_json"])["question"] == "open"


async def test_reply_for_a_class_b_proposal_in_text_does_not_promise_a_spoken_confirm(tmp_path):
    rt, _m = _rt(tmp_path)
    out = reply(await say(rt, "capture this note: call the vendor about pricing", source="text"))
    assert "I will ask you to confirm" not in out


async def test_a_spoken_yes_that_cannot_approve_says_so_and_approves_nothing(tmp_path):
    """The spoken approval was refused ("another app is using the microphone"), the user said
    "Yes, do it", and the model answered "I can't set reminders" with the card still waiting."""
    rt, m = _rt(tmp_path)
    await say(rt, "remind me to call the bank tomorrow at 4 pm")
    before = len(m.requests)
    out = reply(await say(rt, "Yes, do it.", source="voice"))
    assert "waiting for you on the screen" in out and len(m.requests) == before
    assert [x["status"] for x in acts(rt)] == ["proposed"]


async def test_a_spoken_yes_with_nothing_waiting_is_an_ordinary_turn(tmp_path):
    rt, _m = _rt(tmp_path)
    out = reply(await say(rt, "Yes, do it.", source="voice"))
    assert "on the screen" not in out


async def _two_waiting(rt, monkeypatch, covered):
    """One turn that proposed two reminders; `covered` says which titles their previews show in full."""
    asst = rt.assistant
    await say(rt, "remind me to call the bank tomorrow at 4 pm")
    ids = asst._turn_props["c"][1]
    (row,) = acts(rt)
    origin = asst._proposal_origin(ids[0])
    rec = rt.store.create(
        uuid4(), "c", row["tool"], {**json.loads(row["args_json"]), "title": "pay the rent"},
        "Remind you: pay the rent", RiskTier.CONFIRM, "proposed",
    )  # fmt: skip
    ids.append(str(rec.id))
    monkeypatch.setattr(asst, "_proposal_origin", lambda _id: origin)
    monkeypatch.setattr(asst, "_yes_covers", lambda tool, args, preview: args["title"] in covered)
    return ids


def _status(rt, ids):
    return [rt.conn.execute("SELECT status FROM actions WHERE id=?", (i,)).fetchone()[0] for i in ids]


async def test_a_bare_yes_never_picks_the_only_sayable_one_of_two(tmp_path, monkeypatch):
    rt, _m = _rt(tmp_path)
    ids = await _two_waiting(rt, monkeypatch, {"pay the rent"})
    out = reply(await say(rt, "yes"))
    assert _status(rt, ids) == ["proposed", "proposed"]
    assert "Several things are waiting" in out and "1. " in out and "2. " in out
    assert out.count("(only on the screen)") == 1 and "yes 2" in out
    out = reply(await say(rt, "yes 1"))  # the numbers are those of the cards
    assert _status(rt, ids) == ["proposed", "proposed"] and "on the screen" in out


async def test_the_numbered_answer_after_the_list_approves_that_one(tmp_path, monkeypatch):
    rt, _m = _rt(tmp_path)
    ids = await _two_waiting(rt, monkeypatch, {"pay the rent"})
    await say(rt, "yes")
    await say(rt, "yes 2")
    assert _status(rt, ids) == ["proposed", "succeeded"]


async def test_the_numbers_do_not_move_when_one_is_decided_on_the_screen(tmp_path, monkeypatch):
    rt, _m = _rt(tmp_path)
    ids = await _two_waiting(rt, monkeypatch, {"call the bank", "pay the rent"})
    await say(rt, "yes")
    await rt.assistant.env.approvals.reject(UUID(ids[0]))
    out = reply(await say(rt, "yes 1"))
    assert _status(rt, ids) == ["rejected", "proposed"] and "no number 1" in out


async def test_a_reply_never_offers_a_yes_the_card_would_refuse(tmp_path):
    """The preview of a long note is cut, so a typed yes cannot approve it; the reply used to say "Say yes to save it"."""
    rt, _m = _rt(tmp_path)
    rt.assistant._ensure_conv("c", "Conversation")
    evs = [
        e async for e in rt.assistant._log(uuid4(), "c", "log " + LONG_NOTE, [], rt.assistant.clock(), False)
    ]
    out = "".join(getattr(e, "text", "") for e in evs)
    assert [x["tool"] for x in acts(rt)] == ["notes.quick_note"]
    assert "Approve it on the screen" in out and "Say yes" not in out


async def test_a_short_note_still_offers_the_yes(tmp_path):
    rt, _m = _rt(tmp_path)
    rt.assistant._ensure_conv("c", "Conversation")
    evs = [
        e
        async for e in rt.assistant._log(
            uuid4(), "c", "log that the printer is fixed", [], rt.assistant.clock(), False
        )
    ]
    out = "".join(getattr(e, "text", "") for e in evs)
    assert [x["tool"] for x in acts(rt)] == ["notes.quick_note"]
    assert "Say yes to save it" in out


LONG_NOTE = "that the printer " + "in the corner room near the window " * 12 + "is fixed"
