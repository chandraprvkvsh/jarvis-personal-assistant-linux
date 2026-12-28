# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs, disable-error-code="type-arg,no-any-return,attr-defined,arg-type"
""" "what did I eat today?" was answered "Logged for today,
Wednesday: lunch (dal chawal), ..." which reads like the question had approved a read-back. The sandbox replay showed
no write (the entries were approved earlier), so the defect is the wording plus the missing guarantees below, run against
the REAL daybook:
- a question (or anything that is not a clear yes) never approves a pending life-log read-back, typed or voice;
- a query is answered from stored live entries only: a pending (draft) entry is never listed;
- after a query, the read-back before it is no longer the one a "yes" answers (the yes must follow the read-back)."""

from __future__ import annotations

from datetime import datetime

import pytest
from tests.core.test_question_is_not_yes import NOT_A_YES
from tests.daybook.helpers import TZ, click, make_rt, needs_daybook, proposals, reply, say

from personal_assistant.agent.daybook import readback

pytestmark = [pytest.mark.anyio, pytest.mark.enable_socket, needs_daybook]
WED = datetime(2026, 12, 23, 21, 0, tzinfo=TZ)


def live(srv):
    return sorted((e["type"], e["date"], e["qty"]) for e in srv.live())


async def test_a_food_question_after_a_pending_readback_approves_nothing_and_lists_only_stored_food(
    tmp_path, srv
):
    rt, _model, srv, _ = make_rt(tmp_path, srv, now=WED)
    await say(rt, "for breakfast I had two idlis and sambar")
    await click(rt)  # approved: stored
    before = live(srv)
    out = reply(await say(rt, "log 45 minutes of gym"))
    assert "Say yes" in out, out
    pend = [p["id"] for p in proposals(rt)]
    await say(rt, "had khichdi for dinner")  # a second read-back, health: one tap, not given
    out = reply(await say(rt, "what did I eat today?"))
    assert "idli" in out and "khichdi" not in out, out
    assert not out.startswith("Logged"), out  # never worded like a confirmation of a write
    assert live(srv) == before
    assert set(pend) <= {p["id"] for p in proposals(rt)}  # still pending, not approved
    out = reply(await say(rt, "yes"))  # the query came in between: this yes answers nothing
    assert live(srv) == before, out
    done = {r[0] for r in rt.conn.execute("SELECT id FROM actions WHERE status IN ('approved','succeeded')")}
    assert not done & set(pend), done


async def test_every_non_yes_leaves_a_typed_readback_pending(tmp_path, srv):
    rt, _model, srv, _ = make_rt(tmp_path, srv, now=WED)
    for i, t in enumerate(NOT_A_YES):
        cid = f"c{i}"
        out = reply(await say(rt, f"log {10 + i} minutes of gym", cid=cid))
        assert "Say yes" in out, (t, out)
        await say(rt, t, cid=cid)
        assert live(srv) == [], (t, live(srv))
    assert not rt.conn.execute(
        "SELECT 1 FROM actions WHERE tool LIKE 'daybook.%' AND status IN ('approved','succeeded')"
    ).fetchone()


async def test_every_non_yes_leaves_a_voice_readback_pending(tmp_path, srv):
    rt, _model, srv, _ = make_rt(tmp_path, srv, now=WED)
    for i, t in enumerate(NOT_A_YES):
        cid = f"v{i}"
        await say(rt, f"log {10 + i} minutes of gym", cid=cid, source="voice")
        await say(rt, t, cid=cid, source="voice")
        assert live(srv) == [], (t, live(srv))


@pytest.mark.parametrize("t", ["yes?", "haan?", "yes, what?", "did I say yes"])
async def test_a_question_does_not_take_the_loggers_own_guess(tmp_path, srv, t):
    rt, _model, srv, _ = make_rt(tmp_path, srv, now=WED)
    out = reply(await say(rt, "night shift done, worked 10 to 6"))
    if "?" not in out:
        pytest.skip(f"this daybook checkout did not ask: {out}")
    await say(rt, t)
    assert live(srv) == []
    assert not [p for p in proposals(rt) if p["tool"].startswith("daybook.")], (
        t
    )  # no read-back built on the guess


def test_the_listing_says_it_is_the_saved_log():
    e = {"type": "food.meal", "date": "2026-12-23", "qty": None, "unit": None, "attrs": {"slot": "lunch", "item": "dal"},
         "status": "live"}  # fmt: skip
    out = readback.day_list([e], "2026-12-23", WED.date(), "food", None)
    assert out.startswith("Your saved log for today, Wednesday:"), out
    draft = {**e, "status": "draft", "attrs": {"slot": "dinner", "item": "khichdi"}}
    out = readback.day_list([e, draft], "2026-12-23", WED.date(), "food", None)
    assert "khichdi" not in out and "dinner" not in out, out
    assert (
        readback.day_list([draft], "2026-12-23", WED.date(), "food", None)
        == "No food logged for today, Wednesday."
    )


@pytest.mark.parametrize("t", ["yes??", "yes?", "did I say yes", "haan? kya bola", "yes all wrong", "ok?"])
@pytest.mark.parametrize("source", ["text", "voice"])
async def test_a_yes_like_non_yes_gets_a_fixed_answer_not_the_model(tmp_path, srv, t, source):
    """Live (sandbox run 2) the chat model answered "yes??" with "Approved, gym 12 min logged." while nothing was."""
    from personal_assistant.agent.clear_yes import NOT_CLEAR_YES

    rt, model, srv, _ = make_rt(tmp_path, srv, now=WED)
    await say(rt, "log 45 minutes of gym", source=source)
    assert [p for p in proposals(rt) if p["tool"] == "daybook.log"]
    n = len(model.requests) + len(model.other)
    out = reply(await say(rt, t, source=source))
    assert out == NOT_CLEAR_YES, out
    assert len(model.requests) + len(model.other) == n  # no model call
    assert live(srv) == [] and [p for p in proposals(rt) if p["tool"] == "daybook.log"]


async def test_a_longer_request_after_a_readback_still_goes_its_own_way(tmp_path, srv):
    rt, _model, srv, _ = make_rt(tmp_path, srv, now=WED)
    await say(rt, "log 45 minutes of gym")
    from personal_assistant.agent.clear_yes import NOT_CLEAR_YES

    out = reply(await say(rt, "ok and also log two glasses of water for me this morning please"))
    assert out != NOT_CLEAR_YES and live(srv) == [], out
