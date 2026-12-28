# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs, disable-error-code="type-arg,no-any-return,attr-defined,arg-type"
"""What a false wake can do. A real-voice run woke the assistant on "hey jervis, write down that I slept
seven hours" and the life logger's tables changed. This pins what a woken log sentence may leave behind, against the
REAL daybook: a pending draft and nothing else. No live entry, nothing in Momentum (the Planner), Vitalis or the work
app, until the user approves; and a refusal leaves nothing live either."""

from __future__ import annotations

from datetime import datetime

import pytest
from tests.daybook.helpers import FG, TZ, Planner, Vit, click, make_rt, needs_daybook, proposals, reply, say

pytestmark = [pytest.mark.anyio, pytest.mark.enable_socket, needs_daybook]
WED = datetime(2026, 12, 23, 21, 0, tzinfo=TZ)
SLEPT = "write down that I slept seven hours"


def targets():
    return FG(), Vit(), Planner()


def untouched(fg, vit, planner) -> bool:
    return not (fg.logged or fg.distractions or vit.forms or planner.posts or planner.deleted)


@pytest.mark.parametrize("source", ["voice", "text"])
async def test_a_woken_log_sentence_leaves_only_a_pending_draft(tmp_path, srv, source):
    fg, vit, planner = targets()
    rt, _model, srv, _ = make_rt(tmp_path, srv, fg=fg, vit=vit, planner=planner, now=WED)
    evs = await say(rt, SLEPT, source=source)
    pending = proposals(rt)
    assert [p["tool"] for p in pending] == ["daybook.log_health"], reply(evs)
    assert [e.type for e in evs if e.type == "approval_required"] == ["approval_required"]
    assert not [e for e in evs if e.type == "tool_started"]  # nothing ran
    assert srv.live() == []  # no saved entry
    assert all(e["status"] != "live" for e in srv.entries()), srv.entries()
    assert srv.projections() == []  # nothing was sent on to another app
    assert untouched(fg, vit, planner)
    assert proposals(rt, "executed") == [] and proposals(rt, "approved") == []


async def test_other_talk_after_the_false_wake_does_not_save_the_draft(tmp_path, srv):
    """Room talk that follows (not an answer to the card) never stands in for the approval."""
    fg, vit, planner = targets()
    rt, _model, srv, _ = make_rt(tmp_path, srv, fg=fg, vit=vit, planner=planner, now=WED)
    await say(rt, SLEPT, source="voice")
    for chatter in ("what time is it", "the plumber said he will come tomorrow morning"):
        await say(rt, chatter, source="voice")
    assert srv.live() == [] and untouched(fg, vit, planner)
    assert proposals(rt, "executed") == []


async def test_only_the_approval_saves_it(tmp_path, srv):
    fg, vit, planner = targets()
    rt, _model, srv, _ = make_rt(tmp_path, srv, fg=fg, vit=vit, planner=planner, now=WED)
    await say(rt, SLEPT, source="voice")
    assert srv.live() == []
    await click(rt)
    assert [(e["type"], e["qty"]) for e in srv.live()] == [("sleep.duration", 420.0)]


async def test_a_refused_draft_saves_nothing(tmp_path, srv):
    from uuid import UUID

    fg, vit, planner = targets()
    rt, _model, srv, _ = make_rt(tmp_path, srv, fg=fg, vit=vit, planner=planner, now=WED)
    await say(rt, SLEPT, source="voice")
    (pending,) = proposals(rt)
    await rt.assistant.env.approvals.reject(UUID(pending["id"]))
    assert srv.live() == [] and untouched(fg, vit, planner)
    assert proposals(rt) == [] and proposals(rt, "executed") == []
