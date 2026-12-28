"""An approval stuck by a crash, a restart or a cancelled call ends as failed and is never run again by itself."""

import asyncio
from uuid import uuid4

import pytest

from personal_assistant.agent.actions import (
    ARGS_LOST,
    INTERRUPTED,
    NOT_STARTED,
    PROPOSAL_TTL_S,
    UNDO_INTERRUPTED,
    ActionError,
)
from personal_assistant.contracts.tools import RiskTier, ToolResult, UndoToken
from personal_assistant.tools.base import FnTool

from .helpers import make_runtime

pytestmark = pytest.mark.anyio
TOOL, HEALTH = "momentum.mark_done", "daybook.log_health"


def start(tmp_path, name=TOOL, *, run=None, undo=None):
    """A runtime on the same database file whose tool `name` only records its calls."""
    rt = make_runtime(tmp_path, None)
    rt.store.on_event = None  # no routine work in the background when the test closes the database
    calls = []

    async def default(args, ctx):
        calls.append(args)
        return ToolResult(ok=True, summary="did it")

    base = rt.store.registry.get(name)
    rt.store.registry._tools[name] = FnTool(base.spec, run or default, base._preview, undo)
    return rt, calls


def add(rt, status="proposed", tool=TOOL, args=None):
    return rt.store.create(uuid4(), "c", tool, args or {"task_id": 7}, "p", RiskTier.CONFIRM, status).id


def row(rt, aid):
    return rt.conn.execute("SELECT * FROM actions WHERE id=?", (str(aid),)).fetchone()


def audits(rt, aid, event):
    q = "SELECT * FROM audit_log WHERE action_id=? AND event=?"
    return rt.conn.execute(q, (str(aid), event)).fetchall()


@pytest.mark.parametrize("status,why", [("approved", NOT_STARTED), ("running", INTERRUPTED)])
async def test_restart_closes_a_stuck_action_and_never_runs_it(tmp_path, status, why):
    rt, _ = start(tmp_path)
    aid, waiting = add(rt, status), add(rt)
    rt.conn.close()
    rt, calls = start(tmp_path)
    rec = rt.store.get(aid)
    assert rec.status == "failed" and rec.result.summary == why
    assert [a["outcome"] for a in audits(rt, aid, "execute")] == ["failed"]
    with pytest.raises(ActionError):
        await rt.services.approvals.approve(aid)
    with pytest.raises(ActionError):
        await rt.store.execute(aid)
    assert calls == []
    # a proposal nobody decided on is untouched, and still needs its own approval
    assert row(rt, waiting)["status"] == "proposed"
    assert (await rt.services.approvals.approve(waiting)).status == "succeeded" and len(calls) == 1
    assert rt.store.fail_interrupted() == 0 and row(rt, waiting)["status"] == "succeeded"


async def test_health_action_approved_after_a_restart_is_refused(tmp_path):
    rt, _ = start(tmp_path, HEALTH)
    aid = add(rt, tool=HEALTH, args={"text": "x"})
    rt.conn.close()
    rt, calls = start(tmp_path, HEALTH)
    rec = await rt.services.approvals.approve(aid)
    assert rec.status == "failed" and rec.result.summary == ARGS_LOST and calls == []


async def cancel_midway(started, coro):
    task = asyncio.ensure_future(coro)
    await asyncio.wait_for(started.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_cancelled_run_is_failed_not_stuck(tmp_path):
    started = asyncio.Event()

    async def hang(args, ctx):
        started.set()
        await asyncio.sleep(60)

    rt, _ = start(tmp_path, run=hang)
    aid = add(rt)
    await cancel_midway(started, rt.services.approvals.approve(aid))
    assert row(rt, aid)["status"] == "failed" and row(rt, aid)["error"] == INTERRUPTED
    started.clear()
    args = rt.store.registry.get(TOOL).spec.args_model(task_id=7)
    await cancel_midway(started, rt.store.run_now(uuid4(), "c", TOOL, args, tainted=False))
    assert {r.status for r in rt.store.recent()} == {"failed"}


async def test_execute_runs_an_approved_action_once(tmp_path):
    rt, calls = start(tmp_path)
    aid = add(rt, "approved")
    out = await asyncio.gather(rt.store.execute(aid), rt.store.execute(aid), return_exceptions=True)
    assert len(calls) == 1 and sum(isinstance(o, ActionError) for o in out) == 1


@pytest.mark.parametrize("crash", [False, True])
async def test_interrupted_undo_is_recorded_and_not_repeated(tmp_path, crash):
    started, count = asyncio.Event(), []

    async def hang(token, ctx):
        count.append(1)
        started.set()
        await asyncio.sleep(60)

    rt, _ = start(tmp_path, undo=hang)
    aid = add(rt, "succeeded")
    token = UndoToken(tool=TOOL, payload={}, expires_utc=4102444800).model_dump_json()
    rt.store._update(aid, undo_json=token)
    if crash:  # the process died after the claim: the row is as the claim left it
        rt.store._update(aid, undo_json=None, error="undo started")
        rt.conn.close()
        rt, _ = start(tmp_path, undo=hang)
    else:
        await cancel_midway(started, rt.store.undo(aid))
    assert row(rt, aid)["error"] == UNDO_INTERRUPTED and row(rt, aid)["status"] == "succeeded"
    assert [a["outcome"] for a in audits(rt, aid, "undo")] == ["failed"]
    with pytest.raises(ActionError):
        await rt.store.undo(aid)
    assert len(count) == (0 if crash else 1)


async def test_expiry_forgets_health_details_and_shows_in_lists(tmp_path):
    rt, _ = start(tmp_path, HEALTH)
    aid = add(rt, tool=HEALTH, args={"text": "x"})
    assert str(aid) in rt.store._pending_args
    rt.store._update(aid, created_utc=row(rt, aid)["created_utc"] - PROPOSAL_TTL_S - 5)
    assert [r.status for r in rt.store.decided_in("c")] == ["expired"]
    assert [r.status for r in rt.store.recent()] == ["expired"] and rt.store._pending_args == {}
