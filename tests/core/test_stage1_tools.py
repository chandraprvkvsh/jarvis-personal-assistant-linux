"""Stage 1 tools: momentum.set_task_date (exact due date, proposal in momentum) and queue.withdraw."""

from datetime import date, timedelta
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from personal_assistant.adapters.base import SourceUnavailable
from personal_assistant.agent.actions import ActionError
from personal_assistant.agent.policy import VoiceClass, decide, voice_class
from personal_assistant.config import user_tz
from personal_assistant.contracts.settings import AppSettings
from personal_assistant.contracts.tools import RiskTier
from personal_assistant.tools.base import Ctx, ToolEnv
from personal_assistant.tools.definitions import build_registry

from .helpers import make_runtime
from .test_access_momentum import day, setup

pytestmark = pytest.mark.anyio
REG = build_registry()


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def dec(name, tainted=False):
    return decide(REG.get(name).spec, kill_switch=False, sources=AppSettings().sources, tainted=tainted)


def today() -> date:
    from datetime import datetime

    return datetime.now(user_tz()).date()


# ---- momentum.set_task_date -------------------------------------------------------------------------
def test_set_task_date_is_confirm_and_physical_only():
    spec = REG.get("momentum.set_task_date").spec
    assert dec("momentum.set_task_date").tier == RiskTier.CONFIRM
    assert spec.model_callable
    assert voice_class(spec) == VoiceClass.PHYSICAL  # not on the voice allowlist


@pytest.mark.parametrize(
    "bad", ["2027-02-30", "2027-13-01", "2027-00-10", "27-01-01", "2027/01/01", "tomorrow", "", "2027-1-1"]
)
def test_args_reject_impossible_or_malformed_dates(bad):
    model = REG.get("momentum.set_task_date").spec.args_model
    with pytest.raises(ValidationError):
        model(task_id=1, due_date=bad)


@pytest.mark.parametrize("year", [1, 1999, 2101, 9999])
def test_args_reject_silly_years(year):
    model = REG.get("momentum.set_task_date").spec.args_model
    with pytest.raises(ValidationError):
        model(task_id=1, due_date=f"{year:04d}-06-15")


def test_args_accept_leap_day_and_ordinary_dates():
    model = REG.get("momentum.set_task_date").spec.args_model
    assert model(task_id=1, due_date="2028-02-29").due_date == "2028-02-29"
    with pytest.raises(ValidationError):
        model(task_id=1, due_date="2027-02-29")
    with pytest.raises(ValidationError):
        model(task_id=0, due_date="2028-02-29")


async def _run(name, env, **args):
    tool = REG.get(name)
    ctx = Ctx(turn_id=uuid4(), idempotency_key="k", tainted=False, env=env)
    return await tool.run(tool.spec.args_model(**args), ctx)


async def test_set_task_date_sends_one_capture_proposal(home):
    a, app, _ = setup(home)
    target = day(10)
    res = await _run("momentum.set_task_date", ToolEnv(momentum=a), task_id=2, due_date=target)
    assert res.ok and "proposal" in res.summary.lower() and "accept" in res.summary.lower()
    paths = [p for p, _ in app.posts]
    # the direct /tasks/{id}/due route is tried first (tests/core/test_task_due.py); this fake Planner is an
    # older one without it (404), so the capture proposal is the fallback
    assert paths == ["/tasks/2/due", "/capture"]
    text = app.posts[1][1]["text"]
    assert "Due today" in text and target in text
    assert res.data["task_id"] == 2 and res.data["due_date"] == target
    assert res.undo is None


async def test_set_task_date_refuses_past_far_future_and_bad_targets(home):
    a, app, _ = setup(home)
    env = ToolEnv(momentum=a)
    past = (today() - timedelta(days=1)).isoformat()
    res = await _run("momentum.set_task_date", env, task_id=2, due_date=past)
    assert not res.ok and "past" in res.summary.lower()
    far = f"{today().year + 6}-01-01"
    res = await _run("momentum.set_task_date", env, task_id=2, due_date=far)
    assert not res.ok and "too far" in res.summary.lower()
    # today and five years ahead are the allowed edges
    assert (await _run("momentum.set_task_date", env, task_id=2, due_date=today().isoformat())).ok
    with pytest.raises(SourceUnavailable, match="no such task"):
        await _run("momentum.set_task_date", env, task_id=999, due_date=day(3))
    with pytest.raises(SourceUnavailable, match="already done"):
        await _run("momentum.set_task_date", env, task_id=5, due_date=day(3))
    assert [p for p, _ in app.posts] == [
        "/tasks/2/due",
        "/capture",
    ]  # only the one valid call reached momentum


async def test_set_task_date_resolves_title_for_the_card(home):
    a, _, _ = setup(home)
    tool = REG.get("momentum.set_task_date")
    args = tool.spec.args_model(task_id=3, due_date=day(9))
    shown = await tool.resolved_preview(args, ToolEnv(momentum=a))
    assert "Next week" in shown and day(9) in shown
    assert day(9) in tool.preview(args)


# ---- queue.withdraw -----------------------------------------------------------------------------
class Mom:
    def __init__(self):
        self.calls = []

    async def mark_done(self, *a, **k):
        self.calls.append(("mark_done", a))
        return {"id": a[0]}

    async def tasks(self, n=200):
        return [{"id": 7, "title": "Invoice"}]


def _queue(rt, tool="momentum.mark_done", args=None):
    spec = REG.get(tool)
    parsed = spec.spec.args_model(**(args or {"task_id": 7}))
    return rt.store.create(
        uuid4(), "c", tool, parsed.model_dump(), spec.preview(parsed), RiskTier.CONFIRM, "proposed"
    )


def _status(rt, aid):
    return rt.conn.execute("SELECT status FROM actions WHERE id=?", (str(aid),)).fetchone()["status"]


def test_withdraw_tier_and_voice_class():
    spec = REG.get("queue.withdraw").spec
    assert dec("queue.withdraw").tier == RiskTier.LOW
    assert (
        dec("queue.withdraw", tainted=True).tier == RiskTier.CONFIRM
    )  # an injected turn cannot do it silently
    assert voice_class(spec) == VoiceClass.PHYSICAL


async def test_withdrawn_approval_can_never_run(tmp_path):
    mom = Mom()
    rt = make_runtime(tmp_path, None, ToolEnv(momentum=mom))
    rec = _queue(rt)
    out, res = await rt.store.run_now(
        uuid4(),
        "c",
        "queue.withdraw",
        REG.get("queue.withdraw").spec.args_model(action_id=str(rec.id)),
        tainted=False,
    )
    assert res.ok and "withdrew" in res.summary.lower()
    assert out.status == "succeeded" and _status(rt, rec.id) == "rejected"
    for via in ("click", "voice"):
        with pytest.raises(ActionError):
            await rt.services.approvals.approve(rec.id, via=via)
    with pytest.raises(ActionError):
        await rt.store.execute(rec.id)  # even a direct call into the store refuses a non-approved action
    with pytest.raises(ActionError):
        rt.store.mark_approved(rec.id)
    assert mom.calls == [] and _status(rt, rec.id) == "rejected"
    assert (await rt.services.approvals.pending()) == []


async def test_withdraw_writes_audit_rows(tmp_path):
    rt = make_runtime(tmp_path, None, ToolEnv(momentum=Mom()))
    rec = _queue(rt)
    await rt.store.run_now(
        uuid4(),
        "c",
        "queue.withdraw",
        REG.get("queue.withdraw").spec.args_model(action_id=str(rec.id)),
        tainted=False,
    )
    rows = rt.conn.execute("SELECT * FROM audit_log WHERE action_id=?", (str(rec.id),)).fetchall()
    assert any(
        r["event"] == "withdraw" and r["actor"] == "assistant" and r["outcome"] == "rejected" for r in rows
    )


async def test_withdraw_refuses_decided_missing_and_self(tmp_path):
    mom = Mom()
    rt = make_runtime(tmp_path, None, ToolEnv(momentum=mom))
    args = REG.get("queue.withdraw").spec.args_model
    approved = _queue(rt)
    rt.store.mark_approved(approved.id)
    _, res = await rt.store.run_now(
        uuid4(), "c", "queue.withdraw", args(action_id=str(approved.id)), tainted=False
    )
    assert not res.ok and "approved" in res.summary
    assert _status(rt, approved.id) == "approved"  # a decided action is never flipped back
    _, res = await rt.store.run_now(
        uuid4(), "c", "queue.withdraw", args(action_id=str(uuid4())), tainted=False
    )
    assert not res.ok and "no such" in res.summary.lower()
    with pytest.raises(ValidationError):
        args(action_id="not-a-uuid")
    done = await rt.store.execute(approved.id)
    assert done.status == "succeeded" and mom.calls  # the approved one still ran normally
    _, res = await rt.store.run_now(
        uuid4(), "c", "queue.withdraw", args(action_id=str(approved.id)), tainted=False
    )
    assert not res.ok  # and a succeeded one cannot be withdrawn either


async def test_withdraw_touches_only_the_named_card(tmp_path):
    rt = make_runtime(tmp_path, None, ToolEnv(momentum=Mom()))
    a = _queue(rt, args={"task_id": 1})
    b = _queue(rt, args={"task_id": 2})
    args = REG.get("queue.withdraw").spec.args_model
    _, res = await rt.store.run_now(uuid4(), "c", "queue.withdraw", args(action_id=str(a.id)), tainted=False)
    assert res.ok
    assert _status(rt, a.id) == "rejected" and _status(rt, b.id) == "proposed"


async def test_withdraw_tool_needs_approvals_in_env():
    tool = REG.get("queue.withdraw")
    ctx = Ctx(turn_id=uuid4(), idempotency_key="k", tainted=False, env=ToolEnv())
    with pytest.raises(RuntimeError):
        await tool.run(tool.spec.args_model(action_id=str(UUID(int=1))), ctx)


async def test_model_sees_the_action_id_of_a_pending_card(tmp_path):
    from .helpers import FakeModel, collect, text_chunks

    m = FakeModel(text_chunks("ok"))
    rt = make_runtime(tmp_path, m, ToolEnv(momentum=Mom()))
    rec = _queue(rt)
    await collect(rt, "what is waiting for me")
    system = " ".join(str(x["content"]) for r in m.requests for x in r["messages"])
    assert f"action_id {rec.id}" in system


@pytest.mark.parametrize(
    ("said", "cards"),
    [
        ("cancel that mark done approval", 2),
        ("cancel my three o'clock", 1),
        ("don't cancel that approval", 1),
    ],
)
async def test_an_unclear_withdrawal_in_a_tainted_turn_asks_first(tmp_path, said, cards):
    """A waiting card taints the turn; only the user's clear cancel of the one waiting card skips the second card."""
    import httpx

    from .helpers import FakeModel, call_chunks, collect, text_chunks

    holder: dict[str, str] = {}

    def withdraw_call(_req):
        body = call_chunks("queue__withdraw", [f'{{"action_id":"{holder["id"]}"}}'])
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    rt = make_runtime(tmp_path, FakeModel(withdraw_call, text_chunks("Asked.")), ToolEnv(momentum=Mom()))
    recs = [_queue(rt, args={"task_id": n + 1}) for n in range(cards)]
    holder["id"] = str(recs[0].id)
    await collect(rt, said)
    assert _status(rt, recs[0].id) == "proposed"


async def test_model_withdraws_a_card_through_the_loop_and_it_cannot_be_approved(tmp_path):
    import httpx

    from .helpers import FakeModel, call_chunks, collect, text_chunks

    holder: dict[str, str] = {}

    def withdraw_call(_req):
        body = call_chunks("queue__withdraw", [f'{{"action_id":"{holder["id"]}"}}'])
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    mom = Mom()
    rt = make_runtime(tmp_path, FakeModel(withdraw_call, text_chunks("Withdrawn.")), ToolEnv(momentum=mom))
    rec = _queue(rt)
    holder["id"] = str(rec.id)
    await collect(rt, "cancel that mark done approval")
    assert _status(rt, rec.id) == "rejected"
    with pytest.raises(ActionError):
        await rt.services.approvals.approve(rec.id)
    assert mom.calls == []
