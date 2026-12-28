import asyncio
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient

from personal_assistant.agent import routines as routines_mod
from personal_assistant.agent.policy import Decision
from personal_assistant.agent.routines import MAX_ROUTINES, RoutineError, RoutineIn
from personal_assistant.app import create_app
from personal_assistant.contracts.tools import RiskTier
from personal_assistant.security import vault as v
from personal_assistant.tools.base import ToolEnv

from .helpers import make_runtime
from .test_api_auth import ORIGIN, login
from .vault_double import DoubleBackend

pytestmark = pytest.mark.anyio
TZ = timezone(timedelta(hours=5, minutes=30))
D = datetime(2026, 12, 10, 8, 1, tzinfo=TZ)  # a Thursday


@pytest.fixture(autouse=True)
def pinned_clock(monkeypatch):
    """The routines read the wall clock for gaps and run counts; pin it to D so the tests do not depend on today's date."""
    ticks = iter(range(int(D.timestamp()), 10**10, 5))
    monkeypatch.setattr("personal_assistant.agent.routines.now", lambda: next(ticks))


class Mom:
    def __init__(self):
        self.added = []

    async def add_task(self, title, next_action=None, estimate_min=None, due_date=None):
        self.added.append(title)
        return {"id": len(self.added)}

    async def tasks(self, limit=20):
        return [{"id": 11, "title": "Send invoice", "due_date": None}]

    async def mark_done(self, task_id, actual_min=None):
        raise AssertionError("must never auto-run")


class Notifier:
    def __init__(self):
        self.sent = []

    def notify(self, title, body, *, urgency="normal"):
        self.sent.append((title, body))
        return True


def make(tmp_path, mom=None):
    mom = mom or Mom()
    rt = make_runtime(tmp_path, None, env=ToolEnv(momentum=mom))
    rt.routines.clock = lambda: D
    rt.routines.notifier = Notifier()
    return rt, mom


def body(tool="momentum.add_task", args=None, trig=None, **kw):
    return RoutineIn.model_validate(
        {
            "name": kw.pop("name", "r"),
            "trigger": trig or {"kind": "time", "spec": {"at": "08:00"}},
            "action": {
                "tool": tool,
                "args": args if args is not None else {"title": "Weekly planning"},
                **kw,
            },
        }
    )


async def approve_all(rt):
    return [await rt.services.approvals.approve(a.id) for a in rt.store.pending()]


async def test_time_routine_asks_once_per_day_low_tool(tmp_path):
    rt, mom = make(tmp_path)
    r = rt.routines.create(body())
    assert r["trigger"]["spec"] == {"at": "08:00", "days": ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]}
    assert await rt.routines.tick(D - timedelta(minutes=5)) == []
    assert await rt.routines.tick(D) == [r["id"]]
    assert mom.added == []  # a write waits for its card
    assert await rt.routines.tick(D + timedelta(minutes=2)) == []  # not twice a day
    assert len(rt.store.pending()) == 1
    assert rt.routines.get(r["id"])["last_run_utc"] and rt.routines.get(r["id"])["last_status"] == "approval"
    ev = [
        dict(x)
        for x in rt.conn.execute("SELECT actor,event,outcome FROM audit_log WHERE event='routine.run'")
    ]
    assert ev and ev[0]["actor"] == "system" and ev[0]["outcome"] == "approval"
    assert rt.conn.execute("SELECT COUNT(*) FROM audit_log WHERE event='execute'").fetchone()[0] == 0
    assert [a.status for a in await approve_all(rt)] == ["succeeded"]
    assert mom.added == ["Weekly planning"]


async def test_days_filter_and_catch_up_window(tmp_path):
    rt, mom = make(tmp_path)
    rt.routines.create(body(trig={"kind": "time", "spec": {"at": "08:00", "days": ["mon"]}}))
    assert await rt.routines.tick(D) == []  # Thursday
    rt.routines.create(body(name="late", trig={"kind": "time", "spec": {"at": "03:00"}}))
    assert await rt.routines.tick(D) == []  # 5 h late: stale, skipped


async def test_every_minutes_guard_and_runs(tmp_path):
    rt, mom = make(tmp_path)
    with pytest.raises(RoutineError):
        rt.routines.create(body(trig={"kind": "time", "spec": {"every_minutes": 5}}))
    r = rt.routines.create(body(trig={"kind": "time", "spec": {"every_minutes": 30}}))
    assert await rt.routines.tick(D) == [r["id"]]
    assert await rt.routines.tick(D + timedelta(minutes=10)) == []


async def test_confirm_tool_only_creates_approval_never_runs(tmp_path):
    rt, mom = make(tmp_path)
    r = rt.routines.create(body(tool="momentum.mark_done", args={"task_id": 11}))
    out = await rt.routines.run_routine(r["id"])
    assert out["status"] == "approval"
    pend = rt.store.pending()
    assert len(pend) == 1 and pend[0].tool == "momentum.mark_done" and pend[0].status == "proposed"
    # a second run does not pile up identical approvals
    rt.conn.execute("UPDATE routines SET last_run_utc=NULL")
    out2 = await rt.routines.run_routine(r["id"])
    assert out2["status"] == "skipped" and len(rt.store.pending()) == 1


async def test_health_and_desktop_tools_rejected(tmp_path):
    rt, _ = make(tmp_path)
    for tool, args in [
        ("vitalis.capture", {"text": "x"}),
        ("desktop.run", {"text": "x"}),
        ("wellbeing.ask", {"message": "x"}),
    ]:
        with pytest.raises(RoutineError):
            rt.routines.create(body(tool=tool, args=args))


async def test_unknown_tool_and_bad_args_rejected(tmp_path):
    rt, _ = make(tmp_path)
    with pytest.raises(RoutineError, match="unknown tool"):
        rt.routines.create(body(tool="shell.run", args={}))
    with pytest.raises(RoutineError, match="action.args"):
        rt.routines.create(body(args={"title": ""}))
    with pytest.raises(RoutineError):
        rt.routines.create(body(trig={"kind": "time", "spec": {"at": "25:99"}}))
    with pytest.raises(RoutineError):
        rt.routines.create(body(trig={"kind": "event", "spec": {"event": "bogus"}}))


async def test_kill_switch_skips_everything(tmp_path):
    rt, mom = make(tmp_path)
    r = rt.routines.create(body())
    rt.settings.set_kill_switch(True)
    assert (await rt.routines.run_routine(r["id"]))["status"] == "skipped"
    assert await rt.routines.tick(D) == [] and mom.added == []
    rt.settings.set_kill_switch(False)
    assert (await rt.routines.run_routine(r["id"]))["status"] == "approval"


async def test_min_gap_and_daily_limit(tmp_path):
    rt, mom = make(tmp_path)
    r = rt.routines.create(body())
    assert (await rt.routines.run_routine(r["id"]))["status"] == "approval"
    again = await rt.routines.run_routine(r["id"])
    assert again["status"] == "skipped" and "minute" in again["summary"]
    from personal_assistant.agent import routines as R

    rt.conn.execute("UPDATE routines SET last_run_utc=0")
    since = int(D.replace(hour=0, minute=0).timestamp())
    for i in range(R.MAX_RUNS_PER_DAY):
        rt.conn.execute(
            "INSERT INTO routine_runs(routine_id,ts,status,summary) VALUES(?,?,?,?)",
            (r["id"], since + i, "ok", "x"),
        )
    lim = await rt.routines.run_routine(r["id"])
    assert lim["status"] == "skipped" and "daily limit" in lim["summary"]


async def test_max_routines(tmp_path):
    rt, _ = make(tmp_path)
    for i in range(MAX_ROUTINES):
        rt.routines.create(body(name=f"r{i}"))
    with pytest.raises(RoutineError):
        rt.routines.create(body(name="one too many"))


async def test_event_routine_on_briefing_and_no_loops(tmp_path):
    rt, mom = make(tmp_path)
    a = rt.routines.create(
        body(
            trig={"kind": "event", "spec": {"event": "briefing_generated"}},
            name="after briefing",
            args={"title": "Review the briefing"},
        )
    )
    b = rt.routines.create(
        body(
            trig={"kind": "event", "spec": {"event": "action_succeeded"}},
            name="chain",
            args={"title": "chained"},
        )
    )
    await rt.briefing.generate()
    for _ in range(500):  # up to 5 s for the routine to fire
        if "Review the briefing" in mom.added:
            break
        await asyncio.sleep(0.01)
    for _ in range(20):  # settle, so a wrongly chained routine would have run
        await asyncio.sleep(0.01)
    assert [a.args["title"] for a in rt.store.pending()] == ["Review the briefing"]
    await approve_all(rt)
    for _ in range(20):
        await asyncio.sleep(0.01)
    assert mom.added == ["Review the briefing"] and rt.store.pending() == []
    # the chained routine fires on the add_task triggered by the briefing routine? no: routine runs never fire events
    assert "chained" not in mom.added
    assert rt.routines.get(a["id"])["run_count"] == 1 and rt.routines.get(b["id"])["run_count"] == 0


async def test_event_filter_by_tool(tmp_path):
    rt, mom = make(tmp_path)
    rt.routines.create(
        body(
            trig={"kind": "event", "spec": {"event": "action_succeeded", "tool": "focus_shield.log_life"}},
            args={"title": "after gym"},
        )
    )
    assert await rt.routines.handle_event("action_succeeded", {"tool": "momentum.add_task"}) == []
    assert len(await rt.routines.handle_event("action_succeeded", {"tool": "focus_shield.log_life"})) == 1


async def test_notify_option(tmp_path):
    rt, mom = make(tmp_path)
    r = rt.routines.create(body(tool="momentum.tasks", args={"limit": 5}, notify=True, name="Task digest"))
    out = await rt.routines.run_routine(r["id"])
    assert (
        out["status"] == "ok"
        and rt.routines.notifier.sent
        and rt.routines.notifier.sent[0][0] == "Task digest"
    )


async def test_update_and_delete(tmp_path):
    rt, _ = make(tmp_path)
    r = rt.routines.create(body())
    u = rt.routines.update(r["id"], {"enabled": False, "name": "renamed"})
    assert u["enabled"] is False and u["name"] == "renamed"
    with pytest.raises(RoutineError):
        rt.routines.update(r["id"], {"action": {"tool": "desktop.run", "args": {"text": "x"}}})
    rt.routines.delete(r["id"])
    with pytest.raises(KeyError):
        rt.routines.get(r["id"])
    assert rt.conn.execute("SELECT COUNT(*) FROM routine_runs").fetchone()[0] == 0


def test_routines_api(tmp_path):
    rt, mom = make(tmp_path)
    app = create_app(rt.services, runtime=rt, auth=True)
    c = TestClient(app, base_url=ORIGIN)
    login(c)
    hdr = {"Origin": ORIGIN, "X-CSRF-Token": "csrfval"}
    payload = {
        "name": "Planning",
        "trigger": {"kind": "time", "spec": {"at": "08:00"}},
        "action": {"tool": "momentum.add_task", "args": {"title": "Plan"}},
    }
    r = c.post("/api/v1/routines", json=payload, headers=hdr)
    assert r.status_code == 201
    rid = r.json()["id"]
    assert set(r.json()) == {
        "id",
        "name",
        "trigger",
        "action",
        "enabled",
        "last_run_utc",
        "last_status",
        "run_count",
    }
    assert (
        c.post(
            "/api/v1/routines",
            json={**payload, "action": {"tool": "desktop.run", "args": {"text": "x"}}},
            headers=hdr,
        ).status_code
        == 422
    )
    assert len(c.get("/api/v1/routines").json()) == 1
    assert c.patch(f"/api/v1/routines/{rid}", json={"enabled": False}, headers=hdr).json()["enabled"] is False
    run = c.post(f"/api/v1/routines/{rid}/run", headers=hdr).json()
    assert run["status"] == "approval" and mom.added == []
    assert c.get(f"/api/v1/routines/{rid}").json()["last_run_utc"]
    assert c.post(f"/api/v1/routines/{rid}/run").status_code == 403  # csrf
    assert c.delete(f"/api/v1/routines/{rid}", headers=hdr).status_code == 204
    assert c.get(f"/api/v1/routines/{rid}").status_code == 404


# ---- gap -12-25


def statuses(rt, rid):
    return [
        r["status"]
        for r in rt.conn.execute("SELECT status FROM routine_runs WHERE routine_id=? ORDER BY id", (rid,))
    ]


async def test_a_write_fails_closed_if_the_policy_stops_asking(tmp_path, monkeypatch):
    rt, mom = make(tmp_path)
    r = rt.routines.create(body())
    monkeypatch.setattr(routines_mod, "decide", lambda *a, **k: Decision(RiskTier.LOW))
    out = await rt.routines.run_routine(r["id"])
    assert out["status"] == "failed" and "approval" in out["summary"]
    assert mom.added == [] and rt.store.pending() == []


async def test_kill_switch_skips_do_not_use_up_the_daily_limit(tmp_path):
    rt, _ = make(tmp_path)
    r = rt.routines.create(body())
    rt.settings.set_kill_switch(True)
    for i in range(routines_mod.MAX_RUNS_PER_DAY + 5):
        assert await rt.routines.tick(D + timedelta(seconds=30 * i)) == []
    assert statuses(rt, r["id"]) == ["skipped"]  # recorded once, not every tick
    since = int(D.replace(hour=0, minute=0).timestamp())
    for i in range(routines_mod.MAX_GLOBAL_RUNS_PER_DAY):  # rows written before this fix
        rt.conn.execute(
            "INSERT INTO routine_runs(routine_id,ts,status,summary) VALUES(?,?,'skipped','x')",
            (r["id"], since + i),
        )
    rt.settings.set_kill_switch(False)
    assert await rt.routines.tick(D + timedelta(hours=1)) == [r["id"]]


async def test_stale_saved_args_do_not_stop_the_other_routines(tmp_path):
    rt, _ = make(tmp_path)
    bad = rt.routines.create(body(name="bad"))
    good = rt.routines.create(body(name="good", tool="momentum.tasks", args={"limit": 5}))
    rt.conn.execute(
        """UPDATE routines SET action_json='{"tool":"momentum.add_task","args":{"title":""}}' WHERE id=?""",
        (bad["id"],),
    )
    assert await rt.routines.tick(D) == [bad["id"], good["id"]]
    assert statuses(rt, bad["id"]) == ["failed"] and statuses(rt, good["id"]) == ["ok"]
    assert await rt.routines.tick(D + timedelta(minutes=2)) == []  # not retried every 30 s


@pytest.mark.parametrize("column", ["trigger_json", "action_json"])
async def test_an_unreadable_row_is_reported_once_and_the_rest_run(tmp_path, column):
    rt, _ = make(tmp_path)
    bad = rt.routines.create(body(name="bad"))
    good = rt.routines.create(body(name="good", tool="momentum.tasks", args={"limit": 5}))
    rt.conn.execute(f"UPDATE routines SET {column}='not json' WHERE id=?", (bad["id"],))
    assert await rt.routines.tick(D) == [good["id"]]
    await rt.routines.tick(D + timedelta(minutes=1))
    n = rt.conn.execute("SELECT COUNT(*) FROM audit_log WHERE event='routine.tick'").fetchone()[0]
    assert n == 1


async def test_a_failing_routine_does_not_stop_event_routines(tmp_path, monkeypatch):
    rt, _ = make(tmp_path)
    trig = {"kind": "event", "spec": {"event": "briefing_generated"}}
    a = rt.routines.create(body(name="a", trig=trig))
    b = rt.routines.create(body(name="b", trig=trig))
    real = rt.routines.run_routine

    async def flaky(rid, **kw):
        if rid == a["id"]:
            raise RuntimeError("boom")
        return await real(rid, **kw)

    monkeypatch.setattr(rt.routines, "run_routine", flaky)
    assert await rt.routines.handle_event("briefing_generated", {}) == [b["id"]]


@pytest.mark.parametrize(("service", "event"), [("routines", "routine.tick"), ("briefing", "briefing.tick")])
async def test_a_failing_loop_is_logged_and_audited_once(tmp_path, monkeypatch, caplog, service, event):
    rt, _ = make(tmp_path)
    svc = getattr(rt, service)
    stop, ticks = asyncio.Event(), []

    async def broken(at=None):
        raise RuntimeError("private words")

    async def sleep(_s):
        ticks.append(1)
        if len(ticks) == 3:
            stop.set()

    monkeypatch.setattr(svc, "tick", broken)
    await svc.run(stop, sleep=sleep)
    rows = rt.conn.execute("SELECT outcome,detail_json FROM audit_log WHERE event=?", (event,)).fetchall()
    assert len(ticks) == 3 and len(rows) == 1 and rows[0]["outcome"] == "failed"
    said = [r.getMessage() for r in caplog.records if r.name == "personal_assistant.scheduler"]
    assert len(said) == 1 and "RuntimeError" in said[0]
    assert "private words" not in said[0] + rows[0]["detail_json"]


async def test_other_events_are_not_dropped_while_a_routine_runs(tmp_path):
    started, release = asyncio.Event(), asyncio.Event()

    class Slow(Mom):
        async def tasks(self, limit=20):
            started.set()
            await release.wait()
            return []

    rt, _ = make(tmp_path, Slow())
    slow = rt.routines.create(body(name="slow", tool="momentum.tasks", args={"limit": 5}))
    ev = rt.routines.create(body(name="ev", trig={"kind": "event", "spec": {"event": "briefing_generated"}}))
    task = asyncio.create_task(rt.routines.run_routine(slow["id"]))
    await asyncio.wait_for(started.wait(), 5)
    rt.routines.fire("briefing_generated", {})
    for _ in range(20):
        await asyncio.sleep(0.01)
    release.set()
    await task
    assert rt.routines.get(ev["id"])["run_count"] == 1


async def test_a_sealed_approval_is_not_proposed_twice(tmp_path):
    rt, _ = make(tmp_path)
    rt.assistant.memory.vault = v.Vault(b"\x07" * 32, DoubleBackend())
    r = rt.routines.create(body(tool="memory.remember", args={"text": "I like tea in the morning"}))
    assert (await rt.routines.run_routine(r["id"]))["status"] == "approval"
    stored = rt.conn.execute("SELECT args_json,args_enc FROM actions").fetchone()
    assert stored["args_enc"] is not None and "tea" not in stored["args_json"]
    assert "tea" not in rt.conn.execute("SELECT summary FROM routine_runs").fetchone()[0]
    audited = rt.conn.execute("SELECT detail_json FROM audit_log WHERE event='routine.run'").fetchone()
    assert "tea" not in audited[0]
    rt.conn.execute("UPDATE routines SET last_run_utc=NULL")
    assert (await rt.routines.run_routine(r["id"]))["status"] == "skipped"
    assert len(rt.store.pending()) == 1


async def test_a_run_missed_while_asleep_is_recorded_once(tmp_path, monkeypatch):
    rt, mom = make(tmp_path)
    monkeypatch.setattr("personal_assistant.data.db.now", lambda: int((D - timedelta(days=1)).timestamp()))
    r = rt.routines.create(body(trig={"kind": "time", "spec": {"at": "03:00"}}))
    assert await rt.routines.tick(D) == []
    assert await rt.routines.tick(D + timedelta(minutes=1)) == []
    assert statuses(rt, r["id"]) == ["missed"] and rt.store.pending() == []


async def test_a_routine_switched_on_after_its_time_missed_nothing(tmp_path, monkeypatch):
    rt, _ = make(tmp_path)
    clock = [int((D - timedelta(days=1)).timestamp())]
    monkeypatch.setattr("personal_assistant.data.db.now", lambda: clock[0])
    r = rt.routines.create(body(trig={"kind": "time", "spec": {"at": "03:00"}}))
    clock[0] = int(D.timestamp())
    rt.routines.update(r["id"], {"enabled": True})
    assert await rt.routines.tick(D) == [] and statuses(rt, r["id"]) == []


# ---- review of #160: unannounced cards, late-evening runs


async def test_a_new_card_is_announced_even_with_notify_off(tmp_path):
    rt, _ = make(tmp_path)
    r = rt.routines.create(body(notify=False, name="Weekly plan"))
    assert (await rt.routines.run_routine(r["id"]))["status"] == "approval"
    assert rt.routines.notifier.sent == [("Approval needed", "Weekly plan")]


async def test_the_upgrade_notice_names_the_writing_routines_once(tmp_path):
    rt, _ = make(tmp_path)
    late = {"kind": "time", "spec": {"at": "23:00"}}
    rt.routines.create(body(name="Plan", trig=late))
    rt.routines.create(body(name="Reader", tool="momentum.tasks", args={"limit": 5}, trig=late))
    off = rt.routines.create(body(name="Off", trig=late))
    rt.routines.update(off["id"], {"enabled": False})
    await rt.routines.tick(D)
    await rt.routines.tick(D + timedelta(minutes=1))
    rt.routines._notice_tried = False  # a restart
    await rt.routines.tick(D + timedelta(minutes=2))
    sent = [text for title, text in rt.routines.notifier.sent if title == "Routines need approval"]
    assert len(sent) == 1 and sent[0].endswith(": Plan")


async def test_no_upgrade_notice_for_routines_made_later(tmp_path):
    rt, _ = make(tmp_path)
    await rt.routines.tick(D)
    rt.routines.create(body(trig={"kind": "time", "spec": {"at": "23:00"}}))
    rt.routines._notice_tried = False
    await rt.routines.tick(D + timedelta(minutes=1))
    assert rt.routines.notifier.sent == []


def night(at, days=None):
    return {"kind": "time", "spec": {"at": at, **({"days": days} if days else {})}}


def made_days_before(monkeypatch, days):
    monkeypatch.setattr("personal_assistant.data.db.now", lambda: int((D - timedelta(days=days)).timestamp()))


async def test_a_late_evening_run_is_caught_up_after_midnight(tmp_path, monkeypatch):
    rt, _ = make(tmp_path)
    made_days_before(monkeypatch, 2)
    r = rt.routines.create(body(trig=night("23:30", ["wed"])))  # D is a Thursday: the day before counts
    at = D.replace(hour=0, minute=10)
    monkeypatch.setattr("personal_assistant.agent.routines.now", lambda: int(at.timestamp()))
    assert await rt.routines.tick(at) == [r["id"]]
    assert await rt.routines.tick(at + timedelta(minutes=5)) == []
    assert statuses(rt, r["id"]) == ["approval"]


async def test_an_evening_run_slept_through_is_recorded_once_next_morning(tmp_path, monkeypatch):
    rt, _ = make(tmp_path)
    made_days_before(monkeypatch, 2)
    r = rt.routines.create(body(trig=night("22:00")))
    assert await rt.routines.tick(D.replace(hour=8, minute=0)) == []
    assert await rt.routines.tick(D.replace(hour=9, minute=0)) == []
    assert statuses(rt, r["id"]) == ["missed"] and rt.store.pending() == []


async def test_a_routine_made_after_midnight_does_not_run_for_the_evening_before(tmp_path, monkeypatch):
    rt, _ = make(tmp_path)
    at = D.replace(hour=0, minute=10)
    monkeypatch.setattr("personal_assistant.data.db.now", lambda: int(at.timestamp()))
    r = rt.routines.create(body(trig=night("23:30")))
    assert await rt.routines.tick(at) == []
    assert await rt.routines.tick(at + timedelta(hours=8)) == [] and statuses(rt, r["id"]) == []
