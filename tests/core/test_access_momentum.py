import sqlite3
import time
from datetime import datetime, timedelta
from urllib.parse import parse_qs
from uuid import uuid4

import httpx
import pytest

from personal_assistant.adapters.base import SourceCfg, SourceUnavailable
from personal_assistant.adapters.momentum import MomentumAdapter
from personal_assistant.agent.policy import decide
from personal_assistant.config import user_tz
from personal_assistant.contracts.settings import AppSettings
from personal_assistant.contracts.tools import RiskTier
from personal_assistant.tools.base import Ctx, ToolEnv
from personal_assistant.tools.definitions import build_registry

from .test_adapters import build_db

pytestmark = pytest.mark.anyio
REG = build_registry()


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def day(offset: int) -> str:
    return (datetime.now(user_tz()).date() + timedelta(days=offset)).isoformat()


class FakeMomentum:
    """Mimics the form handlers of ack, reschedule and capture, writing the same rows the real app would."""

    def __init__(self, db, *, slot=True):
        self.db, self.slot, self.posts = db, slot, []

    def __call__(self, req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, headers={"set-cookie": "momentum_csrf=t; HttpOnly"})
        form = {k: v[0] for k, v in parse_qs(req.content.decode()).items()}
        self.posts.append((req.url.path, form))
        if form.get("csrf_token") != "t" or req.headers.get("origin") != "http://127.0.0.1:8765":
            return httpx.Response(403)
        c = sqlite3.connect(self.db, isolation_level=None)
        now = int(time.time())
        if req.url.path.endswith("/ack"):
            c.execute("UPDATE reminder_instances SET status='acknowledged' WHERE id=1")
            return httpx.Response(303, headers={"location": "/"})
        if req.url.path.endswith("/reschedule"):
            if not self.slot:
                return httpx.Response(303, headers={"location": "/"})
            c.execute(
                "INSERT INTO proposals(batch_id,origin,kind,payload_json,created_utc) VALUES('b9','replan','time_block','{}',?)",
                (now,),
            )
            return httpx.Response(303, headers={"location": "/capture?batch=b9"})
        if req.url.path == "/capture":
            c.execute(
                "INSERT INTO captures(source,raw_text,tz,status,created_utc) VALUES('text',?,'UTC','proposed',?)",
                (form["text"], now),
            )
            return httpx.Response(303, headers={"location": "/capture?batch=b1"})
        return httpx.Response(404)


def setup(home, **kw):
    db = home / "momentum.db"
    c = build_db("momentum", db)
    t = int(time.time())
    for i, (title, due, status) in enumerate(
        [
            ("Overdue thing", day(-2), "active"),
            ("Due today", day(0), "active"),
            ("Next week", day(5), "active"),
            ("Far away", day(40), "active"),
            ("Already done", day(1), "done"),
            ("No date", None, "active"),
        ],
        1,
    ):
        c.execute(
            "INSERT INTO tasks(id,title,next_action,due_date,status,created_utc,updated_utc) VALUES(?,?,?,?,?,?,?)",
            (i, title, "x", due, status, t, t),
        )
    c.execute(
        "INSERT INTO goals(statement,target_date,created_utc,updated_utc) VALUES('Ship v1',?,?,?)",
        (day(3), t, t),
    )
    c.execute(
        "INSERT INTO reminders(id,title,fire_local,class,created_utc) VALUES(1,'Call mom','x','explicit',?)",
        (t,),
    )
    c.execute(
        "INSERT INTO reminder_instances(id,reminder_id,occurrence_key,due_local,tz,due_utc,status) VALUES(1,1,'k','x','UTC',?,'pending')",
        (t,),
    )
    app = FakeMomentum(db, **kw)
    a = MomentumAdapter(
        SourceCfg("momentum", "http://127.0.0.1:8765", db), transport=httpx.MockTransport(app)
    )
    return a, app, db


def ctx(a):
    return Ctx(turn_id=uuid4(), idempotency_key="k", tainted=False, env=ToolEnv(momentum=a))


async def run(name, a, **args):
    tool = REG.get(name)
    return await tool.run(tool.spec.args_model(**args), ctx(a))


def tier(name, **kw):
    return decide(
        REG.get(name).spec, kill_switch=False, sources=AppSettings().sources, tainted=kw.get("tainted", False)
    )


def test_tiers_are_right():
    assert tier("momentum.deadlines").tier == RiskTier.READ
    assert tier("momentum.ack_reminder").tier == RiskTier.LOW
    assert tier("momentum.reschedule_task").tier == RiskTier.LOW
    assert tier("momentum.add_reminder").tier == RiskTier.CONFIRM
    assert tier("momentum.ack_reminder", tainted=True).tier == RiskTier.CONFIRM


async def test_deadlines_window_overdue_and_goals(home):
    a, app, _ = setup(home)
    res = await run("momentum.deadlines", a, days=7)
    titles = [r["title"] for r in res.data]
    assert titles == ["Overdue thing", "Due today", "Ship v1", "Next week"]
    assert res.data[0]["overdue"] and res.data[0]["days_left"] == -2
    assert "1 overdue" in res.summary and app.posts == []  # read-only: no HTTP write
    res = await run("momentum.deadlines", a, days=7, include_overdue=False)
    assert "Overdue thing" not in [r["title"] for r in res.data]
    res = await run("momentum.deadlines", a, days=60)
    assert "Far away" in [r["title"] for r in res.data] and "Already done" not in [
        r["title"] for r in res.data
    ]


async def test_deadlines_empty(home):
    a, _, _ = setup(home)
    res = await run("momentum.deadlines", a, days=0, include_overdue=False)
    assert [r["title"] for r in res.data] == ["Due today"]


async def test_ack_posts_once_and_is_idempotent(home):
    a, app, _ = setup(home)
    r1 = await run("momentum.ack_reminder", a, instance_id=1)
    assert r1.ok and "Acknowledged" in r1.summary and app.posts[0][0] == "/instances/1/ack"
    r2 = await run("momentum.ack_reminder", a, instance_id=1)
    assert "already" in r2.summary and len(app.posts) == 1
    with pytest.raises(SourceUnavailable):
        await a.ack(99)


async def test_reschedule_is_proposal_only(home):
    a, app, db = setup(home)
    r = await run("momentum.reschedule_task", a, task_id=2, when="tomorrow")
    assert r.ok and "Nothing moves until you accept" in r.summary and r.data["proposals"] == 1
    assert app.posts[0] == ("/tasks/2/reschedule", {"when": "tomorrow", "csrf_token": "t"})
    c = sqlite3.connect(db)
    assert c.execute("SELECT due_date FROM tasks WHERE id=2").fetchone()[0] == day(0)  # task untouched


async def test_reschedule_no_slot(home):
    a, _, _ = setup(home, slot=False)
    r = await run("momentum.reschedule_task", a, task_id=2)
    assert r.ok and r.data["proposals"] == 0 and "no new slot" in r.summary


async def test_add_reminder_goes_through_capture_and_rejects_the_past(home):
    a, app, _ = setup(home)
    future = (datetime.now(user_tz()) + timedelta(days=1)).strftime("%Y-%m-%dT09:30")
    r = await run("momentum.add_reminder", a, title="call the CA", when=future)
    assert r.ok and "Accept the reminder proposal" in r.summary
    # the direct route is tried first; this fake Planner has none (404), so the old capture sentence follows
    assert [p[0] for p in app.posts] == ["/reminders/manual", "/capture"]
    assert app.posts[-1][1]["text"] == f"Remind me to call the CA on {future[:10]} at 09:30"
    n = len(app.posts)
    r = await run("momentum.add_reminder", a, title="x", when="2020-01-01T09:00")
    assert not r.ok and len(app.posts) == n
    with pytest.raises(ValueError):
        REG.get("momentum.add_reminder").spec.args_model(title="x", when="tomorrow morning")
