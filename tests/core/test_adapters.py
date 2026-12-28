import hashlib
import os
import sqlite3
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from personal_assistant.adapters.base import SourceCfg, SourceUnavailable
from personal_assistant.adapters.business_hub import BusinessHubAdapter
from personal_assistant.adapters.focus_shield import FocusShieldAdapter
from personal_assistant.adapters.momentum import MomentumAdapter
from personal_assistant.adapters.ops import OpsServiceImpl, days_until
from personal_assistant.adapters.sqlite_ro import Unavailable, open_ro
from personal_assistant.adapters.vitalis import VitalisAdapter
from personal_assistant.adapters.web_form import WebFormClient, WriteError
from personal_assistant.data import db as dbmod
from personal_assistant.memory.store import SettingsStore
from personal_assistant.tools.base import ToolEnv

pytestmark = pytest.mark.anyio
FIX = Path(__file__).parent.parent / "fixtures" / "schemas"
VERSIONS = {"momentum": 2, "vitalis": 3, "business_hub": 3, "focus_shield": 2}


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def build_db(app: str, path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, isolation_level=None)
    for f in sorted((FIX / app).glob("*.sql")):
        conn.executescript(f.read_text())
    conn.execute(f"PRAGMA user_version={VERSIONS[app]}")
    return conn


def cfg(name, home, db=True, **kw):
    return SourceCfg(name=name, url="http://127.0.0.1:1", db=(home / f"{name}.db") if db else None, **kw)


def test_sqlite_ro_refuses_symlink_and_outside_home(home, tmp_path):
    real = home / "x.db"
    sqlite3.connect(real).close()
    link = home / "l.db"
    link.symlink_to(real)
    with pytest.raises(Unavailable):
        open_ro(link)
    with pytest.raises(Unavailable):
        open_ro(Path("/etc/hostname"))
    conn = open_ro(real)
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("CREATE TABLE t(x)")


class FakeMomentumApp:
    """Mimics momentum's CSRF/Origin rules and inserts rows like the real form handlers."""

    def __init__(self, db: Path):
        self.db = db
        self.posts: list[Any] = []

    def __call__(self, req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, headers={"set-cookie": "momentum_csrf=tok123; HttpOnly"})
        form = dict(x.split("=", 1) for x in req.content.decode().split("&"))
        self.posts.append((req.url.path, form, req.headers.get("origin")))
        if form.get("csrf_token") != "tok123" or req.headers.get("origin") != "http://127.0.0.1:8765":
            return httpx.Response(403)
        c = sqlite3.connect(self.db, isolation_level=None)
        t = int(time.time())
        if req.url.path == "/capture/manual":
            from urllib.parse import unquote_plus

            c.execute(
                "INSERT INTO tasks(title,next_action,created_utc,updated_utc) VALUES(?,?,?,?)",
                (unquote_plus(form["title"]), "do", t, t),
            )
        elif req.url.path.endswith("/done"):
            c.execute("UPDATE tasks SET status='done', completed_utc=? WHERE id=1", (t,))
        elif req.url.path.endswith("/snooze"):
            # like momentum's repo.snooze: status goes back to 'pending', due moves, counter increments
            c.execute(
                "UPDATE reminder_instances SET status='pending', due_utc=due_utc+3600, snooze_count=snooze_count+1 WHERE id=1"
            )
        return httpx.Response(303, headers={"location": "/"})


async def test_momentum_reads_and_writes(home):
    db = home / "momentum.db"
    c = build_db("momentum", db)
    t = int(time.time())
    c.execute(
        "INSERT INTO tasks(id,title,next_action,created_utc,updated_utc,due_date) VALUES(1,'Write deck','open file',?,?,'2027-01-01')",
        (t, t),
    )
    c.execute("INSERT INTO goals(statement,created_utc,updated_utc) VALUES('Ship v1',?,?)", (t, t))
    c.execute(
        "INSERT INTO reminders(id,title,fire_local,class,created_utc) VALUES(1,'Call mom','x','explicit',?)",
        (t,),
    )
    c.execute(
        "INSERT INTO reminder_instances(reminder_id,occurrence_key,due_local,tz,due_utc,status) VALUES(1,'k','x','UTC',?,'pending')",
        (t + 600,),
    )
    app = FakeMomentumApp(db)
    a = MomentumAdapter(
        SourceCfg("momentum", "http://127.0.0.1:8765", db), transport=httpx.MockTransport(app)
    )
    assert a.schema_version() == 2
    assert (await a.tasks())[0]["title"] == "Write deck"
    assert (await a.goals())[0]["statement"] == "Ship v1"
    assert (await a.reminders())[0]["title"] == "Call mom"
    assert await a.proposals() == []
    res = await a.add_task("New thing", due_date="2027-02-01")
    assert (
        res["id"] and app.posts[0][1]["csrf_token"] == "tok123" and app.posts[0][2] == "http://127.0.0.1:8765"
    )
    assert "priority" not in app.posts[0][1]  # absent unless said: the Planner keeps its default
    await a.add_task("Urgent thing", due_date="2027-02-01", priority=1)
    assert app.posts[-1][1]["priority"] == "1"
    await a.mark_done(1)
    # regression: the DB moved (status stays 'pending', snooze_count 0 -> 1) and the tool must report success
    assert await a.snooze(1, "1h") == {"id": 1}
    assert (
        await a._rows(
            "reminder_instances", {"id", "snooze_count"}, "SELECT snooze_count FROM reminder_instances"
        )
    )[0]["snooze_count"] == 1


async def test_momentum_snooze_that_changed_nothing_is_reported(home):
    db = home / "momentum.db"
    c = build_db("momentum", db)
    t = int(time.time())
    c.execute(
        "INSERT INTO reminders(id,title,fire_local,class,created_utc) VALUES(1,'x','x','explicit',?)", (t,)
    )
    c.execute(
        "INSERT INTO reminder_instances(reminder_id,occurrence_key,due_local,tz,due_utc,status) VALUES(1,'k','x','UTC',?,'pending')",
        (t + 600,),
    )
    noop = httpx.MockTransport(
        lambda r: (
            httpx.Response(200, headers={"set-cookie": "momentum_csrf=tok123"})
            if r.method == "GET"
            else httpx.Response(303, headers={"location": "/"})
        )
    )
    a = MomentumAdapter(SourceCfg("momentum", "http://127.0.0.1:8765", db), transport=noop)
    with pytest.raises(SourceUnavailable):
        await a.snooze(1, "1h")


async def test_momentum_unavailable_when_db_missing(home):
    a = MomentumAdapter(cfg("momentum", home))
    with pytest.raises(SourceUnavailable):
        await a.tasks()


async def test_web_form_requires_303_and_loopback():
    with pytest.raises(WriteError):
        WebFormClient("http://example.org", "c")

    def h(req):
        return (
            httpx.Response(200, headers={"set-cookie": "c=1"}) if req.method == "GET" else httpx.Response(200)
        )

    with pytest.raises(WriteError):
        await WebFormClient("http://127.0.0.1:1", "c", transport=httpx.MockTransport(h)).post_form("/x", {})


async def test_vitalis_reads_and_quick_log_filters_fields(home):
    c = build_db("vitalis", home / "vitalis.db")
    t = int(time.time())
    c.execute(
        "INSERT INTO notifications(kind,soft,local_date,title,body,channel,delivered_ok,created_utc) VALUES('digest',0,'2027-01-01','Drink water','b','inbox_only',1,?)",
        (t,),
    )
    seen = {}

    def h(req):
        if req.method == "GET":
            return httpx.Response(200, headers={"set-cookie": "hl_csrf=z"})
        seen["path"], seen["body"] = req.url.path, req.content.decode()
        # a real save adds a row: a 303 with no new row is reported as "did not save"
        c.execute(
            "INSERT INTO mood_log(mood_as_stated,logged_local,original_text,tz,created_utc,updated_utc) "
            "VALUES('ok','2027-01-01T09:00','ok','Asia/Kolkata',?,?)",
            (t, t),
        )
        return httpx.Response(303, headers={"location": "/log"})

    a = VitalisAdapter(
        cfg("vitalis", home, url_ok=True)
        if False
        else SourceCfg("vitalis", "http://127.0.0.1:8766", home / "vitalis.db"),
        transport=httpx.MockTransport(h),
    )
    assert a.schema_version() == 3
    d = await a.today()
    assert d["notifications"][0]["title"] == "Drink water"
    await a.quick_log("mood", {"mood": "ok", "rating": "3", "evil": "x"})
    assert seen["path"] == "/log/mood" and "evil" not in seen["body"] and "csrf_token=z" in seen["body"]
    with pytest.raises(SourceUnavailable):
        await a.quick_log("lab", {})


def token(home, name, mode=0o600):
    p = home / name
    p.write_text("secret-token\n")
    os.chmod(p, mode)
    return p


async def test_business_hub_contract(home):
    seen = []

    def h(req):
        seen.append((req.method, req.url.path, dict(req.headers)))
        if req.url.path.endswith("/tasks") and req.method == "POST":
            return httpx.Response(201, json={"id": 4, "write_id": 9, "undo_until_utc": 99})
        if req.url.path.endswith("/deals"):
            return httpx.Response(200, json={"schema_version": 1, "deals": []})
        return httpx.Response(200, json={"undone": True})

    a = BusinessHubAdapter(
        SourceCfg("business_hub", "http://127.0.0.1:8767", None, token(home, "r"), token(home, "w")),
        transport=httpx.MockTransport(h),
    )
    assert await a.deals() == []
    r = await a.add_task({"title": "x", "kind": "follow_up"}, "11111111-1111-1111-1111-111111111111")
    assert r["write_id"] == 9
    await a.undo(9)
    m, path, hdr = seen[1]
    assert path == "/api/assistant/v1/tasks" and hdr["authorization"] == "Bearer secret-token"
    assert hdr["idempotency-key"] and "origin" not in hdr
    assert seen[2][1] == "/api/assistant/v1/writes/9/undo"


async def test_token_file_mode_enforced(home):
    a = FocusShieldAdapter(
        SourceCfg("focus_shield", "http://127.0.0.1:8768", None, None, token(home, "bad", 0o644)),
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={})),
    )
    with pytest.raises(SourceUnavailable, match="0600"):
        await a.categories()


async def test_focus_shield_status_needs_no_token(home):
    a = FocusShieldAdapter(
        SourceCfg("focus_shield", "http://127.0.0.1:8768"),
        transport=httpx.MockTransport(
            lambda r: httpx.Response(200, json={"schema_version": 1, "targets": []})
        ),
    )
    assert (await a.status())["schema_version"] == 1


async def _fellowship_setting(store):
    from personal_assistant.contracts.settings import Countdown

    cur = store.get_sync()
    cur.countdowns = [Countdown(label="Fellowship deadline", date="2027-03-01")]
    await store.put(cur)


async def test_ops_cards_ok_stale_unavailable_and_fellowship(tmp_path, home):
    conn = dbmod.connect(tmp_path / "a.db")
    settings = SettingsStore(conn)
    await _fellowship_setting(settings)  # no countdown by default since the user adds one
    state = {"fail": False}

    class FG:
        async def status(self):
            if state["fail"]:
                raise SourceUnavailable("focus-shield is not reachable")
            return {"targets": [{"key": "gym", "done": 1, "target": 3, "pace": "on_track"}]}

    ops = OpsServiceImpl(ToolEnv(focus_shield=FG()), conn, settings, cache_ttl_s=0)
    snap = await ops.snapshot()
    cards = {c.id: c for c in snap.cards}
    assert len(cards) == 9 and cards["focus"].state == "ok"
    assert cards["today"].state == "unavailable" and "not configured" in cards["today"].reason
    fellowship = cards["fellowship"]
    assert (
        fellowship.state == "ok"
        and fellowship.items[0].label == "Fellowship deadline"
        and fellowship.items[0].detail == "2027-03-01"
    )
    state["fail"] = True
    cards = {c.id: c for c in (await ops.snapshot()).cards}
    assert cards["focus"].state == "stale" and cards["focus"].items


def test_days_until():
    from datetime import date

    assert days_until("2027-02-15", date(2027, 2, 1)) == 14


@pytest.mark.parametrize(
    "app,real",
    [
        ("momentum", "momentum/src/momentum"),
        ("vitalis", "vitalis/src/vitalis"),
        ("business_hub", "business-hub/src/business_hub"),
        ("focus_shield", "focus-shield/src/focus_shield"),
    ],
)
def test_contract_drift_migrations(app, real):
    projects = Path(__file__).resolve().parents[2]  # sibling repos live next to this checkout
    real_root = projects / real / "db" / "migrations"
    if not real_root.is_dir():
        pytest.skip("real sibling repo not present")
    for f in sorted(real_root.glob("*.sql")):
        mine = FIX / app / f.name
        assert mine.exists(), f"new migration {f.name} not copied"
        assert hashlib.sha256(mine.read_bytes()).hexdigest() == hashlib.sha256(f.read_bytes()).hexdigest(), (
            f"{f.name} drifted"
        )


async def test_fellowship_card_skips_a_passed_application_deadline(tmp_path):
    conn = dbmod.connect(tmp_path / "y.db")

    class FH:
        async def applications(self, limit=50):
            return [{"program": "Fellowship Program", "cycle_label": "Summer", "deadline_date": "2020-11-02"}]

    store = SettingsStore(conn)
    await _fellowship_setting(store)
    ops = OpsServiceImpl(ToolEnv(business_hub=FH()), conn, store, cache_ttl_s=0)
    fellowship = {c.id: c for c in (await ops.snapshot()).cards}["fellowship"]
    assert fellowship.items[0].label == "Fellowship deadline" and "ago" not in (
        fellowship.items[0].value or ""
    )


async def test_ops_card_reason_is_plain_and_pace_is_spoken(tmp_path):
    from personal_assistant.adapters.sqlite_ro import Unavailable

    conn = dbmod.connect(tmp_path / "r.db")

    class Mom:
        async def time_blocks_today(self):
            raise Unavailable("database file not found")

        async def tasks(self, limit=8):
            raise Unavailable("database file not found")

    class FG:
        async def status(self):
            return {"targets": [{"key": "gym", "done": 3, "target": 3, "pace": "target_met"}]}

    ops = OpsServiceImpl(ToolEnv(momentum=Mom(), focus_shield=FG()), conn, SettingsStore(conn), cache_ttl_s=0)
    cards = {c.id: c for c in (await ops.snapshot()).cards}
    assert cards["today"].reason == "Momentum's data file was not found. Is it installed?"
    assert cards["focus"].items[0].detail == "target met"
