"""D2 (fresh-install E2E): reminders could never be created and notes showed a false "refused".

- A Planner with no model answers a capture with 200 ("saved, not structured") instead of 303. The assistant said
  "Momentum: unexpected status 200" (chat) and "Planner refused that request" (quick note, 503) although the text WAS saved.
- A reminder now goes to the Planner's direct `/reminders/manual` route (no model needed); an older Planner without that
  route (404) still gets the old capture sentence.
"""

from __future__ import annotations

import sqlite3
import time
from datetime import datetime, timedelta
from typing import Any
from urllib.parse import parse_qs
from uuid import uuid4

import httpx
import pytest

from personal_assistant.adapters.base import SourceCfg
from personal_assistant.adapters.momentum import MomentumAdapter
from personal_assistant.adapters.quick_writes import QuickWrites
from personal_assistant.config import user_tz
from personal_assistant.console import quick as q
from personal_assistant.tools.base import Ctx, ToolEnv
from personal_assistant.tools.definitions import build_registry

from .test_adapters import build_db

pytestmark = pytest.mark.anyio
REG = build_registry()
URL = "http://127.0.0.1:8765"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


class Planner:
    """The Planner's form handlers as the real app answers them (see planner/tests/web/test_web_reminder_manual.py)."""

    def __init__(self, db, *, model: bool = True, manual_route: bool = True) -> None:
        self.db, self.model, self.manual_route = db, model, manual_route
        self.posts: list[tuple[str, Any]] = []

    def __call__(self, req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, headers={"set-cookie": "momentum_csrf=t; HttpOnly"})
        form = {k: v[0] for k, v in parse_qs(req.content.decode()).items()}
        self.posts.append((req.url.path, form))
        c = sqlite3.connect(self.db, isolation_level=None)
        now = int(time.time())
        if req.url.path == "/reminders/manual" and self.manual_route:
            when = form["when"].replace(" ", "T")
            row = c.execute(
                "SELECT id FROM reminders WHERE title=? AND fire_local=?", (form["title"], when)
            ).fetchone()
            rid = (
                row[0]
                if row
                else c.execute(
                    "INSERT INTO reminders(title,fire_local,class,created_utc) VALUES(?,?,'explicit',?)",
                    (form["title"], when, now),
                ).lastrowid
            )
            return httpx.Response(303, headers={"location": "/reminders?flash=x", "x-reminder-id": str(rid)})
        if req.url.path == "/capture":
            status = "proposed" if self.model else "failed"
            cid = c.execute(
                "INSERT INTO captures(source,raw_text,tz,status,created_utc) VALUES('text',?,'UTC',?,?)",
                (form["text"], status, now),
            ).lastrowid
            if self.model:
                return httpx.Response(
                    303, headers={"location": "/capture?batch=b1", "x-capture-outcome": "proposed"}
                )
            return httpx.Response(
                200,
                text="<p>Saved. Couldn't structure it.</p>",
                headers={
                    "x-capture-outcome": "saved-unparsed",
                    "x-capture-reason": "no-model",
                    "x-capture-id": str(cid),
                },
            )
        return httpx.Response(404)


def make(home, **kw):
    db = home / "momentum.db"
    build_db("momentum", db)
    app = Planner(db, **kw)
    a = MomentumAdapter(SourceCfg("momentum", URL, db), transport=httpx.MockTransport(app))
    return a, app, db


def ctx(a):
    return Ctx(turn_id=uuid4(), idempotency_key="k", tainted=False, env=ToolEnv(momentum=a))


async def run(name, a, **args):
    tool = REG.get(name)
    return await tool.run(tool.spec.args_model(**args), ctx(a))


def future() -> str:
    return (datetime.now(user_tz()) + timedelta(days=1)).strftime("%Y-%m-%dT09:30")


@pytest.mark.parametrize("model", [True, False])
async def test_add_reminder_writes_a_real_reminder_row_with_or_without_a_planner_model(home, model):
    a, app, db = make(home, model=model)
    when = future()
    r = await run("momentum.add_reminder", a, title="call the CA", when=when)
    assert r.ok, r.summary
    assert app.posts[0][0] == "/reminders/manual" and app.posts[0][1]["when"] == when
    row = sqlite3.connect(db).execute("SELECT title,fire_local FROM reminders").fetchone()
    assert row == ("call the CA", when)
    assert r.data["reminder_id"] and "Accept the reminder proposal" not in r.summary
    assert "Reminder set" in r.summary and when[:10] in r.summary


async def test_add_reminder_falls_back_to_capture_on_an_older_planner(home):
    a, app, _ = make(home, manual_route=False)
    r = await run("momentum.add_reminder", a, title="call the CA", when=future())
    assert r.ok and [p[0] for p in app.posts] == ["/reminders/manual", "/capture"]
    assert "Accept the reminder proposal" in r.summary


async def test_capture_note_without_a_planner_model_is_saved_with_a_plain_warning(home):
    a, _, _ = make(home, model=False)
    res = await a.capture_note("ring the vet")
    assert res["id"] and res["status"] == "unstructured"
    assert res["warning"] == "Saved to Planner without parsing, because Planner has no model configured."
    r = await run("momentum.capture_note", a, text="ring the vet")
    assert r.ok and "without parsing" in r.summary and "unexpected status" not in r.summary


async def test_capture_note_held_by_the_planner_is_not_reported_as_saved(home):
    db = home / "m.db"
    build_db("momentum", db)

    def held(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, headers={"set-cookie": "momentum_csrf=t; HttpOnly"})
        return httpx.Response(200, text="support", headers={"x-capture-outcome": "held"})

    a = MomentumAdapter(SourceCfg("momentum", URL, db), transport=httpx.MockTransport(held))
    res = await a.capture_note("some text")
    assert res["status"] == "held" and res.get("id") is None


async def test_quick_note_without_a_planner_model_is_ok_with_warning_not_503(home):
    a, app, db = make(home, model=False)
    w = QuickWrites(
        {"momentum": SourceCfg("momentum", URL, db)}, transports={"momentum": httpx.MockTransport(app)}
    )
    out = await q.do_note(w, {"text": "ring the vet"}, "rid-12345678")
    assert out["ok"] is True and out["capture_id"]
    assert out["warning"] == "Saved to Planner without parsing, because Planner has no model configured."
    assert out["message"] in q.FIXED_REPLIES


@pytest.mark.parametrize("model", [True, False])
async def test_quick_reminder_writes_the_row(home, model):
    a, app, db = make(home, model=model)
    w = QuickWrites(
        {"momentum": SourceCfg("momentum", URL, db)}, transports={"momentum": httpx.MockTransport(app)}
    )
    when = future()
    p = q.parse_reminder({"text": "call the CA", "when": when, "request_id": "rid-12345678", "confirm": True})
    out = await q.do_reminder(w, p, "rid-12345678")
    assert out["ok"] and out["reminder_id"]
    assert sqlite3.connect(db).execute("SELECT title,fire_local FROM reminders").fetchone() == (
        "call the CA",
        when,
    )


def test_quick_reminder_validation():
    with pytest.raises(q.QuickError):
        q.parse_reminder({"text": "x", "when": "tomorrow", "request_id": "rid-12345678"})
    with pytest.raises(q.QuickError):
        q.parse_reminder({"text": "x", "when": "2020-01-01T09:00", "request_id": "rid-12345678"})  # past
    with pytest.raises(q.QuickError):
        q.parse_reminder({"text": "", "when": future(), "request_id": "rid-12345678"})
    p = q.parse_reminder(
        {"text": " call  mom ", "when": future().replace("T", " "), "request_id": "rid-12345678"}
    )
    assert p == {"text": "call mom", "when": future()}
