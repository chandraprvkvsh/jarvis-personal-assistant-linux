# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""The console's fired-reminder list with Done / Snooze 10 min (authenticated, through the Planner's own routes).
The Planner is a fake HTTP app on a loopback port >= 28000 over a Planner-schema database in the sandbox."""

from __future__ import annotations

import json
import sqlite3
import time

import pytest

from .conftest import GOOD, form_ok, momentum_handler

pytestmark = pytest.mark.enable_socket


def _planner(env, now: int) -> None:
    c = env.sibs.momentum_db()
    for rid, title, due, status in [(1, "call the bank", now - 60, "delivered"), (2, "pay rent", now - 30, "claimed"),
                                    (3, "later today", now + 3600, "pending"), (4, "done already", now - 90, "acknowledged"),
                                    (5, "long ago", now - 8 * 3600, "delivered")]:  # fmt: skip
        c.execute("INSERT INTO reminders(id,title,fire_local,tz,class,active,created_utc) VALUES(?,?,?,?,?,?,?)",
                  (rid, title, "2026-12-23T09:00", "Asia/Kolkata", "explicit", 1, now - 86400))  # fmt: skip
        c.execute("INSERT INTO reminder_instances(id,reminder_id,occurrence_key,due_local,tz,due_utc,status) "
                  "VALUES(?,?,?,?,?,?,?)", (rid + 10, rid, "once", "x", "Asia/Kolkata", due, status))  # fmt: skip
    c.execute("INSERT INTO settings(key,value_json,updated_utc) VALUES('daemon_heartbeat_utc',?,?)",
              (json.dumps(now - 5), now))  # fmt: skip
    c.close()

    def handler(fake, method, path, query, headers, body):
        if method == "POST" and path.startswith("/instances/"):
            form, good = form_ok(fake, "momentum_csrf", headers, body)
            if not good:
                return 403, {}, b""
            iid, verb = int(path.split("/")[2]), path.split("/")[3]
            db = sqlite3.connect(fake.db, isolation_level=None)
            if verb == "ack":
                db.execute("UPDATE reminder_instances SET status='acknowledged' WHERE id=?", (iid,))
            elif verb == "snooze":
                fake.state.setdefault("snoozed", []).append((iid, form.get("option")))
                db.execute("UPDATE reminder_instances SET status='pending', due_utc=due_utc+600, "
                           "snooze_count=snooze_count+1 WHERE id=?", (iid,))  # fmt: skip
            return 303, {"location": "/"}, b""
        return momentum_handler(fake, method, path, query, headers, body)

    env.sibs.fakes["momentum"].handler = handler
    env.sibs.start("momentum")


def test_fired_list_shows_what_fired_and_is_not_handled(env):
    now = int(time.time())
    _planner(env, now)
    r = env.c.get("/api/v1/reminders/fired")
    assert r.status_code == 200, r.text
    body = r.json()
    assert [i["instance_id"] for i in body["items"]] == [
        12,
        11,
    ]  # newest first; not later/acked/older than 6 h
    assert body["items"][0]["title"] == "pay rent" and body["clock"]["running"] is True


def test_done_acknowledges_in_the_planner_and_leaves_the_list(env):
    now = int(time.time())
    _planner(env, now)
    r = env.c.post("/api/v1/reminders/11/done", headers=GOOD)
    assert r.status_code == 200 and r.json()["ok"] is True, r.text
    assert [i["instance_id"] for i in env.c.get("/api/v1/reminders/fired").json()["items"]] == [12]


def test_snooze_defaults_to_ten_minutes(env):
    now = int(time.time())
    _planner(env, now)
    r = env.c.post("/api/v1/reminders/12/snooze", json={}, headers=GOOD)
    assert r.status_code == 200 and r.json()["ok"] is True, r.text
    assert env.sibs.fakes["momentum"].state["snoozed"] == [(12, "10m")]
    assert [i["instance_id"] for i in env.c.get("/api/v1/reminders/fired").json()["items"]] == [11]


def test_bad_snooze_option_is_refused(env):
    _planner(env, int(time.time()))
    r = env.c.post("/api/v1/reminders/12/snooze", json={"option": "forever"}, headers=GOOD)
    assert r.status_code == 422


def test_writes_need_the_csrf_header(env):
    _planner(env, int(time.time()))
    r = env.c.post("/api/v1/reminders/11/done", headers={"Origin": GOOD["Origin"]})
    assert r.status_code in (401, 403)
    assert not env.sibs.fakes["momentum"].posts("/instances/11/ack")


def test_unauthenticated_read_is_refused(env):
    from fastapi.testclient import TestClient

    anon = TestClient(env.c.app, base_url=GOOD["Origin"])
    assert anon.get("/api/v1/reminders/fired").status_code in (401, 403)


def test_console_page_includes_the_reminder_banner():
    from pathlib import Path

    import personal_assistant

    page = Path(personal_assistant.__file__).parent / "web" / "templates" / "console.html"
    assert '<script type="module" src="/static/js/reminderbanner.js"></script>' in page.read_text()
