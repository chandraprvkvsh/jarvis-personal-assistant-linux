# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""D-E5-4: quick-action idempotency survives an assistant restart (same database), keeps ids only, expires after 24 h."""

from __future__ import annotations

import json
import time
import uuid

import pytest
from fastapi.testclient import TestClient

from personal_assistant.app import create_app
from personal_assistant.console import quick as q
from personal_assistant.security import auth

from .conftest import CANARY, GOOD, ORIGIN, helpers

pytestmark = pytest.mark.enable_socket


def _client(rt):
    c = TestClient(create_app(rt.services, runtime=rt, auth=True), base_url=ORIGIN)
    assert c.get(f"/auth?t={auth.create_login_token()}", follow_redirects=False).status_code == 303
    c.cookies.set("pa_csrf", "csrfval")
    return c


def _post(c, kind, body):
    return c.post(f"/api/v1/console/quick/{kind}", json={"confirm": True, **body}, headers=GOOD)


def test_replay_after_restart_writes_once(sibs, tmp_path):
    sibs.start()
    rid = uuid.uuid4().hex
    rt = helpers.make_runtime(tmp_path, helpers.FakeModel())
    first = _post(_client(rt), "task", {"title": f"deck {CANARY}", "request_id": rid})
    assert first.status_code == 200
    rt2 = helpers.make_runtime(tmp_path, helpers.FakeModel())  # restarted: new app, same database
    second = _post(_client(rt2), "task", {"title": f"deck {CANARY}", "request_id": rid})
    assert second.status_code == 200 and second.json()["replayed"] is True
    assert second.json()["task_id"] == first.json()["task_id"]
    assert sibs.momentum_db().execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 1
    # the same id with another body after the restart is refused, not written
    third = _post(_client(rt2), "task", {"title": "something else", "request_id": rid})
    assert third.status_code == 409
    rows = [tuple(r) for r in rt2.conn.execute("SELECT * FROM quick_idempotency")]
    assert len(rows) == 1 and CANARY not in json.dumps(rows) and "deck" not in json.dumps(rows)


def test_health_text_is_never_persisted(sibs, tmp_path):
    sibs.start()
    rt = helpers.make_runtime(tmp_path, helpers.FakeModel())
    r = _post(_client(rt), "health", {"text": f"slept 5 hours {CANARY}", "request_id": uuid.uuid4().hex})
    assert r.status_code == 200
    blob = json.dumps([tuple(x) for x in rt.conn.execute("SELECT * FROM quick_idempotency")])
    assert CANARY not in blob and "slept" not in blob


def test_persistable_keeps_ids_and_fixed_replies_only():
    res = {
        "ok": True,
        "message": "Task added to the Planner.",
        "task_id": 7,
        "reply": f"owner text {CANARY}",
        "link": "http://127.0.0.1:8768/proposals/12",
        "title": CANARY,
        "note_id": "bad id with spaces",
    }
    assert q.persistable(res) == {
        "ok": True,
        "message": "Task added to the Planner.",
        "task_id": 7,
        "link": "http://127.0.0.1:8768/proposals/12",
    }
    assert "link" not in q.persistable({"link": f"http://x/?q={CANARY}"})


def test_rows_expire_after_24_hours(tmp_path):
    rt = helpers.make_runtime(tmp_path, helpers.FakeModel())
    old = int(time.time()) - 86400 - 5
    rt.conn.execute("INSERT INTO quick_idempotency VALUES('task','oldoldold1','d','{}',?)", (old,))
    idem = q.Idempotency(conn=rt.conn)
    assert idem.get(("task", "oldoldold1"), "d") is None  # expired: not replayed
    idem.put(("task", "newnewnew1"), "d2", {"ok": True, "task_id": 1})  # a write cleans up expired rows
    keys = [r[0] for r in rt.conn.execute("SELECT request_id FROM quick_idempotency")]
    assert keys == ["newnewnew1"]
    assert q.Idempotency(conn=rt.conn).get(("task", "newnewnew1"), "d2") == {
        "ok": True,
        "task_id": 1,
        "replayed": True,
    }


def test_request_id_and_ids_reject_a_trailing_newline():
    for bad in ("abcdefgh12\n", "abcdefgh12\r\n"):
        with pytest.raises(q.QuickError):
            q.common({"request_id": bad})
    assert q.common({"request_id": "abcdefgh12"}) == "abcdefgh12"
    assert q.persistable({"task_id": "7\n"}) == {} and q.persistable({"link": "http://127.0.0.1:1/x\n"}) == {}
    from personal_assistant.console.quick_api import _ids

    assert _ids({"task_id": "7\n", "note_id": 8}) == "note_id=8"
