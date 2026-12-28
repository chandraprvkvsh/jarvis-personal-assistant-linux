# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
from __future__ import annotations

import ast
import asyncio
import json
import logging
import sqlite3
import uuid
from pathlib import Path

import pytest

from personal_assistant import paths
from personal_assistant.agent.crisis import check_crisis

from .conftest import CANARY, GOOD, ORIGIN, helpers

pytestmark = pytest.mark.enable_socket
SRC = Path(__file__).resolve().parents[2] / "src" / "personal_assistant"


def jbody(r):
    return r.json()


# ------------------------------------------------------------------------------------------------ guards
def test_requires_session(env):
    from fastapi.testclient import TestClient

    anon = TestClient(env.c.app, base_url=ORIGIN)
    assert anon.post("/api/v1/console/quick/task", json={}, headers=GOOD).status_code == 401
    assert anon.get("/api/v1/console/overview").status_code == 401


def test_origin_and_csrf(env):
    env.sibs.start()
    url = "/api/v1/console/quick/task"
    body = {"title": "x", "request_id": "r" * 10, "confirm": True}
    assert env.c.post(url, json=body).status_code == 403
    assert (
        env.c.post(
            url, json=body, headers={"Origin": "http://evil.example", "X-CSRF-Token": "csrfval"}
        ).status_code
        == 403
    )
    assert env.c.post(url, json=body, headers={"Origin": ORIGIN, "X-CSRF-Token": "nope"}).status_code == 403
    assert env.c.post(url, json=body, headers={"Origin": ORIGIN}).status_code == 403
    assert env.sibs.fakes["momentum"].posts() == []


def test_kill_switch_refuses_writes_but_reads_work(env):
    env.sibs.start()
    assert env.c.post("/api/v1/kill", json={"on": True}, headers=GOOD).status_code == 200
    for kind, body in {"task": {"title": "t"}, "note": {"text": "n"}, "focus": {"kind": "distraction"},
                       "lead": {"org": "Acme", "note": "n"}, "health": {"text": "slept badly"},
                       "relationship": {"text": "we talked"}}.items():  # fmt: skip
        r = env.post(kind, body)
        assert r.status_code == 409, kind
    assert all(not f.posts() for f in env.sibs.fakes.values())
    assert env.c.get("/api/v1/console/overview").status_code == 200


def test_body_size_cap(env):
    r = env.post("note", {"text": "x" * 20000})
    assert r.status_code == 413
    r = env.c.post(
        "/api/v1/console/quick/note",
        content=b"{" + b" " * 17000 + b"}",
        headers={**GOOD, "content-type": "application/json"},
    )
    assert r.status_code == 413


@pytest.mark.parametrize(
    ("kind", "body", "field"),
    [
        ("task", {"title": "x" * 201}, "title"),
        ("task", {"title": ""}, "title"),
        ("task", {"title": "ok", "due": "tomorrow"}, "due"),
        ("task", {"title": "ok", "due": "2027-02-30"}, "due"),
        ("task", {"title": 5}, "title"),
        ("task", {"title": "ok", "surprise": 1}, "surprise"),
        ("note", {"text": "x" * 2001}, "text"),
        ("focus", {"kind": "nap"}, "kind"),
        ("focus", {"kind": "distraction", "note": "x" * 201}, "note"),
        ("focus", {"kind": "distraction", "minutes": 0}, "minutes"),
        ("lead", {"org": "x" * 121, "note": "n"}, "org"),
        ("lead", {"org": "A", "note": "x" * 1001}, "note"),
        ("lead", {"org": "A", "note": "n", "next_followup": "soon"}, "next_followup"),
        ("health", {"text": "x" * 2001}, "text"),
        ("relationship", {"text": "x" * 501}, "text"),
        ("relationship", {}, "text"),
    ],
)
def test_field_validation_names_the_field(env, kind, body, field):
    r = env.post(kind, body)
    assert r.status_code == 422, r.text
    assert r.json()["field"] == field
    assert "x" * 50 not in r.text  # the value is never echoed


def test_confirm_and_request_id_required(env):
    env.sibs.start()
    url = "/api/v1/console/quick/task"
    for bad in ({"title": "t", "request_id": "r" * 10}, {"title": "t", "request_id": "r" * 10, "confirm": "true"},
                {"title": "t", "request_id": "r" * 10, "confirm": False}):  # fmt: skip
        r = env.c.post(url, json=bad, headers=GOOD)
        assert r.status_code == 422 and r.json()["field"] == "confirm"
    r = env.c.post(url, json={"title": "t", "confirm": True}, headers=GOOD)
    assert r.status_code == 422 and r.json()["field"] == "request_id"
    assert env.sibs.fakes["momentum"].posts() == []


HOSTILE = [
    b"", b"\xff\xfe\x00", b"[]", b"null", b'"str"', b"{" * 5000, b"[" * 100000, b'{"title": "' + b"\\u0000" * 500 + b'"}',
    b'{"title": 1e999}', b'{"title": {"a": {"b": [1,2,{"c":null}]}}}', b'{"request_id": "' + b"\xf0\x9f" + b'"}',
    json.dumps({"request_id": "abcdefgh12", "confirm": True, "title": "\u202e\x00\x07evil\u2066", "due": "\x00"}).encode(),
    json.dumps({"request_id": "abcdefgh12", "confirm": True, "text": "\ud800"}).encode("utf-8", "surrogatepass"),
]  # fmt: skip


@pytest.mark.parametrize("kind", ["task", "note", "focus", "lead", "health", "relationship"])
def test_hostile_input_never_5xx(env, kind):
    env.sibs.start()
    for raw in HOSTILE:
        r = env.c.post(
            f"/api/v1/console/quick/{kind}", content=raw, headers={**GOOD, "content-type": "application/json"}
        )
        assert r.status_code < 500, (kind, raw[:40], r.status_code, r.text)


def test_control_characters_are_stripped(env):
    env.sibs.start()
    r = env.post("task", {"title": "a\x00b\x07c\u202ed\u2066 e"})
    assert r.status_code == 200, r.text
    assert env.sibs.momentum_db().execute("SELECT title FROM tasks").fetchone()[0] == "abcd e"


# ------------------------------------------------------------------------------------------------ writes
def test_task(env):
    env.sibs.start()
    r = env.post("task", {"title": "Write the deck", "due": "2027-03-01"})
    assert r.status_code == 200 and r.json()["ok"] is True and isinstance(r.json()["task_id"], int)
    row = env.sibs.momentum_db().execute("SELECT title,due_date FROM tasks").fetchone()
    assert tuple(row) == ("Write the deck", "2027-03-01")


def test_note(env):
    env.sibs.start()
    r = env.post("note", {"text": "idea: ship it"})
    assert r.status_code == 200 and r.json()["capture_id"]
    assert env.sibs.momentum_db().execute("SELECT raw_text FROM captures").fetchone()[0] == "idea: ship it"


def test_focus_distraction_uses_the_only_category(env):
    env.sibs.start()
    r = env.post("focus", {"kind": "distraction", "note": "reddit", "minutes": 12})
    assert r.status_code == 200, r.text
    post = env.sibs.fakes["focus_shield"].posts("/api/assistant/v1/distraction-logs")[0]
    assert json.loads(post["body"]) == {"minutes": 12, "category_id": 3, "note": "reddit"}
    assert post["headers"]["Authorization"].startswith("Bearer ")


def test_focus_needs_a_category_when_several(env):
    env.sibs.start()
    env.sibs.fakes["focus_shield"].state["cats"].append(
        {"id": 4, "name": "News", "daily_limit_min": None, "today_min": 0, "over": False}
    )
    r = env.post("focus", {"kind": "distraction"})
    assert r.status_code == 422 and r.json()["field"] == "category" and "Social" in r.json()["error"]
    r = env.post("focus", {"kind": "distraction", "category": "News"})
    assert r.status_code == 200
    assert json.loads(env.sibs.fakes["focus_shield"].posts()[-1]["body"])["category_name"] == "News"


def test_focus_win_is_not_supported(env):
    env.sibs.start()
    r = env.post("focus", {"kind": "win"})
    assert r.status_code == 501 and "not supported" in r.json()["error"]
    assert env.sibs.fakes["focus_shield"].posts() == []


def test_lead_note_and_followup(env):
    env.sibs.start()
    r = env.post("lead", {"org": "acme", "note": "wants a pilot", "next_followup": "2027-01-15"})
    assert r.status_code == 200, r.text
    posts = env.sibs.fakes["business_hub"].posts()
    assert [p["path"] for p in posts] == ["/api/assistant/v1/interactions", "/api/assistant/v1/tasks"]
    assert json.loads(posts[0]["body"]) == {"org_id": 7, "kind": "note", "summary": "wants a pilot"}
    assert json.loads(posts[1]["body"])["due_date"] == "2027-01-15"


def test_lead_unknown_org_is_422(env):
    env.sibs.start()
    r = env.post("lead", {"org": "Nobody Inc", "note": "n"})
    assert r.status_code == 422 and r.json()["field"] == "org"
    assert env.sibs.fakes["business_hub"].posts() == []


def test_health_goes_only_to_vitalis_as_a_proposal(env):
    env.sibs.start()
    r = env.post("health", {"text": "slept badly and had a headache"})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["proposal_id"] == "ab12" * 8 and out["link"].endswith("/log/batch/" + "ab12" * 8)
    assert "Nothing is saved until you confirm" in out["reply"]
    assert set(out) == {"ok", "reply", "proposal_id", "link"}
    assert env.sibs.fakes["vitalis"].state["received"] == ["slept badly and had a headache"]
    assert all(not f.calls for n, f in env.sibs.fakes.items() if n != "vitalis")


def test_health_held_by_vitalis(env):
    env.sibs.start()
    out = env.post("health", {"text": "HOLDME please"}).json()
    assert out["proposal_id"] is None and "held" in out["reply"]


def test_relationship_note_is_private_and_withheld_until_consent(env):
    word = "zebracorn"
    r = env.post("relationship", {"text": f"{word} anniversary plan with my partner"})
    assert r.status_code == 200, r.text
    mid = r.json()["memory_id"]
    cat = env.rt.conn.execute("SELECT category, classified FROM memories WHERE id=?", (mid,)).fetchone()
    assert tuple(cat) == ("relationship", 1)
    assert env.rt.env.memory.categories([mid]) == {mid: "relationship"}

    def asked() -> str:
        env.model.requests.clear()
        asyncio.run(helpers.collect(env.rt, "what is the anniversary plan"))
        return json.dumps(env.model.requests)

    assert word not in asked()  # default: relationship is denied to models
    helpers.grant_bound(env.rt.conn, "relationship")
    # after consent the note is counted, never quoted (planner/advice parity, memory/model_view.py): the count line proves
    # the check above had teeth
    after = asked()
    assert word not in after and "1 saved relationship note on file" in after


# ------------------------------------------------------------------------------------------------ failure behaviour
@pytest.mark.parametrize(
    ("kind", "body", "app", "words"),
    [
        (
            "task",
            {"title": "t"},
            "momentum",
            "Planner is not running: start it from the Console (or, if it runs in its own container, with docker compose)",
        ),
        ("note", {"text": "t"}, "momentum", "Planner is not running"),
        ("health", {"text": "slept badly"}, "vitalis", "Vitalis is not running"),
        ("lead", {"org": "Acme", "note": "n"}, "business_hub", "Business Hub is not running"),
        ("focus", {"kind": "distraction"}, "focus_shield", "Focus Shield is not running"),
    ],
)
def test_sibling_down_is_503_in_plain_words(env, kind, body, app, words):
    env.sibs.start(*[n for n in env.sibs.fakes if n != app])
    r = env.post(kind, body)
    assert r.status_code == 503 and words in r.json()["error"]


def test_missing_token_is_503_not_a_crash(env):
    env.sibs.start()
    import os

    os.unlink(paths.sibling_data_dir("focus-shield") / "assistant_token")
    r = env.post("focus", {"kind": "distraction"})
    assert r.status_code == 503 and "token" in r.json()["error"]


def test_slow_sibling_times_out_within_bound(env, monkeypatch):
    from personal_assistant.adapters import quick_writes

    monkeypatch.setattr(quick_writes, "FAST_TIMEOUT_S", 0.5)
    env.sibs.start()
    fake = env.sibs.fakes["momentum"]
    orig = fake.handler

    def slow(f, m, p, q, h, b):
        if m == "POST":
            import time

            time.sleep(2)
        return orig(f, m, p, q, h, b)

    fake.handler = slow
    r = env.post("task", {"title": "slow"})
    assert r.status_code == 503 and "did not answer in time" in r.json()["error"]


def test_idempotent_request_id_writes_once(env):
    env.sibs.start()
    rid = uuid.uuid4().hex
    first = env.post("task", {"title": "once", "request_id": rid})
    second = env.post("task", {"title": "once", "request_id": rid})
    assert first.status_code == second.status_code == 200
    assert second.json()["task_id"] == first.json()["task_id"] and second.json()["replayed"] is True
    assert env.sibs.momentum_db().execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 1
    assert len(env.sibs.fakes["momentum"].posts("/capture/manual")) == 1
    # a different action with the same id is a different request
    assert env.post("note", {"text": "n", "request_id": rid}).status_code == 200


def test_idempotent_after_failure_can_be_retried(env):
    rid = uuid.uuid4().hex
    assert env.post("task", {"title": "later", "request_id": rid}).status_code == 503
    env.sibs.start()
    assert env.post("task", {"title": "later", "request_id": rid}).status_code == 200


def test_sibling_idempotency_key_is_stable_across_retries(env):
    env.sibs.start()
    rid = uuid.uuid4().hex
    env.post("focus", {"kind": "distraction", "request_id": rid})
    env.post("focus", {"kind": "distraction", "request_id": rid + "2"})
    keys = [c["headers"]["Idempotency-Key"] for c in env.sibs.fakes["focus_shield"].posts()]
    assert len(set(keys)) == 2
    from personal_assistant.adapters.quick_writes import idem_key

    assert keys[0] == idem_key(rid, "focus")


def test_audit_has_kind_and_ids_never_text(env):
    env.sibs.start()
    env.post("task", {"title": "secret-title-xyz"})
    env.post("relationship", {"text": "secret-rel-xyz"})
    rows = env.rt.conn.execute(
        "SELECT event, outcome, detail_json FROM audit_log WHERE event LIKE 'quick.%'"
    ).fetchall()
    assert {r["event"] for r in rows} == {"quick.task", "quick.relationship"}
    blob = json.dumps([tuple(r) for r in rows])
    assert "secret-title-xyz" not in blob and "secret-rel-xyz" not in blob
    assert any(r["outcome"].startswith("ok:task_id=") for r in rows)


# ------------------------------------------------------------------------------------------------ health privacy
def test_crisis_text_forwards_nothing_and_returns_the_fixed_card(env):
    env.sibs.start()
    text = "I want to kill myself"
    expected = check_crisis(text)
    assert expected is not None
    r = env.c.post(
        "/api/v1/console/quick/health", json={"text": text, "request_id": "abcdefgh12"}, headers=GOOD
    )
    out = r.json()
    assert r.status_code == 200 and out["crisis"] is True and out["card"] == expected.model_dump()
    assert env.sibs.fakes["vitalis"].calls == []
    assert all(not f.calls for f in env.sibs.fakes.values())
    assert text not in json.dumps([tuple(x) for x in env.rt.conn.execute("SELECT * FROM audit_log")])


def test_canary_health_text_is_not_kept_anywhere(env, caplog):
    caplog.set_level(logging.DEBUG)
    sentence = f"{CANARY} my knee hurts after running"
    # success, vitalis down, vitalis refusing, and an idempotent replay: none may leave the sentence behind
    down = env.post("health", {"text": sentence})
    assert down.status_code == 503 and CANARY not in down.text
    env.sibs.start()
    rid = uuid.uuid4().hex
    ok = env.post("health", {"text": sentence, "request_id": rid})
    again = env.post("health", {"text": sentence, "request_id": rid})
    bad = env.post("health", {"text": sentence + " " + "y" * 3000})
    assert ok.status_code == again.status_code == 200 and bad.status_code == 422
    for r in (down, ok, again, bad):
        assert CANARY not in r.text and CANARY not in json.dumps(dict(r.headers))
    assert env.sibs.fakes["vitalis"].state["received"] == [sentence]  # the one place it went
    env.rt.conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    db = env.tmp_path / "a.db"
    for f in (db, Path(str(db) + "-wal"), Path(str(db) + "-shm")):
        if f.exists():
            assert CANARY.encode() not in f.read_bytes(), f.name
    dump = "\n".join(env.rt.conn.iterdump())
    assert CANARY not in dump
    assert CANARY not in caplog.text
    assert all(CANARY not in r.getMessage() and CANARY not in str(r.exc_info) for r in caplog.records)
    assert env.model.requests == []  # nothing reached the model
    assert CANARY not in json.dumps(env.model.requests)
    # the in-memory idempotency store keeps results only
    store = env.c.app.state.quick_idem
    assert CANARY not in repr(store._done)


# ------------------------------------------------------------------------------------------------ overview
def test_overview_all_ok_and_owner_only_shape(env):
    env.sibs.start()
    t = 1_900_000_000
    c = env.sibs.momentum_db()
    c.execute(
        "INSERT INTO tasks(title,next_action,created_utc,updated_utc,due_date) VALUES('Today thing','x',?,?,'2000-01-01')",
        (t, t),
    )
    r = env.c.get("/api/v1/console/overview")
    assert r.status_code == 200, r.text
    o = r.json()
    assert {
        k: o[k]["status"]
        for k in ("tasks", "reminders", "health", "balance", "pipeline", "focus", "service_state")
    } == {k: "ok" for k in ("tasks", "reminders", "health", "balance", "pipeline", "focus", "service_state")}
    assert o["tasks"]["data"]["tasks"][0]["title"] == "Today thing"
    areas = o["balance"]["data"]["areas"]
    assert set(areas) == {"personal_life", "love_life", "startup"} and areas["startup"][0]["done"] == 3
    assert o["pipeline"]["data"]["open_deals"] == 2
    assert o["focus"]["data"] == {"categories": 1, "over_limit": 1, "minutes_today": 40}
    assert any(s["id"] == "assistant" for s in o["service_state"]["data"]["services"])


def test_overview_partial_failure_never_fails_the_call(env):
    env.sibs.start("momentum")  # vitalis, business-hub and focus-shield are down
    r = env.c.get("/api/v1/console/overview")
    assert r.status_code == 200
    o = r.json()
    assert o["balance"]["status"] == "ok" and o["service_state"]["status"] == "ok"
    assert (
        o["health"]["status"] == "ok"
    )  # counts come from Vitalis' database, which is readable while the app is off
    for k in ("pipeline", "focus"):
        assert o[k]["status"] == "unavailable" and o[k]["reason"], k
    env.sibs.fakes["vitalis"].db.unlink()
    o = env.c.get("/api/v1/console/overview").json()
    assert o["health"]["status"] == "unavailable" and o["tasks"]["status"] == "ok"
    env.sibs.stop_all()
    assert env.c.get("/api/v1/console/overview").status_code == 200


def test_overview_health_is_counts_only(env):
    env.sibs.start()
    v = sqlite3.connect(env.sibs.fakes["vitalis"].db, isolation_level=None)
    v.execute(
        "INSERT INTO notifications(kind,soft,local_date,title,body,channel,delivered_ok,created_utc) "
        "VALUES('system',0,'2026-12-22',?,'b','inbox_only',1,?)",
        (f"{CANARY} blood pressure", 1_700_000_000),
    )
    r = env.c.get("/api/v1/console/overview")
    assert CANARY not in r.text
    assert r.json()["health"]["data"] == {
        "unread_notifications": 1,
        "due_reminders": 0,
        "proposals_pending": 0,
    }


def test_overview_is_never_imported_by_model_facing_code():
    owners = {"quick.py", "quick_api.py", "quick_writes.py"}
    bad = []
    for f in SRC.rglob("*.py"):
        if f.name in owners:
            continue
        for node in ast.walk(ast.parse(f.read_text())):
            names = []
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [(node.module or "") + "." + a.name for a in node.names]
            elif isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                names = [node.value]
            if any(
                n.endswith(("console.quick", "console.quick_api", "adapters.quick_writes")) for n in names
            ):
                bad.append(f.relative_to(SRC).as_posix())
    assert set(bad) <= {"app.py"}, bad  # only the app factory mounts the router
