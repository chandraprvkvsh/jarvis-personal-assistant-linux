# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Gap review of the Planner, Vitalis and Work adapters: honest outcomes for writes, plain reasons, bounded waits."""

from __future__ import annotations

import asyncio
import inspect
import re
import sqlite3
import time
from datetime import datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from personal_assistant.adapters import vitalis_safety
from personal_assistant.adapters.base import (
    UNCLEAR,
    JsonApi,
    SourceCfg,
    SourceUnavailable,
    plain_reason,
    source_cfgs,
)
from personal_assistant.adapters.breaker import WRITE_METHODS, counts_as_failure, guard
from personal_assistant.adapters.business_hub import BusinessHubAdapter
from personal_assistant.adapters.focus_shield import FocusShieldAdapter
from personal_assistant.adapters.momentum import MomentumAdapter
from personal_assistant.adapters.quick_writes import classify
from personal_assistant.adapters.vitalis import VitalisAdapter
from personal_assistant.adapters.vitalis_safety import SafetyUnavailable, VitalisSafetyClient
from personal_assistant.adapters.web_form import WebFormClient, WriteError
from personal_assistant.config import user_tz
from personal_assistant.tools.base import Ctx
from personal_assistant.tools.definitions import build_registry

from .test_adapters import build_db

pytestmark = pytest.mark.anyio
REG = build_registry()


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def _raises(exc):
    def h(req):
        raise exc

    return h


def _form(cookie, post):
    def h(req):
        if req.method == "GET":
            return httpx.Response(200, headers={"set-cookie": f"{cookie}=t"})
        return post(req)

    return httpx.MockTransport(h)


def _hub(tmp_path, handler):
    tok = tmp_path / "tok"
    tok.write_text("secret")
    tok.chmod(0o600)
    cfg = SourceCfg("business_hub", "http://127.0.0.1:8767", None, tok, tok)
    return BusinessHubAdapter(cfg, transport=httpx.MockTransport(handler))


async def _run(name, env, **args):
    tool = REG.get(name)
    ctx = Ctx(turn_id=uuid4(), idempotency_key="k", tainted=False, env=SimpleNamespace(**env))
    return await tool.run(tool.spec.args_model(**args), ctx)


# ---- writes with an unknown outcome
@pytest.mark.parametrize(
    "exc", [httpx.ReadTimeout("x"), httpx.ReadError("x"), httpx.RemoteProtocolError("x")]
)
async def test_a_posted_form_without_an_answer_may_have_worked(exc):
    c = WebFormClient("http://127.0.0.1:8765", "c", transport=_form("c", _raises(exc)))
    with pytest.raises(WriteError, match=UNCLEAR):
        await c.post_form("/x", {})


@pytest.mark.parametrize("exc", [httpx.ReadTimeout("x"), httpx.ConnectError("x")])
async def test_nothing_was_sent_when_the_first_get_fails(exc):
    c = WebFormClient("http://127.0.0.1:8765", "c", transport=httpx.MockTransport(_raises(exc)))
    with pytest.raises(WriteError) as e:
        await c.post_form("/x", {})
    assert UNCLEAR not in str(e.value)


async def test_a_dropped_work_write_is_unclear_and_never_repeated(tmp_path):
    calls = []

    def h(req):
        calls.append(req.url.path)
        raise httpx.ReadError("x")

    g = guard(_hub(tmp_path, h), "business_hub", burst_s=0)
    with pytest.raises(SourceUnavailable, match=UNCLEAR):
        await g.add_task({"title": "a"}, "k1")
    # a tool sends a new key for each action, so the user asking again arrives as k2
    with pytest.raises(SourceUnavailable, match="did not confirm that earlier request"):
        await g.add_task({"title": "a"}, "k2")
    with pytest.raises(SourceUnavailable, match="did not confirm that earlier request"):
        await g.add_task(body={"title": "a"}, key="k3")
    assert len(calls) == 1 and g.write_breaker.state() == "closed"


async def test_a_retry_with_the_same_idempotency_key_is_sent(tmp_path):
    keys = []

    def h(req):
        keys.append(req.headers["idempotency-key"])
        if len(keys) == 1:
            raise httpx.ReadError("x")
        return httpx.Response(200, json={"id": 1})

    g = guard(_hub(tmp_path, h), "business_hub", burst_s=0)
    with pytest.raises(SourceUnavailable, match=UNCLEAR):
        await g.add_task({"title": "a"}, "k1")
    assert await g.add_task({"title": "a"}, "k1") == {"id": 1}
    assert keys == ["k1", "k1"]


@pytest.mark.parametrize("method", ["log_life", "log_distraction"])
async def test_a_focus_shield_repeat_under_a_new_key_is_refused(tmp_path, method):
    calls = []

    def h(req):
        calls.append(req.url.path)
        raise httpx.ReadError("x")

    tok = tmp_path / "tok"
    tok.write_text("secret")
    tok.chmod(0o600)
    cfg = SourceCfg("focus_shield", "http://127.0.0.1:8768", None, tok, tok)
    g = guard(FocusShieldAdapter(cfg, transport=httpx.MockTransport(h)), "focus_shield", burst_s=0)
    with pytest.raises(SourceUnavailable, match=UNCLEAR):
        await getattr(g, method)({"minutes": 5}, "k1")
    with pytest.raises(SourceUnavailable, match="did not confirm that earlier request"):
        await getattr(g, method)({"minutes": 5}, "k2")
    assert len(calls) == 1


async def test_an_unclear_reminder_is_not_added_twice(tmp_path):
    posts = []

    def post(req):
        posts.append(req.url.path)
        raise httpx.ReadError("x")

    cfg = SourceCfg("momentum", "http://127.0.0.1:8765", tmp_path / "none.db")
    g = guard(MomentumAdapter(cfg, transport=_form("momentum_csrf", post)), "momentum", burst_s=0)
    with pytest.raises(SourceUnavailable, match=UNCLEAR):
        await g.add_reminder("call the bank", "2026-12-16 09:00")
    with pytest.raises(SourceUnavailable, match="did not confirm that earlier request"):
        await g.add_reminder("call the bank", "2026-12-16 09:00")
    assert posts == ["/reminders/manual"] and g.breaker.failures == 0


@pytest.mark.parametrize("cls", [MomentumAdapter, VitalisAdapter, BusinessHubAdapter, FocusShieldAdapter])
def test_every_adapter_method_that_posts_is_a_write_method(cls):
    src = {n: inspect.getsource(f) for n, f in vars(cls).items() if inspect.iscoroutinefunction(f)}
    posts = {n for n, s in src.items() if re.search(r"""\.post_form|["']POST["']""", s)}
    while more := {n for n, s in src.items() if any(f"self.{p}(" in s for p in posts)} - posts:
        posts |= more
    assert posts and {n for n in posts if not n.startswith("_")} <= WRITE_METHODS


async def test_a_5xx_on_a_write_is_unclear_and_on_a_read_is_not(tmp_path):
    hub = _hub(tmp_path, lambda r: httpx.Response(503, json={"error": "x"}))
    with pytest.raises(SourceUnavailable, match=f"returned 503.*{UNCLEAR}"):
        await hub.add_task({"title": "a"}, "k")
    with pytest.raises(SourceUnavailable) as e:
        await hub.deals()
    assert UNCLEAR not in str(e.value)


@pytest.mark.parametrize(("status", "unclear"), [(500, True), (422, False)])
async def test_a_failing_form_app_may_have_saved(tmp_path, status, unclear):
    def cfg(name, port):
        return SourceCfg(name, f"http://127.0.0.1:{port}", tmp_path / "none.db")

    mom = MomentumAdapter(
        cfg("momentum", 8765), transport=_form("momentum_csrf", lambda r: httpx.Response(status))
    )
    vit = VitalisAdapter(cfg("vitalis", 8766), transport=_form("hl_csrf", lambda r: httpx.Response(status)))
    for call in [
        lambda: mom.add_task("x"),
        lambda: mom.add_reminder("x", "2026-12-16 09:00"),
        lambda: mom.capture_note("x"),
        lambda: mom.mark_done(1),
        lambda: mom.pick_up(1),
        lambda: mom.reschedule(1),
        lambda: vit.capture("x"),
        lambda: vit.quick_log("mood", {"mood": "ok"}),
        lambda: vit.log_form("mood", {"mood": "ok"}),
    ]:
        with pytest.raises(SourceUnavailable) as e:
            await call()
        assert (UNCLEAR in str(e.value)) is unclear


async def test_a_read_error_on_a_read_is_just_not_reachable(tmp_path):
    with pytest.raises(SourceUnavailable) as e:
        await _hub(tmp_path, _raises(httpx.ReadError("x"))).deals()
    assert str(e.value) == "the app is not reachable"


def test_quick_writes_do_not_call_an_unclear_write_not_running():
    kind = classify(
        "momentum", WriteError(f"the app closed the connection without an answer; {UNCLEAR}")
    ).kind
    assert kind == "unconfirmed"


# ---- answers of the wrong shape
@pytest.mark.parametrize("body", [b"<html>", b"[1]", b"{}", b'{"deals": {}}', b'{"deals": [1]}', b""])
async def test_a_wrong_shape_is_a_plain_source_error(tmp_path, body):
    with pytest.raises(SourceUnavailable, match="unexpected answer"):
        await _hub(tmp_path, lambda r: httpx.Response(200, content=body)).deals()


@pytest.mark.parametrize("body", [b"<html>", b"[1]"])
async def test_a_write_answered_with_garbage_is_not_reported_as_done(tmp_path, body):
    with pytest.raises(SourceUnavailable, match=UNCLEAR):
        await _hub(tmp_path, lambda r: httpx.Response(200, content=body)).add_task({"title": "a"}, "k")


async def test_an_error_body_that_is_a_list_keeps_the_status():
    api = JsonApi(
        "http://127.0.0.1:8767", None, httpx.MockTransport(lambda r: httpx.Response(422, json=["x"]))
    )
    with pytest.raises(SourceUnavailable, match="returned 422"):
        await api.request("GET", "/x", auth=False)


def test_a_trailing_slash_in_the_config_is_dropped(tmp_path, monkeypatch):
    from personal_assistant import paths

    (tmp_path / "config.toml").write_text('[sources.business_hub]\nurl = "http://127.0.0.1:8767/"\n')
    monkeypatch.setattr(paths, "config_dir", lambda: tmp_path)
    assert source_cfgs()["business_hub"].url == "http://127.0.0.1:8767"


# ---- plain reasons, and what counts as an outage
@pytest.mark.parametrize(
    ("msg", "want"),
    [
        ("momentum answered 500 to the capture", "Business-hub had an error."),
        ("unexpected status 403", "Business-hub refused that request."),
        ("unexpected status 200", "Business-hub gave an unexpected answer."),
        ("no CSRF cookie received", "Business-hub gave an unexpected answer."),
        ("sibling host is not on the allowlist; sibling apps are only reachable on loopback",
         "Business-hub's address is not allowed here. Run pa doctor."),
        ("token file missing or unreadable",
         "Business-hub's access token file is missing or cannot be used. Run pa doctor."),
        ("token rejected (401)", "Business-hub did not accept the assistant's access token. Run pa doctor."),
        ("the app did not answer in time", "Business-hub did not answer in time."),
        (f"the app did not answer in time; {UNCLEAR}",
         "Business-hub did not answer in time. It may still have worked; check before retrying."),
    ],
)  # fmt: skip
def test_reasons_are_speakable(msg, want):
    assert plain_reason(msg, "business_hub") == want


@pytest.mark.parametrize(
    ("msg", "outage"),
    [
        ("unexpected status 403", False),
        ("vitalis answered 422", False),
        ("momentum did not accept the reminder", False),
        ("momentum has no such task", False),
        ("this Planner is too old for repeating reminders", False),
        ("momentum answered 500", True),
        ("the app is not reachable", True),
    ],
)
def test_a_refusal_is_not_an_outage(msg, outage):
    assert counts_as_failure(SourceUnavailable(msg), write=True) is outage


@pytest.mark.parametrize(("status", "want"), [(422, "did not accept the task"), (500, "answered 500")])
async def test_planner_refusal_and_planner_error_differ(tmp_path, status, want):
    a = MomentumAdapter(
        SourceCfg("momentum", "http://127.0.0.1:8765", tmp_path / "none.db"),
        transport=_form("momentum_csrf", lambda r: httpx.Response(status)),
    )
    with pytest.raises(SourceUnavailable, match=want):
        await a.add_task("x")


# ---- planner
async def test_a_backlog_does_not_hide_what_is_due_next(tmp_path):
    db = tmp_path / "momentum.db"
    c = build_db("momentum", db)
    today, t = datetime.now(user_tz()).date(), int(time.time())
    rows = [(f"late {n}", -n) for n in range(1, 41)] + [("today", 0), ("tomorrow", 1)]
    for title, off in rows:
        c.execute(
            "INSERT INTO tasks(title,next_action,due_date,status,created_utc,updated_utc) VALUES(?,'x',?,'active',?,?)",
            (title, (today + timedelta(days=off)).isoformat(), t, t),
        )
    c.commit()
    a = MomentumAdapter(SourceCfg("momentum", "http://127.0.0.1:8765", db))
    out = [r["title"] for r in await a.deadlines(days=7, limit=10)]
    assert out == [f"late {n}" for n in range(8, 0, -1)] + ["today", "tomorrow"]


@pytest.mark.parametrize("res", [{"status": "held"}, {"status": "unstructured", "warning": "Saved as text."}])
async def test_a_due_date_that_did_not_become_a_proposal_is_a_failure(res):
    class Mom:
        async def set_task_date(self, task_id, due_date):
            return {"task_id": task_id, "via": "capture", **res}

    day = (datetime.now(user_tz()).date() + timedelta(days=1)).isoformat()
    r = await _run("momentum.set_task_date", {"momentum": Mom()}, task_id=1, due_date=day)
    assert not r.ok and "did not change" in r.summary


# ---- vitalis
def _vit_db(path, category_rows=()):
    c = sqlite3.connect(path)
    c.executescript(
        "CREATE TABLE notifications(id INTEGER PRIMARY KEY, kind, title, read_utc, created_utc);"
        "CREATE TABLE proposals(id INTEGER PRIMARY KEY, status);"
        "CREATE TABLE reminders(id INTEGER PRIMARY KEY, title, target_table, active);"
        "CREATE TABLE reminder_instances(id INTEGER PRIMARY KEY, reminder_id, due_utc, due_local, status);"
    )
    for i, (title, table, active) in enumerate(category_rows, 1):
        c.execute("INSERT INTO reminders VALUES(?,?,?,?)", (i, title, table, active))
        c.execute("INSERT INTO reminder_instances VALUES(?,?,?,'x','pending')", (i, i, i))
    c.commit()
    c.close()
    return SourceCfg("vitalis", "http://127.0.0.1:8766", path)


async def test_a_switched_off_reminder_is_not_in_today(tmp_path):
    cfg = _vit_db(tmp_path / "v.db", [("off", "habits", 0), ("on", "habits", 1)])
    assert [r["title"] for r in (await VitalisAdapter(cfg).today())["due_reminders"]] == ["on"]


async def test_the_category_is_filtered_before_the_limit(tmp_path):
    rows = [(f"habit {n}", "habits", 1) for n in range(60)] + [("tablet", "medications", 1)]
    a = VitalisAdapter(_vit_db(tmp_path / "v.db", rows))
    assert [i["title"] for i in (await a.reminders_due(24, "medication"))["items"]] == ["tablet"]
    assert (await a.reminders_due(24, "lab"))["items"] == []


async def test_capture_is_verified_by_the_batch_and_a_page_is_not_a_success():
    def a(resp):
        return VitalisAdapter(
            SourceCfg("vitalis", "http://127.0.0.1:8766"), transport=_form("hl_csrf", lambda r: resp)
        )

    ok = httpx.Response(303, headers={"location": "/log/batch/ab12"})
    assert (await a(ok).capture("x"))["verified"] is True
    with pytest.raises(SourceUnavailable, match="instead of proposals"):
        await a(httpx.Response(200, text="<html>")).capture("x")


async def test_unproven_health_writes_are_not_called_logged():
    class Vit:
        async def capture(self, text):
            return {"location": "/log", "verified": False}

        async def log_symptom(self, fields):
            return {"id": None, "safety_cards": [], "verified": False}

        async def log_lab(self, fields):
            return {"id": None, "safety_cards": [], "verified": False}

    for name, args in [
        ("vitalis.capture", {"text": "x"}),
        ("vitalis.log_symptom", {"symptom": "headache"}),
        ("vitalis.log_lab", {"analyte": "HbA1c", "value": "5.4"}),
    ]:
        r = await _run(name, {"vitalis": Vit()}, **args)
        assert "could not confirm" in r.summary and "Logged" not in r.summary


async def test_a_slow_safety_check_says_timeout():
    c = VitalisSafetyClient(transport=httpx.MockTransport(_raises(httpx.ReadTimeout("x"))))
    with pytest.raises(SafetyUnavailable, match="^timeout$"):
        await c.check("hello", "input")


async def test_the_safety_check_has_one_deadline_for_all_chunks(monkeypatch):
    monkeypatch.setattr(vitalis_safety, "TOTAL_S", 0.2)

    async def slow(self, chunk, phase):
        await asyncio.sleep(0.1)
        return vitalis_safety.SafetyResult("pass", None, None)

    monkeypatch.setattr(VitalisSafetyClient, "_one", slow)
    with pytest.raises(SafetyUnavailable, match="^timeout$"):
        await VitalisSafetyClient().check("a" * 20_000, "input")
