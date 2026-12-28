"""Vitalis `/log/<kind>` answers 303 whether it saved or refused (the refusal travels in a flash on the redirect
target). Vitalis is not changed; Jarvis's client checks the redirect target, then the new row id, so a failed log is
reported as failed and an unconfirmed one is said to be unconfirmed. No `/api/reminders/due` call exists."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from personal_assistant.adapters.base import SourceCfg, SourceUnavailable
from personal_assistant.adapters.breaker import counts_as_failure
from personal_assistant.adapters.vitalis import VitalisAdapter
from personal_assistant.tools.base import Ctx
from personal_assistant.tools.definitions import build_registry

pytestmark = pytest.mark.anyio
PAGE = "<html><body><nav></nav>{flash}<h1>Log</h1></body></html>"
ERR = '<p class="flash flash-error" role="status">night_of must look like 2027-01-03</p>'
OK = '<p class="flash flash-info" role="status">Saved.</p>'


def _db(tmp_path: Path, monkeypatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    path = tmp_path / "vitalis.db"
    c = sqlite3.connect(path)
    c.executescript(
        "CREATE TABLE sleep_log(id INTEGER PRIMARY KEY); CREATE TABLE mood_log(id INTEGER PRIMARY KEY);"
        "CREATE TABLE diet_log(id INTEGER PRIMARY KEY); CREATE TABLE activity_log(id INTEGER PRIMARY KEY);"
        "CREATE TABLE measurements(id INTEGER PRIMARY KEY);"
    )
    c.commit()
    c.close()
    return path


def app(seen, db: Path | None, *, save: bool, flash: str | None, status: int = 303):
    """The real Vitalis shape: a form POST answers 303 to /log?flash=<token>; the flash is shown once on that page."""

    def h(req: httpx.Request) -> httpx.Response:
        seen.append((req.method, req.url.path))
        if req.method == "GET" and req.url.path == "/":
            return httpx.Response(200, headers={"set-cookie": "hl_csrf=t; HttpOnly"})
        if req.method == "GET":
            assert req.url.path == "/log" and req.url.params.get("flash") == "tok"
            return httpx.Response(200, text=PAGE.format(flash=flash or ""))
        if save and db is not None:
            c = sqlite3.connect(db)
            table = {"sleep": "sleep_log", "mood": "mood_log", "food": "diet_log", "activity": "activity_log"}
            c.execute(f"INSERT INTO {table[req.url.path.rsplit('/', 1)[1]]} DEFAULT VALUES")
            c.commit()
            c.close()
        if status == 200:
            return httpx.Response(200, text="<html>safety card</html>")
        return httpx.Response(303, headers={"location": "/log?flash=tok#sleep"})

    return h


def adapter(handler, db: Path | None) -> VitalisAdapter:
    cfg = SourceCfg.default("vitalis")
    cfg.db = db
    return VitalisAdapter(cfg, transport=httpx.MockTransport(handler))


async def test_a_refused_log_is_reported_with_vitalis_own_reason(tmp_path, monkeypatch):
    seen: list = []
    a = adapter(app(seen, _db(tmp_path, monkeypatch), save=False, flash=ERR), tmp_path / "vitalis.db")
    with pytest.raises(SourceUnavailable) as e:
        await a.quick_log("sleep", {"notes": "slept 7 hours"})
    assert "did not save" in str(e.value) and "night_of must look like 2027-01-03" in str(e.value)
    assert not counts_as_failure(
        e.value, write=True
    )  # a refused entry is not an outage: the breaker stays closed


async def test_a_refusal_is_caught_from_the_redirect_target_alone_when_the_database_cannot_be_read(tmp_path):
    seen: list = []
    a = adapter(app(seen, None, save=False, flash=ERR), None)
    with pytest.raises(SourceUnavailable, match="did not save"):
        await a.quick_log("sleep", {"night_of": "yesterday"})
    assert ("GET", "/log") in seen


async def test_a_refusal_is_caught_from_the_row_id_when_the_page_shows_no_flash(tmp_path, monkeypatch):
    a = adapter(app([], _db(tmp_path, monkeypatch), save=False, flash=None), tmp_path / "vitalis.db")
    with pytest.raises(SourceUnavailable, match="did not save"):
        await a.quick_log("mood", {"mood": "ok"})


async def test_a_saved_log_is_verified_and_fields_are_still_filtered(tmp_path, monkeypatch):
    seen: list = []
    db = _db(tmp_path, monkeypatch)
    a = adapter(app(seen, db, save=True, flash=OK), db)
    res = await a.quick_log("mood", {"mood": "ok", "rating": "3", "evil": "x"})
    assert res["verified"] is True and res["id"] == 1 and res["location"] == "/log"
    b = adapter(app([], None, save=True, flash=OK), None)  # no database: Vitalis's own "Saved." is the proof
    assert (await b.quick_log("mood", {"mood": "ok"}))["verified"] is True


async def test_no_proof_either_way_is_returned_as_unverified_not_as_saved(tmp_path):
    a = adapter(app([], None, save=True, flash=None), None)
    res = await a.quick_log("food", {"meal": "dal"})
    assert res["verified"] is False


async def test_a_safety_page_means_saved_when_the_row_is_there(tmp_path, monkeypatch):
    db = _db(tmp_path, monkeypatch)
    res = await adapter(app([], db, save=True, flash=None, status=200), db).quick_log("food", {"meal": "dal"})
    assert res["verified"] is True and res["safety"] is True


async def test_a_refused_capture_is_reported_too(tmp_path):
    a = adapter(app([], None, save=False, flash=ERR), None)
    with pytest.raises(SourceUnavailable, match="did not save"):
        await a.capture("slept badly")
    assert (await adapter(app([], None, save=True, flash=None), None).capture("slept badly")) == {
        "location": "/log",
        "verified": False,
    }


async def test_the_flash_text_is_plain_and_bounded(tmp_path, monkeypatch):
    evil = '<p class="flash flash-error" role="status">&lt;b&gt;bad&lt;/b&gt; ' + "x" * 500 + "</p>"
    a = adapter(app([], _db(tmp_path, monkeypatch), save=False, flash=evil), tmp_path / "vitalis.db")
    with pytest.raises(SourceUnavailable) as e:
        await a.quick_log("sleep", {"night_of": "x"})
    assert len(str(e.value)) <= 220 and "<b>" not in str(e.value) and "\n" not in str(e.value)


async def test_the_tool_says_logged_only_when_verified(tmp_path, monkeypatch):
    reg = build_registry()
    tool = reg.get("vitalis.quick_log")
    args = tool.spec.args_model(kind="food", fields={"meal": "dal"})
    env = SimpleNamespace(vitalis=adapter(app([], None, save=True, flash=None), None))
    res = await tool.run(args, Ctx(turn_id=uuid4(), idempotency_key="k", tainted=False, env=env))
    assert res.ok and "could not confirm" in res.summary and "Logged" not in res.summary
    db = _db(tmp_path, monkeypatch)
    env = SimpleNamespace(vitalis=adapter(app([], db, save=True, flash=OK), db))
    assert (
        await tool.run(args, Ctx(turn_id=uuid4(), idempotency_key="k", tainted=False, env=env))
    ).summary == "Logged food in vitalis."


def test_jarvis_never_calls_a_reminders_due_route():
    src = Path(__file__).resolve().parents[2] / "src" / "personal_assistant"
    hits = [
        f"{p.relative_to(src)}:{i}"
        for p in src.rglob("*.py")
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
        if "reminders/due" in line
        and not line.lstrip().startswith(("#", '"', "routes in", "Wave"))
        and "never" not in line
    ]
    assert hits == []
