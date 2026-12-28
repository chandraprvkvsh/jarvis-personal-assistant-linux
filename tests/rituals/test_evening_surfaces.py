# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Evening review: the tool, the two console endpoints (+ owner answers) and `pa rituals evening`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from personal_assistant.contracts.tools import DataClass, RiskTier
from personal_assistant.data.db import connect
from personal_assistant.rituals import cli as rituals_cli
from personal_assistant.rituals.api import router
from personal_assistant.security.auth import CSRF_COOKIE, CSRF_HEADER
from personal_assistant.tools.base import Ctx, ToolEnv
from personal_assistant.tools.definitions import build_registry

ORIGIN = "http://127.0.0.1:8780"
H = {"Origin": ORIGIN, CSRF_HEADER: "tok"}
PHRASES = Path(__file__).resolve().parents[2] / "src/personal_assistant/data/ritual_phrases.json"


@pytest.fixture
def ctx(svc, conn):
    env = ToolEnv(memory=SimpleNamespace(conn=conn))
    env.rituals = svc
    return Ctx(turn_id=uuid4(), idempotency_key="k", tainted=False, env=env)


@pytest.fixture
def client(svc):
    app = FastAPI()
    app.include_router(router)
    app.state.rituals = svc
    c = TestClient(app)
    c.cookies.set(CSRF_COOKIE, "tok")
    return c


@pytest.mark.anyio
async def test_tool_is_read_general_and_hides_private_answers(ctx, svc):
    t = build_registry().get("rituals.evening")
    assert t.spec.tier is RiskTier.READ and t.spec.data_class is DataClass.GENERAL
    svc.evening.answer("well", "closed the loop with the vendor")
    svc.evening.answer("letgo", "CANARY-PRIVATE-WORRY", category="health")
    res = await t.run(t.spec.args_model(), ctx)
    blob = json.dumps(res.data)
    assert res.ok and "closed the loop" in blob and "CANARY-PRIVATE-WORRY" not in blob
    assert [q["key"] for q in res.data["questions"]] == ["well", "open", "letgo"]


def test_start_and_last_endpoints(client, svc):
    r = client.post("/api/v1/rituals/evening/start", headers=H)
    assert r.status_code == 200 and "summary" in r.json()["evening"]
    assert client.post("/api/v1/rituals/evening/start").status_code == 403  # writes keep Origin + CSRF
    assert client.get("/api/v1/rituals/evening/last").json()["last"]["day"] is None
    r = client.post(
        "/api/v1/rituals/evening/answers", headers=H, json={"question": "open", "text": "pricing page"}
    )
    assert r.status_code == 200
    assert (
        client.get("/api/v1/rituals/evening/last").json()["last"]["answers"]["open"]["text"] == "pricing page"
    )
    assert client.get("/api/v1/rituals/evening/history?days=7").json()["evenings"][0]["answers"]
    r = client.post("/api/v1/rituals/evening/answers", headers=H, json={"question": "zzz", "text": "x"})
    assert r.status_code == 422


def test_top3_endpoint_proposes_only(client, svc):
    r = client.post("/api/v1/rituals/evening/top3", headers=H, json={"items": ["a", "b"]})
    assert r.status_code == 200 and all(p["needs_confirm"] for p in r.json()["proposals"])


def main(argv):
    parser = argparse.ArgumentParser(prog="pa")
    rituals_cli.register(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(argv)
    return int(args.func(args))


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("HOME", str(tmp_path))


def test_cli_on_off_time_answer_history(cli_env, capsys):
    assert main(["rituals", "evening", "on"]) == 0
    assert main(["rituals", "evening", "time", "20:15"]) == 0
    assert main(["rituals", "evening", "time", "8pm"]) == 1
    from personal_assistant import paths

    s = connect(paths.db_path()).execute("SELECT value_json FROM settings WHERE key='rituals'").fetchone()
    assert json.loads(s[0])["evening_enabled"] is True and json.loads(s[0])["evening_time"] == "20:15"
    assert main(["rituals", "evening", "answer", "well", "shipped it"]) == 0
    capsys.readouterr()
    assert main(["rituals", "evening", "history"]) == 0
    assert "shipped it" in capsys.readouterr().out
    assert main(["rituals", "evening", "show"]) == 0
    assert main(["rituals", "evening", "off"]) == 0


def test_phrase_file_lists_triggers_and_tool():
    data = json.loads(PHRASES.read_text())
    ev = data["evening"]
    assert ev["tool"] == "rituals.evening" and ev["tier"] == "read"
    for p in ("evening review", "wrap up my day", "shutdown", "din ka review"):
        assert p in ev["phrases"]
    assert ev["api"]["start"] == "POST /api/v1/rituals/evening/start"
    assert ev["api"]["last"] == "GET /api/v1/rituals/evening/last"
