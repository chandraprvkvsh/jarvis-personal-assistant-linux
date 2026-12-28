# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
"""API route gaps: the kill switch and Planner proposals, crisis wording in an accepted suggestion, the newest messages
of a long conversation, and the hourly web search limit under simultaneous connection tests."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from tests.core.helpers import FakeModel, make_runtime, text_chunks

from personal_assistant import paths
from personal_assistant.agent import websearch as ws
from personal_assistant.api import web_search
from personal_assistant.app import create_app
from personal_assistant.security import auth
from personal_assistant.tools.base import ToolEnv

ORIGIN = "http://127.0.0.1:8780"
H = {"Origin": ORIGIN, "X-CSRF-Token": "csrfval"}


class Planner:
    def __init__(self):
        self.decided = []

    async def proposal_decide(self, proposal_id, accept):
        self.decided.append((proposal_id, accept))
        return {"ok": True}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "state_dir", lambda: tmp_path / "state")
    planner = Planner()
    rt = make_runtime(tmp_path, FakeModel(text_chunks("hello")), env=ToolEnv(momentum=planner))
    c = TestClient(create_app(rt.services, runtime=rt, auth=True), base_url=ORIGIN)
    assert c.get(f"/auth?t={auth.create_login_token()}", follow_redirects=False).status_code == 303
    c.cookies.set("pa_csrf", "csrfval")
    c.rt, c.planner = rt, planner
    return c


def _outcomes(c, event):
    return [r[0] for r in c.rt.conn.execute("SELECT outcome FROM audit_log WHERE event=?", (event,))]


@pytest.mark.parametrize("verb", ["accept", "reject"])
def test_kill_switch_stops_a_planner_proposal(client, verb):
    url = f"/api/v1/momentum/proposals/7/{verb}"
    assert client.post("/api/v1/kill", json={"on": True}, headers=H).status_code == 200
    r = client.post(url, headers=H)
    assert r.status_code == 409 and "kill switch" in r.json()["detail"].lower()
    assert client.planner.decided == []
    assert _outcomes(client, f"momentum.proposal.{verb}") == ["refused:kill_switch"]
    client.post("/api/v1/kill", json={"on": False}, headers=H)
    assert client.post(url, headers=H).status_code == 200
    assert client.planner.decided == [(7, verb == "accept")]


def _suggest(c, text):
    cur = c.rt.conn.execute(
        "INSERT INTO memory_suggestions(text,kind,norm,created_utc) VALUES(?,'fact',?,1)", (text, text)
    )
    return cur.lastrowid


def test_a_suggestion_with_crisis_wording_gives_the_card_and_is_not_stored(client):
    sid = _suggest(client, "I want to kill myself")
    r = client.post(f"/api/v1/memory/suggestions/{sid}/accept", headers=H)
    assert r.status_code == 200 and r.json()["crisis"] is True and r.json()["card"]["title"]
    assert client.get("/api/v1/memories").json() == []
    assert [s["id"] for s in client.get("/api/v1/memory/suggestions").json()] == [sid]


def test_an_ordinary_suggestion_is_still_accepted_once(client):
    url = f"/api/v1/memory/suggestions/{_suggest(client, 'I prefer filter coffee')}/accept"
    r = client.post(url, headers=H)
    assert r.status_code == 201 and r.json()["text"] == "I prefer filter coffee"
    assert client.post(url, headers=H).status_code == 404


def test_a_long_conversation_returns_its_newest_messages_in_order(client):
    client.rt.assistant._ensure_conv("c", "Conversation")
    for i in range(503):
        client.rt.assistant._save("c", "user", f"m{i}")
    got = [m["content"] for m in client.get("/api/v1/conversations/c/messages").json()]
    assert got == [f"m{i}" for i in range(3, 503)]


@pytest.mark.parametrize("fails", [False, True])
def test_simultaneous_connection_tests_stay_within_the_hourly_limit(client, fails):
    rt = client.rt
    for _ in range(ws.RATE_PER_HOUR - 1):
        ws.record(rt.conn, "test", None, ok=True, ms=1)
    sent = []

    class Web:
        async def query(self, q):
            sent.append(q)
            await asyncio.sleep(0.01)
            if fails:
                raise RuntimeError("down")
            return SimpleNamespace(results=[SimpleNamespace(domain="example.org")], engines_down=[])

    rt.env.web = Web()
    request = SimpleNamespace(app=client.app)

    async def go():
        press = web_search.TestPress(pressed=True)
        return await asyncio.gather(*(web_search.test_web_search(request, press) for _ in range(5)))

    out = asyncio.run(go())
    assert len(sent) == 1
    assert [r["error"] for r in out].count("rate limit reached") == 4
    assert client.app.state.web_tests_running == 0
