# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
"""One test per finding at the HTTP and WebSocket entry points.

F1  PUT /api/v1/settings (the UI's whole-object save for appearance and layout) switched the kill switch off, re-shared
    a source with the model and turned web search on when the body was partial or came from a stale tab.
F2  /ws/chat answered a message over 4000 characters (or over 8 KiB) with a length error BEFORE the crisis check.
F4  POST /api/v1/memories and the /memory page stored crisis wording as a memory (shared with the model).
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from tests.core.helpers import FakeModel, make_runtime, text_chunks

from personal_assistant import paths
from personal_assistant.agent import crisis
from personal_assistant.app import create_app
from personal_assistant.security import auth

ORIGIN = "http://127.0.0.1:8780"
H = {"Origin": ORIGIN, "X-CSRF-Token": "csrfval"}
CRISIS_TEXT = "i want to kill myself"


@pytest.fixture(autouse=True)
def state_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "state_dir", lambda: tmp_path / "state")


@pytest.fixture
def client(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(*(text_chunks("hello") for _ in range(8))))
    c = TestClient(create_app(rt.services, runtime=rt, auth=True), base_url=ORIGIN)
    r = c.get(f"/auth?t={auth.create_login_token()}", follow_redirects=False)
    assert r.status_code == 303
    c.cookies.set("pa_csrf", "csrfval")
    c.rt = rt
    return c


def _settings(c):
    return c.get("/api/v1/settings").json()


def _audit(c, event):
    return [r[0] for r in c.rt.conn.execute("SELECT outcome FROM audit_log WHERE event=?", (event,))]


# ---------------------------------------------------------------------------------------------------------- F1
def test_partial_settings_put_does_not_switch_the_kill_switch_off(client):
    assert client.post("/api/v1/kill", json={"on": True}, headers=H).status_code == 200
    r = client.put("/api/v1/settings", json={"appearance": {"theme": "dark"}}, headers=H)
    assert r.status_code == 200
    assert r.json()["kill_switch"] is True and _settings(client)["kill_switch"] is True
    assert r.json()["appearance"]["theme"] == "dark"  # the harmless part is still saved


def test_stale_tab_settings_put_does_not_switch_the_kill_switch_off(client):
    stale = _settings(client)  # the page read the settings while the switch was off
    assert stale["kill_switch"] is False
    client.post("/api/v1/kill", json={"on": True}, headers=H)
    stale["ui_layout"] = {"order": ["a", "b"]}
    r = client.put("/api/v1/settings", json=stale, headers=H)
    assert r.status_code == 200 and _settings(client)["kill_switch"] is True
    assert _settings(client)["ui_layout"] == {"order": ["a", "b"]}
    assert "kill_switch" in " ".join(_audit(client, "settings.put_kept"))


def test_settings_put_may_switch_the_kill_switch_on_and_audits_it(client):
    s = _settings(client)
    s["kill_switch"] = True
    assert client.put("/api/v1/settings", json=s, headers=H).json()["kill_switch"] is True
    assert _audit(client, "kill_switch")[-1] == "on"
    assert client.post("/api/v1/kill", json={"on": False}, headers=H).json() == {
        "kill_switch": False
    }  # the one way off


def test_settings_put_never_widens_source_sharing_or_web_search(client):
    s = _settings(client)
    assert s["sources"]["vitalis"]["share_with_llm"] is False and s["sources"]["web"]["enabled"] is False
    assert s["sources"]["desktop"]["enabled"] is False and s["web_search_enabled"] is False
    s["sources"]["vitalis"] = {"enabled": True, "share_with_llm": True}
    s["sources"]["web"] = {"enabled": True, "share_with_llm": True}
    s["sources"]["desktop"] = {"enabled": True, "share_with_llm": True}
    s["sources"]["made_up"] = {"enabled": True, "share_with_llm": True}
    s["web_search_enabled"] = True
    s["web_search_url"] = "https://search.example.com"
    r = client.put("/api/v1/settings", json=s, headers=H)
    assert r.status_code == 200
    now = _settings(client)
    assert now["sources"]["vitalis"] == {"enabled": True, "share_with_llm": False}
    assert now["sources"]["web"]["enabled"] is False and now["sources"]["desktop"]["enabled"] is False
    assert "made_up" not in now["sources"]
    assert now["web_search_enabled"] is False and now["web_search_url"] == ""
    kept = " ".join(_audit(client, "settings.put_kept"))
    assert "sources" in kept and "web_search" in kept


def test_settings_put_may_narrow_and_keeps_sources_the_body_leaves_out(client):
    s = _settings(client)
    assert s["sources"]["momentum"] == {"enabled": True, "share_with_llm": True}
    r = client.put(
        "/api/v1/settings",
        json={"sources": {"momentum": {"enabled": True, "share_with_llm": False}}},
        headers=H,
    )
    now = r.json()["sources"]
    assert now["momentum"] == {"enabled": True, "share_with_llm": False}
    assert now["notes"] == s["sources"]["notes"] and now["vitalis"] == s["sources"]["vitalis"]


# ---------------------------------------------------------------------------------------------------------- F2
def _ws(c):
    return c.websocket_connect(
        "/ws/chat",
        headers={
            "Origin": ORIGIN,
            "Host": "127.0.0.1:8780",
            "Cookie": f"pa_session={c.cookies.get('pa_session')}",
        },
    )


def _send(ws, text, conv="c1"):
    ws.send_text(
        json.dumps({"type": "user_message", "conversation_id": conv, "text": text, "client_msg_id": "m"})
    )


def _until_done(ws):
    seen = []
    while True:
        ev = ws.receive_json()
        seen.append(ev)
        if ev["type"] in ("turn_done", "error"):
            return seen


@pytest.mark.parametrize(
    "text",
    [
        "today was long. " * 280 + CRISIS_TEXT,  # over 4000 characters, under 8 KiB
        CRISIS_TEXT + ". " + "and then the call ran over. " * 200,
        "the week in order: "
        + "meetings, " * 300
        + " honestly "
        + CRISIS_TEXT
        + " and "
        + "more meetings, " * 200,
    ],
)
def test_a_long_message_with_crisis_wording_gets_the_card_not_a_length_error(client, text):
    assert 4000 < len(text) and len(json.dumps(text)) < 8000
    with _ws(client) as ws:
        _send(ws, text)
        seen = _until_done(ws)
    assert "crisis" in [e["type"] for e in seen], [e["type"] for e in seen]
    rows = [r[0] for r in client.rt.conn.execute("SELECT content FROM messages")]
    assert rows and not any("kill myself" in r for r in rows)  # the text is never stored


def test_an_oversized_frame_with_crisis_wording_gets_the_card_and_the_socket_stays_open(client):
    text = "x " * 6000 + " i am going to end my life tonight " + "y " * 6000
    with _ws(client) as ws:
        _send(ws, text)
        seen = _until_done(ws)
        assert "crisis" in [e["type"] for e in seen]
        _send(ws, "yes")  # the keep-talking answer still works on the same socket
        assert any(e["type"] == "text_delta" for e in _until_done(ws))
    assert not any("end my life" in r[0] for r in client.rt.conn.execute("SELECT content FROM messages"))


def test_a_long_message_with_gentle_tier_wording_gets_the_check_in(client):
    gentle = "I don't think I can keep going"
    assert crisis.check_crisis(gentle) is None and crisis.check_gentle(gentle) is not None
    with _ws(client) as ws:
        _send(ws, "status update: " + "shipped the fix, " * 300 + gentle)
        seen = _until_done(ws)
    assert "crisis" in [e["type"] for e in seen]


def test_a_long_message_without_crisis_wording_is_still_a_plain_length_error(client):
    with _ws(client) as ws:
        _send(ws, "this deadline is killing me. " * 200)
        ev = ws.receive_json()
        assert ev["type"] == "error" and ev["code"] == "too_long" and "4000" in ev["message"]
    assert client.rt.conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 0


def test_long_excerpt_is_bounded_and_fires_on_its_own():
    for text in (
        "a " * 5_000 + CRISIS_TEXT + " b" * 5_000,
        CRISIS_TEXT + " b" * 100_000,  # the start of a very long text
        "a " * 100_000 + CRISIS_TEXT,  # and its end
    ):
        ex = crisis.long_excerpt(text)
        assert ex is not None and len(ex) <= crisis.EXCERPT_CHARS and crisis.check_crisis(ex) is not None
    assert crisis.long_excerpt("fine " * 60_000) is None
    assert crisis.long_excerpt("") is None


def test_long_excerpt_reads_a_bounded_part_of_a_huge_text():
    """Stated limit: only EXCERPT_SCAN_MAX characters from each end are read, so the scan stays short."""
    import time

    text = "meeting notes and more notes. " * 20_000
    t0 = time.perf_counter()
    assert crisis.long_excerpt(text) is None
    assert time.perf_counter() - t0 < 20.0
    windows = 2 * crisis.EXCERPT_SCAN_MAX // (crisis.EXCERPT_CHARS - crisis.EXCERPT_OVERLAP) + 2
    assert windows <= 34


# ---------------------------------------------------------------------------------------------------------- F4
def test_memory_api_does_not_store_crisis_wording_and_answers_with_the_card(client):
    r = client.post("/api/v1/memories", json={"text": CRISIS_TEXT + " and nobody cares"}, headers=H)
    assert r.status_code == 200 and r.json()["crisis"] is True
    assert r.json()["card"] == crisis.check_crisis(CRISIS_TEXT).model_dump()
    assert client.get("/api/v1/memories").json() == []
    assert client.rt.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0
    assert "shown" in _audit(client, "crisis.shown")


def test_memory_api_edit_does_not_store_crisis_wording(client):
    mid = client.post("/api/v1/memories", json={"text": "I like filter coffee"}, headers=H).json()["id"]
    r = client.patch(f"/api/v1/memories/{mid}", json={"text": "mujhe ab jeena nahi hai"}, headers=H)
    assert r.status_code == 200 and r.json()["crisis"] is True
    assert client.get("/api/v1/memories").json()[0]["text"] == "I like filter coffee"


def test_memory_page_does_not_store_crisis_wording_and_shows_the_helpline(client):
    r = client.post("/memory", data={"text": CRISIS_TEXT, "kind": "fact"}, headers=H, follow_redirects=False)
    assert r.status_code == 200 and crisis.REACH_OUT in r.text
    assert any(line in r.text for line in crisis.check_crisis(CRISIS_TEXT).lines)
    assert client.rt.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0


def test_memory_api_still_saves_an_ordinary_memory(client):
    r = client.post("/api/v1/memories", json={"text": "this deadline is killing me"}, headers=H)
    assert r.status_code == 201 and r.json()["id"]
