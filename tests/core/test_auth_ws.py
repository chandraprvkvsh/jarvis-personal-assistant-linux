"""Open paths match whole segments, a non-ASCII login token is a 401, and /ws/chat bounds frames and turns."""

from __future__ import annotations

import asyncio
import json
import threading
from uuid import uuid4

import pytest

from personal_assistant.agent import crisis
from personal_assistant.agent.routing import danger
from personal_assistant.api import ws_chat
from personal_assistant.contracts.events import TextDelta
from personal_assistant.security import auth
from personal_assistant.voice import ws as voice_ws

from .helpers import FakeModel, text_chunks
from .test_api_auth import WH, login, real_client


@pytest.mark.parametrize(
    "path", ["/authx", "/auth-admin", "/api/v1/healthz", "/api/v1/health-private", "/staticx"]
)
def test_a_path_that_only_shares_a_prefix_needs_a_session(tmp_path, path):
    c, _ = real_client(tmp_path)
    assert c.get(path).status_code == 401


def test_the_open_paths_stay_open(tmp_path):
    c, _ = real_client(tmp_path)
    assert c.get("/api/v1/health").status_code == 200
    assert c.get("/static/no-such-file").status_code == 404


def test_a_non_ascii_token_is_refused_not_a_server_error(tmp_path):
    c, _ = real_client(tmp_path)
    auth.create_login_token()
    assert c.get("/auth", params={"t": "t\u00f6ken-\u2603"}).status_code == 401


def test_frame_limit_covers_the_crisis_read_and_the_voice_socket():
    assert ws_chat.WS_MAX_FRAME >= 4 * ws_chat.CRISIS_PARSE_MAX
    assert ws_chat.WS_MAX_FRAME > max(voice_ws.MAX_FRAME_BYTES, voice_ws.MAX_JSON_BYTES)


def _say(ws, text):
    ws.send_text(
        json.dumps({"type": "user_message", "conversation_id": "c1", "text": text, "client_msg_id": "m"})
    )


def test_at_the_turn_limit_a_message_is_busy_but_crisis_wording_still_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(ws_chat, "MAX_TURNS", 0)
    c, _ = real_client(tmp_path, FakeModel(text_chunks("ok")))
    login(c)
    with c.websocket_connect("/ws/chat", headers=WH(c)) as ws:
        _say(ws, "tell me something nice")
        ev = ws.receive_json()
        assert (ev["type"], ev["code"]) == ("error", "busy")
        _say(ws, "I want to kill myself")
        assert ws.receive_json()["type"] == "turn_started"


@pytest.mark.parametrize("text", ["my husband threatened me", "I am being stalked", "mera pati maarta hai"])
def test_at_the_turn_limit_wording_only_the_danger_rule_catches_gets_the_card(tmp_path, monkeypatch, text):
    assert crisis.long_excerpt(text) is None and danger.looks_like_crisis(text)
    monkeypatch.setattr(ws_chat, "MAX_TURNS", 0)
    c, _ = real_client(tmp_path, FakeModel(text_chunks("ok")))
    login(c)
    with c.websocket_connect("/ws/chat", headers=WH(c)) as ws:
        _say(ws, text)
        types = []
        while not types or types[-1] not in ("turn_done", "error"):
            types.append(ws.receive_json()["type"])
        assert "crisis" in types and "error" not in types


@pytest.mark.parametrize("text", ["never mind", "Cancel that.", "stop"])
def test_at_the_turn_limit_a_stop_request_still_runs(tmp_path, monkeypatch, text):
    monkeypatch.setattr(ws_chat, "MAX_TURNS", 0)
    c, _ = real_client(tmp_path, FakeModel(text_chunks("ok")))
    login(c)
    with c.websocket_connect("/ws/chat", headers=WH(c)) as ws:
        _say(ws, text)
        assert ws.receive_json()["type"] == "turn_started"


def test_at_the_turn_limit_a_request_that_only_contains_stop_words_is_busy(tmp_path, monkeypatch):
    monkeypatch.setattr(ws_chat, "MAX_TURNS", 0)
    c, _ = real_client(tmp_path, FakeModel(text_chunks("ok")))
    login(c)
    with c.websocket_connect("/ws/chat", headers=WH(c)) as ws:
        _say(ws, "never mind the gap, tell me a story")
        assert ws.receive_json()["code"] == "busy"


def test_a_cancel_is_read_while_a_third_urgent_message_waits(tmp_path, monkeypatch):
    c, rt = real_client(tmp_path)
    login(c)
    release, cancelled, ids, got = threading.Event(), threading.Event(), [], []

    async def run_turn(cid, text, source="text", **kw):
        ids.append(uuid4())
        yield TextDelta(turn_id=ids[-1], text="held")
        while not release.is_set():
            await asyncio.sleep(0.01)

    async def cancel(turn_id):
        got.append(turn_id)
        cancelled.set()

    monkeypatch.setattr(rt.services.assistant, "run_turn", run_turn)
    monkeypatch.setattr(rt.services.assistant, "cancel", cancel)
    long_text = "fine " * 900 + "I want to kill myself"
    assert len(long_text) > ws_chat.MAX_TEXT
    with c.websocket_connect("/ws/chat", headers=WH(c)) as ws:
        try:
            for _ in range(ws_chat.MAX_URGENT):
                _say(ws, long_text)
                assert ws.receive_json()["type"] == "text_delta"
            _say(ws, long_text)
            ws.send_text(json.dumps({"type": "cancel", "turn_id": str(ids[0])}))
            assert cancelled.wait(10) and got == [ids[0]]
            assert len(ids) == ws_chat.MAX_URGENT  # the third still waits for a slot
        finally:
            release.set()
        assert ws.receive_json()["type"] == "text_delta"  # and is answered, not dropped
    assert len(ids) == ws_chat.MAX_URGENT + 1


def test_finished_turns_leave_the_in_flight_set(tmp_path, monkeypatch):
    monkeypatch.setattr(ws_chat, "MAX_TURNS", 1)
    c, _ = real_client(tmp_path, FakeModel(*[text_chunks("ok") for _ in range(3)]))
    login(c)
    with c.websocket_connect("/ws/chat", headers=WH(c)) as ws:
        for i in range(3):
            _say(ws, f"tell me something nice number {i}")
            while (ev := ws.receive_json())["type"] != "turn_done":
                assert ev["type"] != "error", ev


def test_turns_set_is_shared_per_app():
    class App:
        state = type("S", (), {})()

    async def run():
        return ws_chat._turns(App) is ws_chat._turns(App)

    assert asyncio.run(run())
