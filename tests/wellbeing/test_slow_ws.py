"""T6 over the real /ws/chat socket (the console and chat pages): a slow Wellbeing question does not block the next
message on the same socket, and the Stop button's `cancel` message closes the HTTP call."""

from __future__ import annotations

import json
import time
from typing import Any

import pytest
from fastapi.testclient import TestClient
from tests.wellbeing.slow_server import in_thread
from tests.wellbeing.test_slow_protocol import ACK, ASK, SCALE, runtime, scaled  # noqa: F401 - `scaled` is a fixture

from personal_assistant.app import create_app
from personal_assistant.security import auth

pytestmark = [pytest.mark.enable_socket, pytest.mark.allow_hosts(["127.0.0.1"])]
ORIGIN = "http://127.0.0.1:28196"


# (not imported from tests/e2e_scenarios: that package installs a process-wide socket guard for its own sandbox ports)
def client_for(rt: Any) -> TestClient:
    c = TestClient(create_app(rt.services, runtime=rt, auth=True), base_url=ORIGIN)
    assert c.get(f"/auth?t={auth.create_login_token()}", follow_redirects=False).status_code == 303
    return c


def wsh(c: TestClient) -> dict[str, str]:
    return {
        "Origin": ORIGIN,
        "Host": "127.0.0.1:28196",
        "Cookie": "; ".join(f"{k}={v}" for k, v in c.cookies.items()),
    }


@pytest.fixture(autouse=True)
def _origin(monkeypatch):
    monkeypatch.setenv("PA_PORT", "28196")  # the page's own origin: /ws/chat checks it


def read(ws: Any, evs: list[dict[str, Any]]) -> None:
    """One more event; a turn that ended early fails the test instead of waiting for ever."""
    assert len(evs) < 200, [e["type"] for e in evs]
    evs.append(ws.receive_json())


def send(ws: Any, text: str, mid: str) -> None:
    ws.send_text(
        json.dumps({"type": "user_message", "conversation_id": "ws", "text": text, "client_msg_id": mid})
    )


def test_a_second_message_is_answered_while_wellbeing_thinks(tmp_path, scaled):  # noqa: F811
    with in_thread(delay=20 * SCALE) as srv:
        c = client_for(runtime(tmp_path, srv.url))
        evs: list[dict[str, Any]] = []
        with c.websocket_connect("/ws/chat", headers=wsh(c)) as ws:
            send(ws, ASK, "a")
            while not any(e["type"] == "thinking" and e.get("phase") == "slow" for e in evs):
                assert not any(e["type"] == "turn_done" for e in evs), evs
                read(ws, evs)
            slow_id = next(e["turn_id"] for e in evs if e["type"] == "turn_started")
            send(ws, "what time is it", "b")
            while sum(e["type"] == "turn_done" for e in evs) < 2:
                read(ws, evs)
    done = [e["turn_id"] for e in evs if e["type"] == "turn_done"]
    assert done[-1] == slow_id and len(done) == 2  # the quick command finished first
    texts: dict[str, str] = {}
    for e in evs:  # a turn may stream several deltas (routing adds the "Asked, Project Wellbeing" line)
        if e["type"] == "text_delta":
            texts[e["turn_id"]] = texts.get(e["turn_id"], "") + e["text"]
    assert texts[done[0]].startswith("It is ") and "ten slow breaths" in texts[slow_id]
    notes = [e["note"] for e in evs if e["type"] == "thinking" and e.get("phase") in ("slow", "still")]
    assert notes[0] == ACK and len(notes) == len(set(notes)) <= 2 and len(srv.chats) == 1


def test_the_stop_buttons_cancel_message_closes_the_http_call(tmp_path, scaled):  # noqa: F811
    with in_thread(delay=90 * SCALE) as srv:
        c = client_for(runtime(tmp_path, srv.url))
        evs: list[dict[str, Any]] = []
        with c.websocket_connect("/ws/chat", headers=wsh(c)) as ws:
            send(ws, ASK, "a")
            while not any(e["type"] == "thinking" and e.get("phase") == "slow" for e in evs):
                assert not any(e["type"] == "turn_done" for e in evs), evs
                read(ws, evs)
            t0 = time.monotonic()
            tid = next(e["turn_id"] for e in evs if e["type"] == "turn_started")
            ws.send_text(json.dumps({"type": "cancel", "turn_id": tid}))
            while evs[-1]["type"] != "turn_done":
                read(ws, evs)
            took = time.monotonic() - t0
        time.sleep(0.1)
        assert srv.closed_early == 1 and srv.finished == 0
    assert took < 45 * SCALE
    assert [e["type"] for e in evs][-2:] == ["error", "turn_done"] and evs[-2]["code"] == "cancelled"
    assert not any(e["type"] == "text_delta" for e in evs)
