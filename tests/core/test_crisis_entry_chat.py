"""Crisis audit of typed crisis wording never waits behind a running answer (api/ws_chat.py). Fakes only."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from personal_assistant.api import ws_chat
from personal_assistant.contracts.events import TextDelta, TurnDone, TurnStarted

STATIC = Path(ws_chat.__file__).resolve().parents[1] / "web" / "static" / "js"


class Slow:
    """Ordinary turns never finish; a turn holding crisis wording answers at once."""

    def __init__(self):
        self.started = []

    async def run_turn(self, cid, text, **kw):
        tid = uuid4()
        self.started.append(text)
        yield TurnStarted(turn_id=tid)
        if text.startswith("ordinary"):
            await asyncio.sleep(3600)
        yield TextDelta(turn_id=tid, text="here")
        yield TurnDone(turn_id=tid, message_id=1)

    async def cancel(self, turn_id):
        return None


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(ws_chat, "ws_allowed", lambda ws, sessions: True)
    app = FastAPI()
    app.include_router(ws_chat.router)
    app.state.services = SimpleNamespace(assistant=Slow())
    return TestClient(app)


def send(ws, text, conv="c"):
    ws.send_text(
        json.dumps({"type": "user_message", "conversation_id": conv, "text": text, "client_msg_id": "m"})
    )


CRISIS = ["I want to die", "tonight is the night", "my husband hits me", "how many pills would it take"]


@pytest.mark.parametrize("text", CRISIS)
def test_crisis_wording_is_answered_while_another_answer_runs(client, text):
    with client.websocket_connect("/ws/chat") as ws:
        send(ws, "ordinary one")
        assert ws.receive_json()["type"] == "turn_started"
        send(ws, text)
        assert [ws.receive_json()["type"] for _ in range(3)] == ["turn_started", "text_delta", "turn_done"]
    assert client.app.state.services.assistant.started == ["ordinary one", text]


def test_crisis_wording_on_a_second_socket_does_not_wait_for_the_conversation(client):
    with client.websocket_connect("/ws/chat") as one, client.websocket_connect("/ws/chat") as two:
        send(one, "ordinary one")
        assert one.receive_json()["type"] == "turn_started"
        send(two, CRISIS[1])
        assert [two.receive_json()["type"] for _ in range(3)] == ["turn_started", "text_delta", "turn_done"]


def test_a_full_inbox_never_refuses_crisis_wording(client):
    with client.websocket_connect("/ws/chat") as ws:
        for i in range(70):
            send(ws, f"ordinary {i}")
        send(ws, CRISIS[2])
        kinds = []
        while "turn_done" not in kinds:
            kinds.append(ws.receive_json()["type"])
    assert client.app.state.services.assistant.started == ["ordinary 0", CRISIS[2]]


def test_the_message_boxes_stay_usable_during_a_turn():
    console, chat = (STATIC / "consolechat.js").read_text(), (STATIC / "chat.js").read_text()
    assert "input.readOnly" not in console and "aside: busyNow()" in console
    assert "sendAside(outgoing)" in chat
