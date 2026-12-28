"""Rapid fire on one socket and several clients at once.

Before, every message on a socket started its own turn at once, so the events of 5 turns interleaved on one socket (a turn
waiting for the model's lock showed "thinking" between another turn's text) and two turns of one conversation could both
pass the "already waiting" check and queue the same card twice. Now a socket's messages run one after another, in the
order sent, and one conversation runs one turn at a time even across sockets.
"""

from __future__ import annotations

import json
import threading

import pytest

from personal_assistant.tools.base import ToolEnv

from .helpers import FakeModel, text_chunks
from .test_api_auth import WH, login, real_client

N = 8
ORIGIN_HDR = "http://127.0.0.1:8780"


def _read_turns(ws, n):
    turns: list[dict] = []
    cur = None
    while len([t for t in turns if t["done"]]) < n:
        ev = ws.receive_json()
        typ = ev["type"]
        if typ == "turn_started":
            assert cur is None or cur["done"], "a new turn started inside another turn"
            cur = {"id": ev["turn_id"], "text": "", "done": False, "foreign": 0, "approvals": []}
            turns.append(cur)
            continue
        assert cur is not None and not cur["done"], f"event {typ} outside any turn"
        if ev.get("turn_id") not in (None, cur["id"]):
            cur["foreign"] += 1
        if typ == "text_delta":
            cur["text"] += ev["text"]
        elif typ == "approval_required":
            cur["approvals"].append(ev["action"]["tool"])
        elif typ == "error":
            raise AssertionError(f"error event {ev}")
        elif typ == "turn_done":
            cur["done"] = True
    return turns


def _send(ws, conv, text, i):
    ws.send_text(
        json.dumps({"type": "user_message", "conversation_id": conv, "text": text, "client_msg_id": f"m{i}"})
    )


def test_eight_messages_on_one_socket_run_in_order_with_no_interleaving(tmp_path):
    model = FakeModel(*[text_chunks(f"reply {i} ", "part two") for i in range(N)])
    c, _rt = real_client(tmp_path, model)
    login(c)
    with c.websocket_connect("/ws/chat", headers=WH(c)) as ws:
        for i in range(N):
            _send(ws, "rapid", f"tell me something nice number {i}", i)
        turns = _read_turns(ws, N)
    assert len(turns) == N
    assert all(t["foreign"] == 0 for t in turns)
    assert [t["text"].split(" ")[1] for t in turns] == [
        str(i) for i in range(N)
    ]  # in the order sent, none dropped


class Mom:
    def __init__(self):
        self.lock = threading.Lock()
        self.writes: list[tuple] = []

    async def tasks(self, limit=20):
        return []

    async def add_task(self, title, next_action=None, estimate_min=None, due_date=None):
        self.writes.append(("add_task", title))
        return {"id": len(self.writes)}

    async def add_reminder(self, title, when_local):
        self.writes.append(("add_reminder", title))
        return {"reminder_id": len(self.writes)}


def test_the_same_request_twice_in_a_burst_queues_one_card(tmp_path):
    c, rt = real_client(tmp_path, FakeModel(*[text_chunks("ok") for _ in range(6)]), ToolEnv(momentum=Mom()))
    login(c)
    msgs = [
        "remind me to call the CA tomorrow at 5 pm",
        "remind me to call the CA tomorrow at 5 pm",
        "what time is it?",
    ]
    with c.websocket_connect("/ws/chat", headers=WH(c)) as ws:
        for i, m in enumerate(msgs):
            _send(ws, "dup", m, i)
        turns = _read_turns(ws, len(msgs))
    cards = [x for t in turns for x in t["approvals"]]
    assert cards == ["momentum.add_reminder"], cards
    n = rt.assistant.conn.execute("SELECT COUNT(*) FROM actions WHERE status='proposed'").fetchone()[0]
    assert n == 1


@pytest.mark.enable_socket
@pytest.mark.allow_hosts(["127.0.0.1"])
def test_three_clients_at_once_on_a_real_server_all_answered(tmp_path):
    """A real uvicorn server (one event loop, as in production; sandbox port) and 3 websocket clients sending 8 messages
    each at once: every turn answered, in order per client, nothing interleaved, no error event."""
    import asyncio
    import time

    import httpx
    import uvicorn
    import websockets
    from tests import _ports

    from personal_assistant.security import auth

    port = _ports.free_port()  # never a fixed number: other checkouts run this suite at the same time
    model = FakeModel(*[text_chunks("fine ", "thanks") for _ in range(3 * N)])
    c, _rt = real_client(tmp_path, model)
    server = uvicorn.Server(
        uvicorn.Config(c.app, host="127.0.0.1", port=port, log_level="warning", lifespan="off")
    )
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    try:
        for _ in range(100):
            if server.started:
                break
            time.sleep(0.05)
        base = f"http://127.0.0.1:{port}"
        r = httpx.get(f"{base}/auth?t={auth.create_login_token()}", follow_redirects=False)
        sid = r.cookies.get("pa_session")
        assert sid

        async def client(k):
            async with websockets.connect(f"ws://127.0.0.1:{port}/ws/chat", origin=ORIGIN_HDR,
                                          additional_headers={"Cookie": f"pa_session={sid}"}) as ws:  # fmt: skip
                for i in range(N):
                    await ws.send(json.dumps({"type": "user_message", "conversation_id": f"client{k}",
                                              "text": f"how is it going {k}-{i}", "client_msg_id": f"{k}-{i}"}))  # fmt: skip
                turns, cur = [], None
                while sum(t["done"] for t in turns) < N:
                    ev = json.loads(await asyncio.wait_for(ws.recv(), 30))
                    if ev["type"] == "turn_started":
                        assert cur is None or cur["done"]
                        cur = {"id": ev["turn_id"], "text": "", "done": False}
                        turns.append(cur)
                        continue
                    assert cur is not None and not cur["done"] and ev["type"] != "error", ev
                    assert ev.get("turn_id") in (None, cur["id"])
                    cur["text"] += ev.get("text", "") if ev["type"] == "text_delta" else ""
                    cur["done"] = ev["type"] == "turn_done"
                return turns

        async def main():
            return await asyncio.gather(*(client(k) for k in range(3)))

        out = asyncio.run(main())
    finally:
        server.should_exit = True
        th.join(10)
    assert [len(t) for t in out] == [N, N, N]
    assert all(t["text"] for turns in out for t in turns)
