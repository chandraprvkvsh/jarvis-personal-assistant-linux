"""Real daemon + real WsClient + real /ws/voice (fake engines) over a loopback socket on a free port.

The socket is real, so this opts out of --disable-socket. The server is the in-process fake app; nothing
touches port 8780 or any user data.
"""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import uvicorn

from personal_assistant.app import create_app
from personal_assistant.contracts.fakes import fake_services
from personal_assistant.security.auth import create_login_token
from personal_assistant.voice.native.daemon import VoiceDaemon
from personal_assistant.voice.native.frames import WINDOW
from personal_assistant.voice.native.gate import LocalGate
from personal_assistant.voice.native.sink import NativeSink
from personal_assistant.voice.native.source import FakeSource
from personal_assistant.voice.native.wsclient import WsClient

from .fakes import FakeSD
from .test_daemon import Notifier, ScriptVAD, win

pytestmark = pytest.mark.enable_socket


@pytest.fixture
def server() -> Iterator[str]:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    cfg = uvicorn.Config(
        create_app(fake_services(), fake=True), host="127.0.0.1", port=port, log_level="error"
    )
    srv = uvicorn.Server(cfg)
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True
    t.join(5)


def test_ptt_turn_round_trip(server: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))  # throwaway login-token location

    async def go() -> tuple[int, int, list[dict[str, Any]]]:
        src = FakeSource()
        d = VoiceDaemon(
            mode="ptt",
            gate=LocalGate(ScriptVAD()),
            sink=NativeSink(sd=FakeSD()),
            source_factory=lambda dev: src,
            ws_factory=lambda **kw: WsClient(
                base_url=server, token_provider=lambda: create_login_token(kind="voice"), **kw
            ),
            notifier=Notifier(),
            headphones="yes",
            control_path=tmp_path / "pa" / "v.sock",
        )
        events: list[dict[str, Any]] = []
        orig = d._on_event

        async def spy(ev: dict[str, Any]) -> None:
            events.append(ev)
            await orig(ev)

        d.ws._on_event = spy
        run = asyncio.create_task(d.run())
        for _ in range(100):
            if d.ws.connected:
                break
            await asyncio.sleep(0.05)
        assert d.ws.connected, d.last_error
        await d.ptt("toggle")
        for _ in range(20):
            src.feed(win(True))
            await asyncio.sleep(0.01)
        for _ in range(40):
            src.feed(win(False))
            await asyncio.sleep(0.01)
        got = 0
        for _ in range(100):
            await asyncio.sleep(0.05)
            got = max(got, d.sink.buffer.pending())
            if any(e.get("type") == "tts_end" for e in events):
                break
        d.request_stop()
        await asyncio.wait_for(run, 5)
        return d.sent_frames, got, events

    sent, got, events = asyncio.run(go())
    kinds = [e.get("type") for e in events]
    assert "ready" in kinds and sent >= 20
    assert "tts_begin" in kinds and got > 0, kinds  # speech audio reached the speaker buffer
    assert WINDOW == 512
