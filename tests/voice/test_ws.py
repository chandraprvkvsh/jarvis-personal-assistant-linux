from __future__ import annotations

import json
import struct
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from personal_assistant.app import create_app
from personal_assistant.contracts.fakes import fake_services
from personal_assistant.contracts.voice import AudioFormat
from personal_assistant.voice import ws as vws
from personal_assistant.voice.runtime import FakeVoiceRuntime

URL = "ws://127.0.0.1:8780/ws/voice"
ORIGIN = {"origin": "http://127.0.0.1:8780"}
HELLO = json.dumps({"type": "hello", "mode": "ptt", "conversation_id": "c1", "sample_rate": 16000})
FRAME = (np.zeros(320, dtype="<i2") + 500).tobytes()  # 20 ms at 16 kHz


def client(*, fake: bool = True, validator: Any = None) -> TestClient:
    app = create_app(fake_services(), fake=fake)
    if validator is not None:
        app.state.validate_session = validator
    return TestClient(app, base_url="http://127.0.0.1:8780")


def close_code(ws: Any) -> int:
    """Read until the server closes; returns the close code."""
    for _ in range(50):
        m = ws.receive()
        if m["type"] == "websocket.close":
            return int(m["code"])
    raise AssertionError("socket was not closed")


def test_bad_origin_refused() -> None:
    for origin in ("http://evil.example", "http://127.0.0.1:9999", "null"):
        with pytest.raises(WebSocketDisconnect) as ei:
            with client().websocket_connect(URL, headers={"origin": origin}):
                pass
        assert ei.value.__class__.__name__ in ("WebSocketDenialResponse", "WebSocketDisconnect")
    with pytest.raises(WebSocketDisconnect):
        with client().websocket_connect(URL):  # no Origin header at all
            pass


def test_no_session_refused_when_not_fake() -> None:
    with pytest.raises(WebSocketDisconnect):
        with client(fake=False).websocket_connect(URL, headers=ORIGIN):
            pass
    with pytest.raises(WebSocketDisconnect):
        with client(fake=False, validator=lambda cookie: cookie == "good").websocket_connect(
            URL, headers={**ORIGIN, "cookie": "pa_session=bad"}
        ):
            pass


def test_valid_session_cookie_accepted() -> None:
    seen: list[Any] = []

    def validate(cookie: Any) -> bool:
        seen.append(cookie)
        return bool(cookie == "good")

    c = client(fake=False, validator=validate)
    c.app.state.voice_runtime = FakeVoiceRuntime()  # type: ignore[attr-defined]
    with c.websocket_connect(URL, headers={**ORIGIN, "cookie": "pa_session=good"}) as ws:
        ws.send_text(HELLO)
        assert ws.receive_json()["type"] == "ready"
    assert seen == ["good"]


def test_push_to_talk_turn_over_socket() -> None:
    c = client()
    with c.websocket_connect(URL, headers=ORIGIN) as ws:
        ws.send_text(HELLO)
        assert ws.receive_json() == {"type": "ready", "mode": "ptt", "output_sample_rate": 24000}
        ws.send_text(json.dumps({"type": "ptt_down"}))
        for _ in range(12):
            ws.send_bytes(FRAME)
        ws.send_text(json.dumps({"type": "ptt_up"}))
        texts: list[dict[str, Any]] = []
        binaries: list[bytes] = []
        while not texts or texts[-1]["type"] != "tts_end":
            m = ws.receive()
            if m.get("bytes") is not None:
                binaries.append(m["bytes"])
            else:
                texts.append(json.loads(m["text"]))
    types = [t["type"] for t in texts]
    assert types[0] == "transcript" and texts[0]["text"] == "hello assistant"
    assert "turn_started" in types and "text_delta" in types and "turn_done" in types
    assert types.index("tts_begin") < types.index("tts_end")
    assert binaries
    utt, seq = struct.unpack("<II", binaries[0][:8])
    assert (utt, seq) == (1, 0) and (len(binaries[0]) - 8) % 2 == 0
    assert [struct.unpack("<II", b[:8])[1] for b in binaries] == list(range(len(binaries)))


def test_oversized_frame_closes_1009() -> None:
    with client().websocket_connect(URL, headers=ORIGIN) as ws:
        ws.send_text(HELLO)
        ws.receive_json()
        ws.send_bytes(b"\x00" * 5000)
        assert close_code(ws) == vws.WS_TOO_BIG


def test_frame_rate_limit_closes_1008() -> None:
    with client().websocket_connect(URL, headers=ORIGIN) as ws:
        ws.send_text(HELLO)
        ws.receive_json()
        for _ in range(vws.MAX_FRAMES_PER_S + 20):
            ws.send_bytes(FRAME)
        assert close_code(ws) == vws.WS_POLICY


@pytest.mark.parametrize(
    "first",
    [
        "not json",
        json.dumps({"type": "ptt_down"}),
        json.dumps({"type": "hello", "mode": "ptt", "conversation_id": "../x", "sample_rate": 16000}),
        json.dumps({"type": "hello", "mode": "ptt", "conversation_id": "c", "sample_rate": 48000}),
        json.dumps({"type": "hello", "mode": "evil", "conversation_id": "c"}),
    ],
)
def test_bad_hello_closes(first: str) -> None:
    with client().websocket_connect(URL, headers=ORIGIN) as ws:
        ws.send_text(first)
        assert close_code(ws) in (vws.WS_POLICY, vws.WS_BAD_DATA)


def test_unknown_command_closes() -> None:
    with client().websocket_connect(URL, headers=ORIGIN) as ws:
        ws.send_text(HELLO)
        ws.receive_json()
        ws.send_text(json.dumps({"type": "shell", "cmd": "rm -rf /"}))
        assert close_code(ws) == vws.WS_POLICY


def test_frame_limiter_window() -> None:
    t = [0.0]
    lim = vws.FrameLimiter(3, clock=lambda: t[0])
    assert [lim.allow() for _ in range(4)] == [True, True, True, False]
    t[0] = 1.1
    assert lim.allow()


class FakeWS:
    def __init__(self) -> None:
        self.sent: list[bytes] = []

    async def send_bytes(self, b: bytes) -> None:
        self.sent.append(b)


@pytest.mark.anyio
async def test_cancelled_utterance_frames_are_dropped() -> None:
    ws = FakeWS()
    sink = vws.WSSink(ws)  # type: ignore[arg-type]
    pcm = np.zeros(24000, dtype=np.float32)  # 1 s = 48000 bytes = 10 chunks
    fmt = AudioFormat(sample_rate=24000)
    await sink.cancel(7)
    await sink.play(7, pcm, fmt)
    assert ws.sent == []  # already cancelled: nothing is sent
    await sink.play(8, pcm, fmt)
    assert len(ws.sent) == 10 and struct.unpack("<II", ws.sent[0][:8]) == (8, 0)
    assert struct.unpack("<II", ws.sent[-1][:8]) == (8, 9)


def test_played_and_output_ok_forwarded_to_consumer() -> None:
    got: list[tuple[str, str, Any]] = []

    class Events:
        def played(self, conv: str, utt: int) -> None:
            got.append(("played", conv, utt))

        def output_ok(self, conv: str, ok: bool) -> None:
            got.append(("ok", conv, ok))

    c = client()
    c.app.state.voice_events = Events()  # type: ignore[attr-defined]
    with c.websocket_connect(URL, headers=ORIGIN) as ws:
        ws.send_text(HELLO)
        ws.receive_json()
        ws.send_text(json.dumps({"type": "played", "utterance_id": 4}))
        ws.send_text(json.dumps({"type": "output_ok", "ok": False}))
        ws.send_text(json.dumps({"type": "played", "utterance_id": "x"}))  # malformed: closes
        assert close_code(ws) == vws.WS_POLICY
    assert got == [("played", "c1", 4), ("ok", "c1", False)]
