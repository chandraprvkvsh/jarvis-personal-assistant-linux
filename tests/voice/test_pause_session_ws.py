# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
""" "pause Jarvis" said aloud pauses (after the words are said, no model call), and a browser tab loses its
microphone socket when Jarvis is paused from anywhere."""

from __future__ import annotations

import json

import pytest

from personal_assistant.contracts.fakes import FakeAssistantService, FakeSTT, FakeVAD
from personal_assistant.contracts.settings import VoiceSettings
from personal_assistant.voice import pause_words
from personal_assistant.voice import ws as vws

from .test_session import FRAME, Script, make, wait_for
from .test_ws import HELLO, ORIGIN, URL, client, close_code


async def _say(text, *, ptt, hook=True, wake="hey jarvis"):
    a = FakeAssistantService()
    paused = []

    async def pause():
        paused.append(True)

    probs = [0.0] * 3 + [0.9] * 12 + [0.0] * 25
    s, sink, events = make(
        a, stt=FakeSTT([text]), vad=FakeVAD(probs),
        settings=VoiceSettings(mode="ptt" if ptt else "handsfree", wake_phrase=wake),
    )  # fmt: skip
    if hook:
        s.pause_hook = pause
    steps = [s.ptt_down, *[FRAME] * 10, s.ptt_up] if ptt else [FRAME] * len(probs)

    async def tail():
        for _ in range(3):
            try:
                await wait_for(lambda: bool(paused), 0.3)
            except AssertionError:
                pass

    await s.run(Script(steps, tail), sink, "c")
    return a, paused, events, sink


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("text", "ptt"),
    [
        ("pause Jarvis", False),
        ("hey jarvis stop listening", False),
        ("stop listening", True),
        ("paws Jarvis", True),
    ],
)
async def test_spoken_pause(text, ptt):
    a, paused, events, sink = await _say(text, ptt=ptt)
    assert paused == [True] and a.calls == []
    said = [e for e in events if isinstance(e, dict) and e.get("type") == "text_delta"]
    assert said and said[0]["text"] == pause_words.SAID and any(c[0] == "play" for c in sink.calls)


@pytest.mark.anyio
async def test_bare_stop_listening_from_a_tv_is_not_for_us():
    a, paused, _e, _s = await _say("stop listening", ptt=False)
    assert paused == [] and a.calls == []


@pytest.fixture
def pausable(monkeypatch):
    state = {"paused": False}

    async def saved():
        return state["paused"]

    monkeypatch.setattr(vws, "_saved_pause", saved)
    monkeypatch.setattr(vws, "PAUSE_POLL_S", 0.02)
    return state


def test_a_browser_cannot_open_the_microphone_while_paused(pausable):
    pausable["paused"] = True
    with client().websocket_connect(URL, headers=ORIGIN) as ws:
        ws.send_text(HELLO)
        e = ws.receive_json()
        assert e["code"] == "voice_paused" and "paused" in e["message"]
        assert close_code(ws) == vws.WS_POLICY


def test_pausing_ends_an_open_browser_session(pausable):
    with client().websocket_connect(URL, headers=ORIGIN) as ws:
        ws.send_text(HELLO)
        assert ws.receive_json()["type"] == "ready"
        pausable["paused"] = True
        assert ws.receive_json()["code"] == "voice_paused"
        assert close_code(ws) == vws.WS_POLICY


def test_the_native_daemon_stays_connected_while_paused(pausable):
    pausable["paused"] = True
    hello = {**json.loads(HELLO), "capabilities": {"native": True, "half_duplex": True}}
    with client().websocket_connect(URL, headers=ORIGIN) as ws:
        ws.send_text(json.dumps(hello))
        assert ws.receive_json()["type"] == "ready"
