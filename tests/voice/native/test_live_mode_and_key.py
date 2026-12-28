"""Hands-free on and off without a restart, the talk key at any time, and a key press that cannot listen says why."""

from __future__ import annotations

import asyncio
import struct
from pathlib import Path
from typing import Any

import pytest

from personal_assistant import cli as pacli
from personal_assistant import notify
from personal_assistant.voice.native import cli as vcli
from personal_assistant.voice.native import control
from personal_assistant.voice.native.wake import AcousticWakeGate

from .test_daemon import Notifier, make, speak_segment, win


def frame(utt: int, seq: int = 0) -> bytes:
    return struct.pack("<II", utt, seq) + b"\x10\x10" * 480


def hellos(ws: Any) -> list[str]:
    return [j["mode"] for j in ws.json if j["type"] == "hello"]


def test_hands_free_starts_at_once_and_stops_at_once(tmp_path: Path) -> None:
    async def go() -> None:
        cfg: dict[str, Any] = {"mode": "handsfree"}
        d, ws, _, _ = make(tmp_path, mode="ptt", reload=lambda: cfg)
        await speak_segment(d)
        assert ws.audio == [], "push-to-talk: nothing leaves without a press"
        out = await d._control("reload", None)
        assert "mode" in out["applied"] and d.status()["mode"] == "handsfree"
        assert hellos(ws)[-1] == "handsfree" and d.gate.max_segment_s == 8.0
        await speak_segment(d)
        sent = len(ws.audio)
        assert sent > 0
        cfg["mode"] = "ptt"
        await d._control("reload", None)
        assert hellos(ws)[-1] == "ptt" and d.gate.max_segment_s is None
        await speak_segment(d)
        assert len(ws.audio) == sent, "listening for the wake phrase ended with the switch"

    asyncio.run(go())


def test_the_acoustic_engine_is_loaded_for_a_live_switch(tmp_path: Path) -> None:
    class Model:
        def predict(self, _x: Any) -> dict[str, float]:
            return {"m": 0.0}

    async def go() -> None:
        gate = AcousticWakeGate(Model())
        d, ws, _, _ = make(
            tmp_path, mode="ptt", reload=lambda: {"mode": "handsfree"}, load_wake=lambda c: gate
        )
        await d._control("reload", None)
        assert d.acoustic is gate and d.status()["wake_engine"] == "acoustic"
        await speak_segment(d)
        assert ws.audio == [], "no wake phrase heard: nothing is sent"

    asyncio.run(go())


def test_a_reload_takes_the_acoustic_engine_of_a_new_wake_phrase(tmp_path: Path) -> None:
    async def go() -> None:
        gates: dict[str, Any] = {"hey nova": object(), "hey falcon": None}
        cfg = {"mode": "handsfree", "wake_phrase": "hey falcon"}
        d, _, _, _ = make(
            tmp_path, mode="handsfree", reload=lambda: cfg, load_wake=lambda c: gates[c["wake_phrase"]]
        )
        d.acoustic = gates["hey nova"]
        await d._control("reload", None)
        assert d.acoustic is None, "the old phrase's model must not guard the new phrase"

    asyncio.run(go())


def test_a_reload_without_a_new_mode_changes_nothing(tmp_path: Path) -> None:
    async def go() -> None:
        for cfg in ({}, {"mode": "ptt"}, {"mode": "loud"}, {"mode": None}):
            d, ws, _, _ = make(tmp_path, mode="ptt", reload=lambda c=cfg: c)
            await d._control("reload", None)
            assert d.mode == "ptt" and hellos(ws) == []

    asyncio.run(go())


def test_a_live_switch_never_opens_a_paused_or_yielded_microphone(tmp_path: Path) -> None:
    async def go() -> None:
        d, ws, _, _ = make(tmp_path, mode="ptt", reload=lambda: {"mode": "handsfree", "enabled": False})
        await d._control("mute", "on")
        await d._control("reload", None)
        assert d.muted and d.mode == "handsfree"
        await speak_segment(d)
        assert ws.audio == []

        d, ws, _, _ = make(tmp_path, mode="ptt", reload=lambda: {"mode": "handsfree"})
        d._yielded = ["vocalinux"]
        await d._control("reload", None)
        assert "handsfree" not in hellos(ws)
        await speak_segment(d)
        assert ws.audio == []

    asyncio.run(go())


def test_a_switch_during_a_press_waits_for_its_turn(tmp_path: Path) -> None:
    async def go() -> None:
        d, ws, _, _ = make(tmp_path, mode="ptt", reload=lambda: {"mode": "handsfree"})
        await d.ptt("down")
        await d.on_window(win(True))
        await d._control("reload", None)
        assert d.ptt_active and hellos(ws) == []
        await d.on_window(win(True))
        await d.ptt("up")
        assert hellos(ws) == [], "the question that was just asked is not cut off"
        await d._on_event({"type": "turn_done"})
        assert hellos(ws) == ["handsfree"]

    asyncio.run(go())


@pytest.mark.parametrize("mode", ["ptt", "handsfree"])
@pytest.mark.parametrize("how", [("ptt", "toggle"), ("stop", None)])
def test_the_key_silences_speech_and_late_audio(
    tmp_path: Path, mode: str, how: tuple[str, str | None]
) -> None:
    async def go() -> None:
        d, ws, _, _ = make(tmp_path, mode=mode)
        await d._on_event({"type": "tts_begin", "utterance_id": 7})
        d._on_audio(frame(7))
        assert d.sink.buffer.pending_for(7) > 0
        assert (await d._control(*how))["ok"] is True
        d._on_audio(frame(7, 1))  # was on its way before the server knew
        assert d.sink.buffer.pending_for(7) == 0
        assert ws.json[-1]["type"] == ("ptt_down" if how[0] == "ptt" else "stop")
        await d._on_event({"type": "tts_begin", "utterance_id": 8})
        d._on_audio(frame(8))
        assert d.sink.buffer.pending_for(8) > 0, "the next answer is heard"

    asyncio.run(go())


def test_the_daemon_started_with_a_mode_keeps_it(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(vcli, "daemon_config", lambda: {"mode": "handsfree", "cues": "soft"})
    assert vcli._reloaded("ptt") == {"cues": "soft"}
    assert vcli._reloaded(None)["mode"] == "handsfree"


@pytest.mark.parametrize("failure", ["refused", "timeout", "ok"])
def test_a_key_press_that_cannot_listen_says_why(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], failure: str
) -> None:
    n = Notifier()
    monkeypatch.setattr(notify, "make_notifier", lambda: n)

    def request(*_a: Any, **_k: Any) -> dict[str, Any]:
        if failure == "timeout":
            raise TimeoutError
        return {"ok": True} if failure == "ok" else {"ok": False, "error": "not running"}

    monkeypatch.setattr(control, "request", request)
    assert pacli.main(["ptt", "toggle"]) == (0 if failure == "ok" else 1)
    assert n.calls == [], "in a terminal the printed line is enough"
    pacli.main(["ptt", "toggle", "--notify"])
    want = {"refused": "Not running", "timeout": "The voice service is busy and did not answer; try again"}
    assert n.calls == ([] if failure == "ok" else [("Jarvis did not listen", want[failure])])
    assert "Traceback" not in capsys.readouterr().err
