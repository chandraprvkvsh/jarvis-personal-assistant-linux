"""`pa status` (one screen) and the robustness rows in `pa doctor`: web service, voice link, microphone, model."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from personal_assistant.agent import doctor_system as ds
from personal_assistant.agent import status as st
from personal_assistant.cli import build_parser, main


def test_pa_status_is_a_command() -> None:
    assert build_parser().parse_args(["status"]).command == "status"


UP: dict[str, Any] = {
    "web": {"up": True, "detail": "service active, 0 restarts"},
    "voice": {
        "ok": True,
        "state": "listening",
        "mode": "handsfree",
        "connected": True,
        "muted": False,
        "mic_ok": True,
        "input": "USB PnP",
        "output_ok": True,
        "last_error": None,
    },
    "model": {"up": True, "detail": "local-model at 127.0.0.1"},
    "announcer": {"enabled": True, "kill_switch": False, "wake_phrase": "hey petra"},
    "apps": {
        "momentum": True,
        "vitalis": True,
        "business_hub": True,
        "focus_shield": True,
        "wellbeing": False,
    },
    "cpu_c": 61.0,
}


def test_status_all_good_fits_one_screen() -> None:
    text = st.render(st.build(UP))
    lines = text.splitlines()
    assert len(lines) <= 14  # one screen
    assert all(len(line) <= 100 for line in lines)
    for word in ("web", "voice", "model", "announcer", "apps", "cpu"):
        assert any(line[7:].startswith(word) for line in lines), word
    assert "hey petra" in text and "USB PnP" in text and "wellbeing" in text


def test_status_names_every_problem_and_the_fix() -> None:
    bad = {
        **UP,
        "web": {"up": False, "detail": "service failed"},
        "voice": None,  # daemon not running
        "model": {"up": False, "detail": "unreachable"},
        "announcer": {"enabled": True, "kill_switch": True, "wake_phrase": None},
        "cpu_c": 93.0,
    }
    text = st.render(st.build(bad))
    low = text.lower()
    assert "down" in low and "systemctl --user restart personal-assistant" in text
    assert "not running" in low and "jarvis-console-voice" in text
    assert "kill switch on" in low and "pa kill off" in text
    assert "hot" in low
    assert st.exit_code(st.build(bad)) == 1
    assert st.exit_code(st.build(UP)) == 0


def test_status_voice_problems_are_specific() -> None:
    v = {**UP["voice"], "mic_ok": False, "connected": False, "last_error": "mic: DeviceMissing"}
    text = st.render(st.build({**UP, "voice": v}))
    assert "microphone" in text.lower() and "unplugged" in text.lower()
    assert "reconnecting" in text.lower()


def test_status_cli_prints_and_never_crashes_when_nothing_runs(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(st, "gather", lambda: {"web": {"up": False}, "voice": None})
    rc = main(["status"])
    out = capsys.readouterr().out
    assert rc in (0, 1) and "web" in out and "voice" in out


# ---------------------------------------------------------------- doctor rows
def test_voice_daemon_row_flags_lost_web_link() -> None:
    r = ds.voice_daemon(
        lambda *a, **k: {
            "ok": True,
            "state": "disconnected",
            "mode": "ptt",
            "connected": False,
            "muted": False,
            "mic_ok": True,
        }
    )
    assert r["status"] == "warn" and "reconnect" in r["detail"].lower()
    assert "systemctl --user restart personal-assistant" in r["fix"]


def test_voice_daemon_row_flags_unplugged_mic() -> None:
    r = ds.voice_daemon(
        lambda *a, **k: {
            "ok": True,
            "state": "idle",
            "mode": "ptt",
            "connected": True,
            "muted": False,
            "mic_ok": False,
            "input": "USB PnP",
            "last_error": "mic: DeviceMissing: input device 'USB PnP' not found",
        }
    )
    assert r["status"] == "warn" and "USB PnP" in r["detail"] and "unplug" in r["detail"].lower()


def test_voice_daemon_row_flags_dead_speaker() -> None:
    r = ds.voice_daemon(
        lambda *a, **k: {
            "ok": True,
            "state": "idle",
            "mode": "ptt",
            "connected": True,
            "muted": False,
            "mic_ok": True,
            "output_ok": False,
        }
    )
    assert r["status"] == "warn" and "speaker" in r["detail"].lower()


def test_web_service_row(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PA_DOCTOR_SANDBOX")  # `get` is faked: no port is reached
    up = ds.web_service(
        get=lambda url, **k: httpx.Response(200, json={"ok": True}),
        unit=lambda: {"ActiveState": "active", "NRestarts": "0"},
    )
    assert up["status"] == "ok"
    down = ds.web_service(
        get=lambda url, **k: (_ for _ in ()).throw(httpx.ConnectError("x")),
        unit=lambda: {"ActiveState": "failed", "NRestarts": "0"},
    )
    assert down["status"] == "warn" and "systemctl --user restart personal-assistant" in down["fix"]
    loop = ds.web_service(
        get=lambda url, **k: httpx.Response(200, json={"ok": True}),
        unit=lambda: {"ActiveState": "active", "NRestarts": "7"},
    )
    assert loop["status"] == "warn" and "restart" in loop["detail"].lower()
    nounit = ds.web_service(get=lambda url, **k: httpx.Response(200, json={"ok": True}), unit=lambda: None)
    assert nounit["status"] == "ok"


def test_model_row_reachable_and_down_give_the_spoken_behaviour() -> None:
    ok = ds.model_reachable(
        "http://127.0.0.1:1/v1", None, get=lambda url, **k: httpx.Response(200, json={"data": []})
    )
    assert ok["status"] == "ok"
    down = ds.model_reachable(
        "http://127.0.0.1:1/v1", None, get=lambda url, **k: (_ for _ in ()).throw(httpx.ConnectError("x"))
    )
    assert down["status"] == "warn" and "say" in down["detail"].lower()


def test_microphone_row() -> None:
    devs = [
        {"index": 0, "name": "HD-Audio", "inputs": 2, "outputs": 2},
        {"index": 4, "name": "USB PnP Sound Device", "inputs": 1, "outputs": 0},
    ]
    assert ds.microphone("usb pnp", devices=lambda: devs)["status"] == "ok"
    gone = ds.microphone("usb pnp", devices=lambda: devs[:1])
    assert gone["status"] == "warn" and "unplug" in gone["detail"].lower()
    assert ds.microphone(None, devices=lambda: devs)["status"] == "ok"
    assert (
        ds.microphone("usb pnp", devices=lambda: (_ for _ in ()).throw(OSError("no portaudio")))["status"]
        == "ok"
    )
