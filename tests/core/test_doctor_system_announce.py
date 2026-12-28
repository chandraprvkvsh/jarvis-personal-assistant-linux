import asyncio

import pytest
from fastapi.testclient import TestClient

from personal_assistant import paths
from personal_assistant.agent import doctor_system as ds
from personal_assistant.app import create_app


class Probe:
    def dnd(self):
        return False, "gsettings"

    def locked(self):
        return None, "unavailable"


def test_desktop_state_reports_values_and_unknowns():
    r = {c["name"]: c for c in ds.desktop_state(Probe())}
    assert r["do-not-disturb"]["status"] == "ok" and "off" in r["do-not-disturb"]["detail"]
    assert r["screen lock"]["status"] == "warn" and "assume" in r["screen lock"]["detail"]


def test_voice_daemon_status_variants():
    up = {"ok": True, "state": "idle", "mode": "ptt", "connected": True, "muted": False, "mic_ok": True}
    assert ds.voice_daemon(lambda *a, **k: up)["status"] == "ok"
    assert ds.voice_daemon(lambda *a, **k: {**up, "mic_ok": False})["status"] == "warn"
    assert "not running" in ds.voice_daemon(lambda *a, **k: {"ok": False, "error": "x"})["detail"]


def test_audio_library_missing_is_a_warning_with_the_fix(monkeypatch):
    import builtins

    real = builtins.__import__

    def fake(name, *a, **k):
        if name == "sounddevice":
            raise OSError("PortAudio library not found")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake)
    r = ds.audio_library()
    assert r["status"] == "warn" and "portaudio" in r["detail"].lower()


def test_announcer_check_warns_when_kill_switch_is_on(tmp_path, monkeypatch):
    from personal_assistant.data.db import connect
    from personal_assistant.memory.store import SettingsStore

    monkeypatch.setattr(paths, "db_path", lambda: tmp_path / "a.db")
    assert "not created" in ds.announcer()["detail"]
    conn = connect(tmp_path / "a.db")
    SettingsStore(conn).set_kill_switch(True, actor="user")
    conn.close()
    r = ds.announcer()
    assert r["status"] == "warn" and "kill switch" in r["detail"]


def test_announcer_is_not_installed_in_fake_mode():
    app = create_app(fake=True)
    assert getattr(app.state, "announcer", None) is None


@pytest.mark.anyio
async def test_announcer_installed_for_real_runtime_runs_and_stops_cleanly(tmp_path):
    from .helpers import make_runtime

    rt = make_runtime(tmp_path, None)
    app = create_app(runtime=rt, services=rt.services, auth=False, scheduler=True)
    assert app.state.announcer is not None
    async with app.router.lifespan_context(app):
        await asyncio.sleep(0.05)  # the tick loop is running
    with TestClient(
        create_app(runtime=rt, services=rt.services, auth=False), base_url="http://127.0.0.1:8780"
    ) as c:
        assert c.get("/api/v1/announcer").status_code == 200


def test_voice_readiness_is_one_line_with_exact_fixes():
    class P:
        def locked(self):
            return None, "unavailable"

        def dnd(self):
            return False, "gsettings"

        def headphones(self):
            return True, "pactl"

    missing = {"name": "audio library", "status": "warn", "detail": "PortAudio is missing"}
    ok = {"name": "audio tools", "status": "ok", "detail": "pw-dump"}
    r = ds.voice_readiness(P(), missing, ok)
    assert r["name"] == "voice readiness" and r["status"] == "warn" and "\n" not in r["detail"]
    assert "libportaudio2" in r["detail"] and "lock unknown" in r["detail"] and "loginctl" in r["detail"]
    assert "wake budget" in r["detail"]
    good = {"name": "audio library", "status": "ok", "detail": "ok"}

    class Q(P):
        def locked(self):
            return False, "loginctl"

    r = ds.voice_readiness(Q(), good, ok)
    assert r["status"] == "ok" and "Fix:" not in r["detail"]


def test_doctor_prints_a_fix_line_and_one_apt_command(monkeypatch):
    from personal_assistant.agent.doctor import format_results

    monkeypatch.setattr(ds.shutil, "which", lambda _n: None)
    monkeypatch.setattr(ds.sys, "platform", "linux")
    tools = ds.audio_tools()
    assert tools["status"] == "warn" and tools["fix"] == "sudo apt install pulseaudio-utils"
    lib = {"name": "audio library", "status": "warn", "detail": "PortAudio is missing",
           "fix": "sudo apt install libportaudio2"}  # fmt: skip
    text = format_results([lib, tools, {"name": "x", "status": "ok", "detail": "fine", "fix": "ignored"}])
    assert "       fix: sudo apt install libportaudio2" in text
    assert "run it yourself): sudo apt install libportaudio2 pulseaudio-utils" in text
    assert "ignored" not in text  # an ok check never shows a fix
    one = format_results([tools])
    assert "One command" not in one  # a single fix is not repeated


def test_cli_doctor_runs_system_checks_once(monkeypatch, capsys):
    from personal_assistant import cli

    calls = []
    monkeypatch.setattr(ds, "system_checks", lambda: calls.append(1) or [])
    monkeypatch.setattr(
        "personal_assistant.agent.doctor.check_app_health", lambda *a, **k: []
    )  # no real probes
    cli.main(["doctor"])
    assert calls == [1]
