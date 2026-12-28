# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Pause Jarvis. One control (window, CLI, spoken), kept across a restart, resumed without a voice."""

from __future__ import annotations

import argparse

import pytest

from personal_assistant.appshell import cli as app_cli
from personal_assistant.appshell import desktop, voicemode
from personal_assistant.voice.native import cli as native_cli

from .test_voice_mode import GOOD, FakeDaemon, api, conn_factory, login, saved_mode  # noqa: F401


def test_pause_is_saved_so_a_restart_starts_paused(home):
    d = FakeDaemon()
    st = voicemode.set_paused(True, d, conn_factory)
    assert st["paused"] is True and st["mode"] == "muted" and d.muted
    assert (
        native_cli.daemon_config().get("enabled") is False
    )  # what run_daemon reads at start: it then runs muted
    assert voicemode.is_paused(conn_factory)
    st = voicemode.set_paused(False, d, conn_factory)
    assert st["paused"] is False and not d.muted and not voicemode.is_paused(conn_factory)
    assert native_cli.daemon_config().get("enabled") is True


def test_the_muted_mode_is_the_same_pause(home):
    d = FakeDaemon()
    voicemode.set_mode("muted", d, conn_factory)
    assert voicemode.is_paused(conn_factory)
    voicemode.set_mode("ptt", d, conn_factory)
    assert not voicemode.is_paused(conn_factory)


def test_resume_returns_to_the_saved_mode(home):
    d = FakeDaemon()
    voicemode.set_mode("wake", d, conn_factory)
    voicemode.set_paused(True, d, conn_factory)
    st = voicemode.set_paused(False, d, conn_factory)
    assert saved_mode() == "handsfree" and st["mode"] == "wake" and "Wake phrase" in st["message"]


def test_pause_works_when_the_voice_service_is_not_running(home):
    st = voicemode.set_paused(True, FakeDaemon(running=False), conn_factory)
    assert st["paused"] is True and st["running"] is False and voicemode.is_paused(conn_factory)


def test_a_daemon_that_refuses_is_reported(home):
    class Stuck(FakeDaemon):
        def __call__(self, cmd, arg=None):
            return {"ok": False} if cmd == "mute" else super().__call__(cmd, arg)

    with pytest.raises(voicemode.ModeError, match="did not"):
        voicemode.set_paused(True, Stuck(), conn_factory)


def test_cli_pause_resume_toggle(home, monkeypatch, capsys):
    d = FakeDaemon()
    monkeypatch.setattr(voicemode, "_request", d)
    p = argparse.ArgumentParser()
    app_cli.register(p.add_subparsers())

    def run(*argv):
        a = p.parse_args(list(argv))
        return a.func(a)

    assert run("pause") == 0 and d.muted
    assert "paused" in capsys.readouterr().out.lower()
    assert run("resume") == 0 and not d.muted
    assert run("pause", "--toggle") == 0 and d.muted
    assert run("pause", "--toggle") == 0 and not d.muted


def test_api_pause(api):  # noqa: F811
    c, d = api
    assert c.post("/api/v1/voice/pause", json={"paused": True}, headers=GOOD).status_code == 401
    login(c)
    assert c.post("/api/v1/voice/pause", json={"paused": True}).status_code == 403
    r = c.post("/api/v1/voice/pause", json={"paused": True}, headers=GOOD)
    assert r.status_code == 200 and r.json()["paused"] is True and d.muted
    assert c.get("/api/v1/voice/mode").json()["paused"] is True
    assert c.post("/api/v1/voice/pause", json={"paused": "x", "a": 1}, headers=GOOD).status_code == 422
    assert c.post("/api/v1/voice/pause", json={"paused": False}, headers=GOOD).json()["paused"] is False


def test_the_menu_entry_offers_pause_and_resume():
    text = desktop.render_desktop(["/opt/x/pa", "app"])
    assert "Actions=pause;resume;" in text
    assert "[Desktop Action pause]" in text and "Exec=/opt/x/pa pause" in text
    assert "[Desktop Action resume]" in text and "Exec=/opt/x/pa resume" in text
    assert desktop.validate_desktop(text) == []
    assert "Actions=" not in desktop.render_desktop(["/opt/x/pa", "app", "--background"], autostart=True)


def test_api_stop_talking_changes_no_setting(api):  # noqa: F811
    c, d = api
    assert c.post("/api/v1/voice/stop", json={}, headers=GOOD).status_code == 401
    login(c)
    assert c.post("/api/v1/voice/stop", json={}).status_code == 403
    before = c.get("/api/v1/voice/mode").json()
    for _ in range(12):  # never rate-limited
        assert c.post("/api/v1/voice/stop", json={}, headers=GOOD).status_code == 200
    assert c.get("/api/v1/voice/mode").json() == before and not d.muted
