# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""A3: the header's three-state voice control and its endpoint. A fake daemon socket stands in for `pa voice`; the
settings database lives in the sandbox HOME. No microphone, no voice service, no real port."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from personal_assistant import paths
from personal_assistant.app import create_app
from personal_assistant.appshell import voicemode
from personal_assistant.contracts.fakes import fake_services
from personal_assistant.data.db import connect
from personal_assistant.memory.store import SettingsStore
from personal_assistant.security import auth

ORIGIN = "http://127.0.0.1:8780"
GOOD = {"Origin": ORIGIN, "X-CSRF-Token": "csrfval"}


class FakeDaemon:
    def __init__(self, running=True, mode="handsfree", muted=False, yielded=(), engine="acoustic", hot=False):
        self.running, self.mode, self.muted = running, mode, muted
        self.yielded, self.engine, self.hot = list(yielded), engine, hot
        self.calls: list[tuple[str, str | None]] = []

    def __call__(self, cmd, arg=None):
        self.calls.append((cmd, arg))
        if not self.running:
            return {"ok": False, "error": "not running (start it with `pa voice`)"}
        if cmd == "status":
            return {
                "ok": True,
                "mode": self.mode,
                "muted": self.muted,
                "yielded_to": self.yielded,
                "wake_engine": self.engine,
                "heat_paused": self.hot,
                "last_error": "SECRET transcript text",
            }
        if cmd == "mute":
            self.muted = arg == "on"
            return {"ok": True, "muted": self.muted}
        if cmd == "reload":
            return {"ok": True, "applied": []}
        return {"ok": False}


def conn_factory():
    return connect(paths.db_path())


def saved_mode():
    c = conn_factory()
    try:
        return SettingsStore(c).get_sync().voice.mode
    finally:
        c.close()


def test_not_running_is_honest(home):
    st = voicemode.read(FakeDaemon(running=False), conn_factory)
    assert st["running"] is False and st["mode"] is None
    assert st["notes"][0]["text"] == "Voice service not running."
    assert st["start_command"] == "systemctl --user start jarvis-console-voice.service"
    with pytest.raises(voicemode.ModeError, match="not running"):
        voicemode.set_mode("muted", FakeDaemon(running=False), conn_factory)


def test_live_states_and_notes(home):
    d = FakeDaemon(yielded=["vocalinux"], engine="text")
    voicemode.set_mode("wake", d, conn_factory)
    st = voicemode.read(d, conn_factory)
    assert st["mode"] == "wake"
    texts = [n["text"] for n in st["notes"]]
    assert "Another app is using the mic (Vocalinux) so hands-free is paused." in texts
    assert "No wake model: using spoken phrase detection (slower)." in texts
    assert "SECRET" not in repr(st)  # daemon error text never leaves
    st = voicemode.read(FakeDaemon(muted=True), conn_factory)
    assert st["mode"] == "muted"


def test_bad_app_names_are_dropped(home):
    d = FakeDaemon(yielded=["<img src=x onerror=alert(1)>", "vocalinux"])
    voicemode.set_mode("wake", d, conn_factory)
    texts = " ".join(n["text"] for n in voicemode.read(d, conn_factory)["notes"])
    assert "<" not in texts and "Vocalinux" in texts


def test_set_mode_uses_the_pa_voice_set_mode_code(home, monkeypatch):
    from personal_assistant.voice.native import config_cli

    seen = []
    real = config_cli.set_value
    monkeypatch.setattr(
        config_cli, "set_value", lambda conn, k, v, **kw: seen.append((k, v)) or real(conn, k, v, **kw)
    )
    d = FakeDaemon(mode="handsfree", muted=True)
    st = voicemode.set_mode("ptt", d, conn_factory)
    assert seen == [("mode", "push-to-talk")]
    assert saved_mode() == "ptt"
    assert ("reload", None) in d.calls and ("mute", "off") in d.calls
    assert st["restart_needed"] is True and st["start_command"].startswith("systemctl --user restart")
    assert "Restart the voice service" in st["message"]


def test_mute_and_cycle(home):
    d = FakeDaemon()
    st = voicemode.set_mode("muted", d, conn_factory)
    assert st["mode"] == "muted" and d.muted is True
    assert [voicemode.next_mode(m) for m in ("wake", "ptt", "muted", None)] == [
        "ptt",
        "muted",
        "wake",
        "wake",
    ]
    with pytest.raises(voicemode.ModeError):
        voicemode.set_mode("loud", d, conn_factory)


def test_mode_saved_when_daemon_is_off(home):
    st = voicemode.set_mode("wake", FakeDaemon(running=False), conn_factory)
    assert saved_mode() == "handsfree" and "applies when the voice service starts" in st["message"]


# ------------------------------------------------------------------------------------------------------------- API
@pytest.fixture
def api(home, monkeypatch):
    # the in-process app is the one at ORIGIN: the offset `home` sets also moves the default port
    monkeypatch.setenv("PA_PORT", "8780")
    d = FakeDaemon()
    monkeypatch.setattr(voicemode, "_request", d)
    app = create_app(fake_services(), auth=True)
    c = TestClient(app, base_url=ORIGIN)
    return c, d


def login(c):
    tok = auth.create_login_token()
    assert c.get(f"/auth?t={tok}", follow_redirects=False).status_code == 303
    c.cookies.set("pa_csrf", "csrfval")


def test_api_needs_session_origin_and_csrf(api):
    c, d = api
    assert c.get("/api/v1/voice/mode").status_code == 401
    assert c.post("/api/v1/voice/mode", json={"mode": "muted"}, headers=GOOD).status_code == 401
    login(c)
    assert c.post("/api/v1/voice/mode", json={"mode": "muted"}).status_code == 403
    bad = {"Origin": "http://evil.example", "X-CSRF-Token": "csrfval"}
    assert c.post("/api/v1/voice/mode", json={"mode": "muted"}, headers=bad).status_code == 403
    assert c.post("/api/v1/voice/mode", json={"mode": "muted"}, headers={"Origin": ORIGIN}).status_code == 403
    assert d.muted is False  # nothing changed by a refused request


def test_api_get_and_set(api):
    c, d = api
    login(c)
    r = c.get("/api/v1/voice/mode")
    assert r.status_code == 200 and r.json()["running"] is True and r.json()["mode"] in ("wake", "ptt")
    r = c.post("/api/v1/voice/mode", json={"mode": "muted"}, headers=GOOD)
    assert r.status_code == 200 and r.json()["mode"] == "muted" and d.muted
    assert c.post("/api/v1/voice/mode", json={"mode": "loud"}, headers=GOOD).status_code == 422
    assert c.post("/api/v1/voice/mode", json={"mode": "muted", "x": 1}, headers=GOOD).status_code == 422


def test_api_not_running_is_409(api):
    c, d = api
    login(c)
    d.running = False
    r = c.post("/api/v1/voice/mode", json={"mode": "muted"}, headers=GOOD)
    assert r.status_code == 409 and "not running" in r.json()["detail"]


def test_api_rate_limited(api):
    c, d = api
    login(c)
    codes = [
        c.post("/api/v1/voice/mode", json={"mode": "muted"}, headers=GOOD).status_code for _ in range(12)
    ]
    assert codes[:10] == [200] * 10 and codes[10:] == [429, 429]


def test_unusable_database_is_plain(home):
    def broken():
        raise OSError("locked")

    st = voicemode.read(FakeDaemon(), broken)
    assert st["saved_mode"] == "ptt" and st["running"] is True
    with pytest.raises(voicemode.ModeError, match="could not be opened"):
        voicemode.set_mode("wake", FakeDaemon(), broken)


def test_a_daemon_that_does_not_answer_is_never_called_off_or_paused(home):
    def no_answer(cmd, arg=None):
        return {"ok": False, "error": "busy", "busy": True}

    st = voicemode.read(no_answer, conn_factory)
    assert st["unreachable"] is True and st["notes"][0]["code"] == "busy"
    with pytest.raises(voicemode.ModeError, match="microphone may still be open"):
        voicemode.set_paused(True, no_answer, conn_factory)
    assert voicemode.is_paused(conn_factory) is True  # saved first: a restart stays paused
    with pytest.raises(voicemode.ModeError, match="microphone may still be open"):
        voicemode.set_mode("muted", no_answer, conn_factory)


def test_state_needs_a_session_like_every_other_voice_route(api):
    c, _d = api
    c.app.state.voice_status = lambda: {"state": "speaking", "muted": False}
    assert c.get("/api/v1/voice/state").status_code == 401
    login(c)
    r = c.get("/api/v1/voice/state")
    assert r.status_code == 200 and r.json() == {"state": "speaking", "muted": False}
    assert r.headers["cache-control"] == "no-store"
    assert c.post("/api/v1/voice/state", json={}, headers=GOOD).status_code == 405  # read-only


def test_state_carries_two_fields_only_and_survives_a_broken_provider(api):
    c, d = api
    login(c)
    c.app.state.voice_status = lambda: {
        "state": "thinking",
        "muted": True,
        "transcript": "CANARY_SAID",
        "guests": "CANARY_GUEST",
        "mode": "hands_free",
        "headphones": True,
    }
    assert c.get("/api/v1/voice/state").json() == {"state": "thinking", "muted": True}

    def boom():
        raise RuntimeError("CANARY_ERR")

    for bad in (boom, None, lambda: {"state": "<b>x</b>"}, lambda: {"muted": True}):
        c.app.state.voice_status = bad
        r = c.get("/api/v1/voice/state")
        assert r.status_code == 200 and r.json() == {"state": None, "muted": None}
    assert d.muted is False  # asking changes nothing
