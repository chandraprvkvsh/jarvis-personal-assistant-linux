"""The console overview's `voice` field: the daemon writes a small status file (0600, atomic) under XDG_RUNTIME_DIR;
the web app reads it through `app.state.voice_status`. Only the five documented keys ever leave the file."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from personal_assistant.voice.native import status_file as sf

from .helpers import make_daemon

SNAP = {"state": "listening", "since": 1767000000, "muted": False, "mode": "hands_free", "headphones": True}


def test_path_sits_next_to_the_control_socket(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    assert sf.status_path() == tmp_path / "personal-assistant" / "voice-status.json"


def test_write_is_atomic_and_private(tmp_path: Path) -> None:
    p = tmp_path / "pa" / "voice-status.json"
    sf.write_status(SNAP, p, now=1767000005.0)
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(p.parent).st_mode) == 0o700
    assert [x.name for x in p.parent.iterdir()] == ["voice-status.json"]  # no temp file left behind
    assert json.loads(p.read_text()) == {**SNAP, "updated": 1767000005}


def test_read_gives_exactly_the_schema(tmp_path: Path) -> None:
    p = tmp_path / "pa" / "voice-status.json"
    sf.write_status({**SNAP, "transcript": "SECRET", "reason": "mic error text"}, p, now=100.0)
    assert sf.voice_status(p, now=lambda: 101.0) == SNAP


def test_missing_file_means_no_voice_field(tmp_path: Path) -> None:
    assert sf.voice_status(tmp_path / "nope.json") is None


def test_stale_file_means_off(tmp_path: Path) -> None:
    p = tmp_path / "pa" / "voice-status.json"
    sf.write_status(SNAP, p, now=100.0)
    got = sf.voice_status(p, now=lambda: 100.0 + sf.STALE_S + 1)
    assert got is not None and got["state"] == "off" and got["since"] == 100


@pytest.mark.parametrize("attack", ["symlink", "world_readable", "garbage", "huge"])
def test_untrusted_files_are_ignored(tmp_path: Path, attack: str) -> None:
    p = tmp_path / "pa" / "voice-status.json"
    sf.write_status(SNAP, p, now=100.0)
    if attack == "symlink":
        real = tmp_path / "elsewhere.json"
        real.write_text(p.read_text())
        os.chmod(real, 0o600)
        p.unlink()
        p.symlink_to(real)
    elif attack == "world_readable":
        os.chmod(p, 0o644)
    elif attack == "garbage":
        p.write_text("{not json")
    else:
        p.write_text(json.dumps({**SNAP, "pad": "x" * 10_000}))
    assert sf.voice_status(p, now=lambda: 101.0) is None


def test_daemon_writes_its_state(tmp_path: Path) -> None:
    p = tmp_path / "pa" / "voice-status.json"
    d, ws, clock, _ = make_daemon(tmp_path, status_path=p, wall=lambda: 1767000000.0)
    ws.connected = True
    d._source_ok = True
    d.publish_status()
    got = sf.voice_status(p, now=lambda: 1767000001.0)
    assert got == {"state": "listening", "since": 1767000000, "muted": False, "mode": "hands_free",
                   "headphones": False, "conversation": "idle"}  # fmt: skip
    d.muted = True
    d.publish_status()
    got = sf.voice_status(p, now=lambda: 1767000001.0)
    assert got is not None and got["state"] == "muted" and got["muted"] is True


def test_daemon_marks_off_on_exit(tmp_path: Path) -> None:
    p = tmp_path / "pa" / "voice-status.json"
    d, ws, clock, _ = make_daemon(tmp_path, status_path=p, wall=lambda: 1767000000.0)
    d.publish_status()
    d.publish_stopped()
    got = sf.voice_status(p, now=lambda: 1767000001.0)
    assert got is not None and got["state"] == "off"


def test_registered_provider_reaches_the_overview(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from personal_assistant.app import create_app
    from personal_assistant.console import quick as q

    async def stub(_state, _cfgs=None, transports=None):  # type: ignore[no-untyped-def]
        return {"generated_utc": 1}

    monkeypatch.setattr(q, "build_overview", stub)
    p = tmp_path / "pa" / "voice-status.json"
    sf.write_status(SNAP, p)
    app = create_app(fake=True, auth=False)
    sf.register(app, p)
    r = TestClient(app, base_url="http://127.0.0.1").get("/api/v1/console/overview")
    assert r.status_code == 200 and r.json()["voice"] == SNAP


def test_real_app_registers_the_provider_and_fake_does_not() -> None:
    from personal_assistant.app import create_app
    from personal_assistant.contracts.fakes import fake_services

    real = create_app(services=fake_services(), fake=False, auth=False)
    assert callable(getattr(real.state, "voice_status", None))
    assert getattr(create_app(fake=True, auth=False).state, "voice_status", None) is None
