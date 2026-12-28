from __future__ import annotations

import asyncio
import os
import stat
import tempfile
from pathlib import Path
from typing import Any

from personal_assistant.voice.native import control as ctl


def short_dir() -> Path:
    return Path(tempfile.mkdtemp(prefix="pav", dir=os.environ.get("PA_TEST_TMP")))


async def handler(cmd: str, arg: str | None) -> dict[str, Any]:
    return {"ok": True, "cmd": cmd, "arg": arg}


def test_socket_permissions_and_commands() -> None:
    p = short_dir() / "pa" / "voice.sock"

    async def go() -> list[dict[str, Any]]:
        cs = ctl.ControlSocket(handler, p)
        await cs.start()
        assert stat.S_IMODE(p.stat().st_mode) == 0o600
        assert stat.S_IMODE(p.parent.stat().st_mode) == 0o700
        out = [
            await asyncio.to_thread(ctl.request, "ptt", "toggle", path=p),
            await asyncio.to_thread(ctl.request, "status", path=p),
            await asyncio.to_thread(ctl.request, "rm", path=p),  # not a command
        ]
        await cs.close()
        assert not p.exists()
        return out

    r = asyncio.run(go())
    assert r[0] == {"ok": True, "cmd": "ptt", "arg": "toggle"}
    assert r[1]["cmd"] == "status"
    assert r[2]["ok"] is False


def test_loose_dir_is_tightened() -> None:
    d = short_dir() / "pa"
    d.mkdir(mode=0o755)
    os.chmod(d, 0o755)
    ctl.prepare_dir(d / "voice.sock")
    assert stat.S_IMODE(d.stat().st_mode) == 0o700


def test_foreign_uid_refused() -> None:
    p = short_dir() / "pa" / "voice.sock"

    async def go() -> dict[str, Any]:
        cs = ctl.ControlSocket(handler, p, uid=os.getuid() + 1)  # pretend we are another user
        await cs.start()
        r = await asyncio.to_thread(ctl.request, "status", path=p)
        await cs.close()
        return r

    assert asyncio.run(go()) == {"ok": False, "error": "forbidden"}


def test_stale_socket_replaced_and_live_one_refused() -> None:
    p = short_dir() / "pa" / "voice.sock"

    async def go() -> str:
        ctl.prepare_dir(p)
        import socket as s

        stale = s.socket(s.AF_UNIX)
        stale.bind(str(p))
        stale.close()  # file stays, nobody listens
        a = ctl.ControlSocket(handler, p)
        await a.start()
        try:
            await ctl.ControlSocket(handler, p).start()
        except RuntimeError as e:
            msg = str(e)
        await a.close()
        return msg

    assert "already running" in asyncio.run(go())


def test_request_when_not_running() -> None:
    r = ctl.request("status", path=short_dir() / "none.sock")
    assert r["ok"] is False and "not running" in r["error"]


def test_default_path_uses_runtime_dir(monkeypatch: Any) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", "/run/user/1000")
    assert str(ctl.socket_path()) == "/run/user/1000/personal-assistant/voice.sock"


def test_symlinked_socket_dir_refused(tmp_path: Path) -> None:
    real = short_dir() / "real"
    real.mkdir(mode=0o700)
    link = short_dir() / "link"
    link.symlink_to(real)
    import pytest

    with pytest.raises(PermissionError):
        ctl.prepare_dir(link / "voice.sock")


def test_macos_peer_check_is_not_skipped(monkeypatch: Any) -> None:
    import struct

    class Sock:
        def __init__(self, uid: int | None) -> None:
            self.uid = uid

        def getsockopt(self, level: int, opt: int, n: int) -> bytes:
            if self.uid is None:
                raise OSError("no")
            return struct.pack("@IIh16I", 0, self.uid, 1, *([0] * 16))

    monkeypatch.setattr("personal_assistant.voice.native.control.sys.platform", "darwin")
    assert ctl.peer_uid(Sock(501)) == 501  # type: ignore[arg-type]
    assert ctl.peer_uid(Sock(None)) == -1  # type: ignore[arg-type]
    monkeypatch.setattr("personal_assistant.voice.native.control.sys.platform", "freebsd")
    assert ctl.peer_uid(Sock(501)) == -1  # type: ignore[arg-type]  # unknown platform: refuse
