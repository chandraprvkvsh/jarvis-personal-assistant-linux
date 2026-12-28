"""ControlSocket: $XDG_RUNTIME_DIR/personal-assistant/voice.sock (dir 0700, socket 0600, same-uid peers only)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import socket
import stat
import struct
import sys
import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

Handler = Callable[[str, str | None], Awaitable[dict[str, Any]]]
COMMANDS = {"ptt", "stop", "mute", "approve", "status", "devices", "reload"}
MAX_LINE = 4096


def socket_path() -> Path:
    rt = os.environ.get("XDG_RUNTIME_DIR")
    base = Path(rt) if rt else Path(tempfile.gettempdir()) / f"personal-assistant-{os.getuid()}"
    return base / "personal-assistant" / "voice.sock" if rt else base / "voice.sock"


def peer_uid(sock: socket.socket) -> int | None:
    """UID of the connected peer: SO_PEERCRED on Linux, LOCAL_PEERCRED (xucred) on macOS. Any other platform, or a
    failed lookup, returns -1 (nobody), so the connection is refused rather than allowed."""
    try:
        if sys.platform.startswith("linux"):
            data = sock.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
            return int(struct.unpack("3i", data)[1])
        if sys.platform == "darwin":
            # struct xucred { u_int cr_version; uid_t cr_uid; short cr_ngroups; gid_t cr_groups[16]; }
            fmt = "@IIh16I"
            data = sock.getsockopt(0, 1, struct.calcsize(fmt))  # SOL_LOCAL=0, LOCAL_PEERCRED=1
            return int(struct.unpack(fmt, data)[1])
    except OSError:
        pass
    return -1


def prepare_dir(path: Path) -> None:
    """Create the socket's folder 0700. Symlinks are refused (the folder may sit under a shared /tmp)."""
    d = path.parent
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    st = os.lstat(d)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise PermissionError(f"{d} is a symlink or not a folder")
    if st.st_uid != os.getuid():
        raise PermissionError(f"{d} is not owned by you")
    fd = os.open(d, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0))
    try:
        if st.st_mode & 0o077:
            os.fchmod(fd, 0o700)
    finally:
        os.close(fd)


class ControlSocket:
    def __init__(self, handler: Handler, path: Path | None = None, uid: int | None = None) -> None:
        self.path = path or socket_path()
        self._handler = handler
        self._uid = os.getuid() if uid is None else uid
        self._server: asyncio.AbstractServer | None = None

    async def start(self) -> None:
        prepare_dir(self.path)
        if self.path.exists() or self.path.is_symlink():
            if await _alive(self.path):
                raise RuntimeError("another `pa voice` is already running")
            self.path.unlink()
        old = os.umask(0o177)  # socket created 0600
        try:
            self._server = await asyncio.start_unix_server(self._client, path=str(self.path))
        finally:
            os.umask(old)
        os.chmod(self.path, 0o600)

    async def close(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
        with contextlib.suppress(FileNotFoundError):
            self.path.unlink()

    async def _client(self, r: asyncio.StreamReader, w: asyncio.StreamWriter) -> None:
        try:
            sock = w.get_extra_info("socket")
            uid = peer_uid(sock) if sock is not None else None
            if uid != self._uid:
                w.write(b'{"ok":false,"error":"forbidden"}\n')
                await w.drain()
                return
            line = await asyncio.wait_for(r.readline(), 5.0)
            reply = await self._dispatch(line)
            w.write(json.dumps(reply).encode() + b"\n")
            await w.drain()
        except Exception:
            pass
        finally:
            w.close()

    async def _dispatch(self, line: bytes) -> dict[str, Any]:
        if len(line) > MAX_LINE:
            return {"ok": False, "error": "too long"}
        try:
            req = json.loads(line)
            cmd, arg = req["cmd"], req.get("arg")
        except Exception:
            return {"ok": False, "error": "bad request"}
        if cmd not in COMMANDS or not (arg is None or isinstance(arg, str)) or (arg and len(arg) > 64):
            return {"ok": False, "error": "unknown command"}
        try:
            return await self._handler(cmd, arg)
        except Exception as e:
            return {"ok": False, "error": f"{type(e).__name__}"}


async def _alive(path: Path) -> bool:
    try:
        _, w = await asyncio.wait_for(asyncio.open_unix_connection(str(path)), 1.0)
    except Exception:
        return False
    w.close()
    return True


def request(
    cmd: str, arg: str | None = None, *, path: Path | None = None, timeout: float = 5.0
) -> dict[str, Any]:
    """Blocking client used by `pa ptt ...`, `pa voice stop|status|devices`."""
    p = path or socket_path()
    s = socket.socket(socket.AF_UNIX)
    s.settimeout(timeout)
    try:
        s.connect(str(p))
        s.sendall(json.dumps({"cmd": cmd, "arg": arg}).encode() + b"\n")
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = s.recv(4096)
            if not chunk:
                break
            buf += chunk
        out: dict[str, Any] = json.loads(buf)
        return out
    except (FileNotFoundError, ConnectionRefusedError):
        return {"ok": False, "error": "not running (start it with `pa voice`)"}
    finally:
        s.close()
