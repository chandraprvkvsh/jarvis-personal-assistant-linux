"""`pa services run`: the loop behind jarvis.service, plus a small control socket for `pa services` and the API.

- Starts every start_at_login service (dependency order), ticks every JARVIS_TICK seconds (default 3), writes
  status.json (0600) and pings the systemd watchdog. READY=1 is sent once the login set has settled.
- Control: a Unix socket (folder 0700, socket 0600, peer uid checked with SO_PEERCRED) accepting one JSON line:
  {"op": "status" | "up" | "down" | "restart", "names": [...]} -> one JSON line back. Nothing else is accepted.
- SIGTERM/SIGINT: stop OUR processes in reverse order and exit 0; docker projects keep running.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import signal
import socket
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Any

from personal_assistant.services.catalogue import NAME_RE, Catalogue, load

MAX_LINE = 8192


def state_dir() -> Path:
    env = os.environ.get("JARVIS_STATE_DIR", "").strip()
    if env:
        return Path(env)
    raw = os.environ.get("XDG_STATE_HOME", "").strip()
    base = Path(raw) if raw and os.path.isabs(raw) else Path.home() / ".local" / "state"
    return base / "jarvis"


def status_path() -> Path:
    return state_dir() / "status.json"


def socket_path() -> Path:
    env = os.environ.get("JARVIS_STATE_DIR", "").strip()
    rt = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if not env and rt and os.path.isabs(rt):
        return Path(rt) / "jarvis" / "control.sock"
    return state_dir() / "control.sock"


def acquire_lock() -> int | None:
    """One manager per state folder: an exclusive lock held until the process ends. None when another one holds it."""
    d = state_dir()
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(d / "manager.lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        return None
    except OSError:
        os.close(fd)
        raise
    return fd


def sd_notify(msg: str) -> bool:
    addr = os.environ.get("NOTIFY_SOCKET", "")
    if not addr:
        return False
    if addr.startswith("@"):
        addr = "\0" + addr[1:]
    with contextlib.suppress(OSError), socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as s:
        s.connect(addr)
        s.sendall(msg.encode())
        return True
    return False


def _peer_uid(conn: socket.socket) -> int | None:
    try:
        raw = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i"))
    except OSError:
        return None
    _pid, uid, _gid = struct.unpack("3i", raw)
    return int(uid)


def _clean_names(raw: Any, cat: Catalogue) -> list[str] | None:
    if raw is None:
        return None
    if (
        not isinstance(raw, list)
        or len(raw) > 32
        or not all(isinstance(n, str) and NAME_RE.match(n) for n in raw)
    ):
        raise ValueError("names must be a list of service names")
    for n in raw:
        cat.get(n)
    return list(raw)


def handle(mgr: Any, req: Any) -> dict[str, Any]:
    """One control request. Validates everything; never raises."""
    from personal_assistant.services.catalogue import CatalogueError

    if not isinstance(req, dict) or req.get("op") not in ("status", "up", "down", "restart"):
        return {"ok": False, "error": "unknown request"}
    try:
        names = _clean_names(req.get("names"), mgr.cat)
    except (ValueError, CatalogueError) as e:
        return {"ok": False, "error": str(e)}
    op = req["op"]
    if op == "up":
        done = mgr.want(names)
    elif op == "down":
        done = mgr.down(names)
    elif op == "restart":
        if not names or len(names) != 1:
            return {"ok": False, "error": "restart takes exactly one service name"}
        mgr.restart(names[0])
        done = names
    else:
        done = []
    return {"ok": True, "op": op, "names": done, "services": [s.to_dict() for s in mgr.status()]}


class ControlServer:
    def __init__(self, mgr: Any, path: Path) -> None:
        self.mgr, self.path = mgr, path
        self.sock: socket.socket | None = None
        self._stop = threading.Event()

    def start(self) -> None:
        d = self.path.parent
        d.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(d, 0o700)
        with contextlib.suppress(FileNotFoundError):
            if self.path.is_socket() or self.path.is_symlink():
                self.path.unlink()
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        old = os.umask(0o177)
        try:
            s.bind(str(self.path))
        finally:
            os.umask(old)
        os.chmod(self.path, 0o600)
        s.listen(8)
        s.settimeout(0.5)
        self.sock = s
        threading.Thread(target=self._serve, name="jarvis-control", daemon=True).start()

    def _serve(self) -> None:
        assert self.sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self.sock.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            threading.Thread(target=self._one, args=(conn,), daemon=True).start()

    def _one(self, conn: socket.socket) -> None:
        with conn:
            conn.settimeout(5)
            if _peer_uid(conn) != os.getuid():
                return
            buf = b""
            try:
                while b"\n" not in buf and len(buf) <= MAX_LINE:
                    chunk = conn.recv(1024)
                    if not chunk:
                        break
                    buf += chunk
            except OSError:
                return
            try:
                req = json.loads(buf.split(b"\n", 1)[0] or b"null") if len(buf) <= MAX_LINE else None
            except ValueError:
                req = None
            reply = handle(self.mgr, req)
            with contextlib.suppress(OSError):
                conn.sendall(json.dumps(reply).encode() + b"\n")

    def close(self) -> None:
        self._stop.set()
        if self.sock is not None:
            with contextlib.suppress(OSError):
                self.sock.close()
        with contextlib.suppress(OSError):
            self.path.unlink()


def request(req: dict[str, Any], *, timeout: float = 30.0) -> dict[str, Any] | None:
    """Ask a running daemon. None when no daemon answers."""
    p = socket_path()
    if not p.exists():
        return None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(timeout)
            s.connect(str(p))
            s.sendall(json.dumps(req).encode() + b"\n")
            buf = b""
            while not buf.endswith(b"\n"):
                chunk = s.recv(65536)
                if not chunk:
                    break
                buf += chunk
    except OSError:
        return None
    try:
        data = json.loads(buf)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def build_manager(cat: Catalogue | None = None) -> Any:
    from personal_assistant.services import preflight
    from personal_assistant.services.manager import Manager

    cat = cat or load()

    def blockers(names: list[str]) -> dict[str, list[Any]]:
        return preflight.blocking(preflight.run(cat, names))

    def kill_switch() -> bool:
        if os.environ.get("JARVIS_IGNORE_KILL_SWITCH") == "1":
            return False
        try:
            from personal_assistant.console.supervisor import _kill_switch_default

            return _kill_switch_default()
        except Exception:  # noqa: BLE001 - the console module missing is not a reason to refuse
            return False

    return Manager(cat, state_dir=state_dir(), blockers=blockers, kill_switch=kill_switch)


def run(*, tick: float | None = None, once: bool = False) -> int:
    lock = acquire_lock()  # before the control socket: a second manager would take it over
    if lock is None:
        print("error: another Jarvis manager is already running. Check: pa services status", file=sys.stderr)
        return 1
    try:
        return _run(tick=tick, once=once)
    finally:
        os.close(lock)


def _run(*, tick: float | None, once: bool) -> int:
    interval = tick if tick is not None else float(os.environ.get("JARVIS_TICK", "3") or 3)
    mgr = build_manager()
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    ctl = ControlServer(mgr, socket_path())
    ctl.start()
    login = mgr.want(None)
    ready = False
    t0 = time.monotonic()
    try:
        while not stop.is_set():
            mgr.tick()
            mgr.write_status(status_path(), extra={"ready": ready})
            if not ready and (mgr.settled(login) or time.monotonic() - t0 > 540):
                ready = True
                sd_notify("READY=1\nSTATUS=" + _summary(mgr))
            sd_notify("WATCHDOG=1\nSTATUS=" + _summary(mgr))
            if once:
                break
            stop.wait(interval)
    finally:
        sd_notify("STOPPING=1")
        ctl.close()
        mgr.stop_processes()
        with contextlib.suppress(OSError):
            mgr.write_status(status_path(), extra={"ready": False, "stopped": True})
    return 0


def _summary(mgr: Any) -> str:
    st = mgr.status()
    green = sum(1 for s in st if s.color == "green")
    red = [s.name for s in st if s.color == "red" and s.state != "stopped"]
    return f"{green}/{len(st)} running" + (f"; problems: {', '.join(red)}" if red else "")
