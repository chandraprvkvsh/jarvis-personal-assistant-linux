# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Free loopback ports for tests, so no test depends on a fixed port number being unused.

Several checkouts run this suite on one machine at the same time (and the user's own install is live), so a fixed port
in a test fails whenever anybody else holds it. Ask here instead:

    free_port               a port the OS says is free (bind to port 0), anywhere in the ephemeral range
    free_port(28450, 28499)   a free port inside a range the code under test insists on (tried in random order)
    free_ports(3, lo, hi)     distinct ports
    free_block(4, lo, hi)     the first of N consecutive free ports (for code that derives ports from one base)
    closed_port(...)          the same as free_port: a port nothing listens on, for "the app is down" tests

A port handed out is claimed (a small file in a per-user temp folder holding this process id) until `release`, the
`free_port` fixture's teardown, or the end of the process, so two test processes do not pick the same port in the gap
between the probe and the listener starting. A claim whose process has died is ignored. The claim is advice between
test processes only: the bind probe is what proves the port is free.

Never handed out, never probed: the user's live ports and the offset install (PROTECTED). `install_live_port_guard`
(called by tests/conftest.py) also refuses any bind or connect to them from the test process.
"""

from __future__ import annotations

import atexit
import contextlib
import os
import random
import socket
import sys
from pathlib import Path
from typing import Any

PROTECTED = frozenset(
    {3000, 5433, 8765, 8766, 8767, 8768, 8770, 8780, 8790, 8888, 11434, 28310, 28888}
    | set(range(28765, 28781))
)
HOST = "127.0.0.1"
_CLAIM_DIR = Path(f"/tmp/pa-test-port-claims-{os.getuid()}")  # noqa: S108 - shared on purpose between checkouts
_mine: set[int] = set()


def _claim_dir() -> Path | None:
    try:
        _CLAIM_DIR.mkdir(mode=0o700, exist_ok=True)
        if _CLAIM_DIR.is_symlink() or _CLAIM_DIR.stat().st_uid != os.getuid():
            return None
        return _CLAIM_DIR
    except OSError:
        return None


def _claimed_by_live_process(path: Path) -> bool:
    try:
        pid = int(path.read_text().strip() or "0")
    except (OSError, ValueError):
        return False
    return pid > 0 and Path(f"/proc/{pid}").exists()


def _claim(port: int) -> bool:
    """True when this process now owns the claim on `port` (or claims cannot be kept at all)."""
    if port in _mine:
        return False
    d = _claim_dir()
    if d is None:
        _mine.add(port)
        return True
    path = d / str(port)
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            if _claimed_by_live_process(path):
                return False
            with contextlib.suppress(OSError):
                path.unlink()  # a dead process's claim
            continue
        except OSError:
            break  # the folder went away or is read-only: carry on without claims
        try:
            with os.fdopen(fd, "w") as f:
                f.write(str(os.getpid()))
        except OSError:  # /tmp over its quota (seen at night): the empty claim goes, carry on without one
            with contextlib.suppress(OSError):
                path.unlink()
            break
        _mine.add(port)
        return True
    else:
        return False
    _mine.add(port)
    return True


def release(*ports: int) -> None:
    """Give claims back (the ports may be handed out again)."""
    for port in ports:
        if port in _mine:
            _mine.discard(port)
            with contextlib.suppress(OSError):
                (_CLAIM_DIR / str(port)).unlink()


@atexit.register
def _release_all() -> None:
    release(*list(_mine))


def is_free(port: int, host: str = HOST) -> bool:
    """True when nothing is bound to `port` on loopback right now. A protected port is never probed (False)."""
    if port in PROTECTED:
        return False
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
        except OSError:
            return False
    return True


def free_port(lo: int | None = None, hi: int | None = None, *, host: str = HOST) -> int:
    """A free loopback port: anywhere (OS-chosen) or inside lo..hi inclusive. Claimed until released."""
    if lo is None or hi is None:
        for _ in range(200):
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind((host, 0))
                port = int(s.getsockname()[1])
            if port not in PROTECTED and _claim(port):
                return port
        raise RuntimeError("the OS handed out no usable free port")
    candidates = [p for p in range(lo, hi + 1) if p not in PROTECTED]
    random.shuffle(candidates)  # noqa: S311 - not security: spreads concurrent test runs over the range
    for port in candidates:
        if port not in _mine and is_free(port, host) and _claim(port):
            return port
    raise RuntimeError(f"no free port in {lo}-{hi}")


def free_ports(n: int, lo: int | None = None, hi: int | None = None) -> list[int]:
    return [free_port(lo, hi) for _ in range(n)]


def free_block(n: int, lo: int, hi: int) -> int:
    """The first port of `n` consecutive free ports inside lo..hi inclusive (all claimed)."""
    starts = list(range(lo, hi - n + 2))
    random.shuffle(starts)  # noqa: S311 - not security
    for start in starts:
        block = range(start, start + n)
        if any(p in PROTECTED or p in _mine for p in block) or not all(is_free(p) for p in block):
            continue
        got: list[int] = []
        for p in block:
            if not _claim(p):
                break
            got.append(p)
        if len(got) == n:
            return start
        release(*got)
    raise RuntimeError(f"no {n} consecutive free ports in {lo}-{hi}")


def free_offset(manifest_ports: list[int], lo: int = 20100, hi: int = 36000) -> int:
    """An offset N in lo..hi such that every manifest port + N is free right now (and none is a protected port):
    for code that shifts a whole set of default ports by one number (PA_CONSOLE_PORT_OFFSET). Nothing is claimed."""
    offsets = list(range(lo, hi + 1))
    random.shuffle(offsets)  # noqa: S311 - not security
    for off in offsets[:400]:
        if all(p + off <= 65535 and is_free(p + off) for p in manifest_ports):
            return off
    raise RuntimeError(f"no offset in {lo}-{hi} frees every port of {sorted(manifest_ports)}")


closed_port = free_port

LIVE_TOUCHES: list[
    str
] = []  # "<event> <host>:<port>" for every refused attempt (tests/conftest.py reports them)
_LOOPBACK = {"127.0.0.1", "::1", "localhost", "0.0.0.0", "", "::"}  # noqa: S104 - matching, not binding


def _live_port_guard(event: str, args: tuple[object, ...]) -> None:
    if event not in ("socket.connect", "socket.bind"):
        return
    try:
        sock: Any = args[0]
        addr = args[1]
        if (
            not isinstance(addr, tuple)
            or len(addr) < 2
            or sock.family not in (socket.AF_INET, socket.AF_INET6)
        ):
            return
        host, port = str(addr[0]), int(addr[1])
    except Exception:  # noqa: BLE001 - a hook must never break unrelated code
        return
    if port not in PROTECTED or (host not in _LOOPBACK and not host.startswith("127.")):
        return
    if os.environ.get("PA_TEST_ALLOW_LIVE_PORTS") == "1":
        return
    where = os.environ.get("PYTEST_CURRENT_TEST", "").split(" ")[0]  # which test, so it can be fixed
    LIVE_TOUCHES.append(f"{event} {host}:{port}" + (f" ({where})" if where else ""))
    if event == "socket.bind":
        raise PermissionError(f"tests never bind the owner's live port {port} (tests/_ports.py)")
    # what the test would see with the live app stopped: the same on every machine, and the live app is left alone
    raise ConnectionRefusedError(
        111, f"tests never connect to the owner's live port {port} (tests/_ports.py)"
    )


def install_live_port_guard() -> None:
    """Refuse, for this whole process, every loopback bind/connect to one of the user's live ports (PROTECTED): a
    test that forgot to point a sibling somewhere else gets "connection refused" instead of reaching the live app.
    Opt out for a deliberate live check with PA_TEST_ALLOW_LIVE_PORTS=1. Child processes are not covered."""
    if not getattr(sys, "_pa_live_port_guard", False):
        sys.addaudithook(_live_port_guard)
        sys._pa_live_port_guard = True  # type: ignore[attr-defined]
