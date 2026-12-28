"""Process and socket facts without psutil: /proc on Linux, `ps` / `lsof` (argv, no shell) elsewhere."""

from __future__ import annotations

import hashlib
import ipaddress
import os
import subprocess
from pathlib import Path

PROC = Path("/proc")


def have_proc() -> bool:
    return (PROC / "net" / "tcp").exists()


def cmdline(pid: int) -> bytes | None:
    """The exact command line of a live process, or None when it is gone or unreadable."""
    if have_proc():
        try:
            raw = (PROC / str(pid) / "cmdline").read_bytes()
        except OSError:
            return None
        return raw or None
    out = _run(["ps", "-p", str(pid), "-o", "args="])
    return out.strip().encode() if out and out.strip() else None


def start_ticks(pid: int) -> str | None:
    """A value that changes when a pid is recycled: field 22 of /proc/<pid>/stat, or `ps` lstart."""
    if have_proc():
        try:
            stat = (PROC / str(pid) / "stat").read_text()
        except OSError:
            return None
        fields = stat.rsplit(")", 1)[
            -1
        ].split()  # after the comm field, which may hold spaces and parentheses
        return fields[19] if len(fields) > 19 else None
    out = _run(["ps", "-p", str(pid), "-o", "lstart="])
    return out.strip() or None if out else None


def is_zombie(pid: int) -> bool:
    if not have_proc():
        return False
    try:
        stat = (PROC / str(pid) / "stat").read_text()
    except OSError:
        return False
    return stat.rsplit(")", 1)[-1].split()[:1] == ["Z"]


def pid_alive(pid: int) -> bool:
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 1 or pid > 4194304:
        return False
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, OverflowError, ValueError):
        return False
    except PermissionError:
        return True
    return not is_zombie(pid)


def group_pids(pgid: int) -> list[int]:
    """Live (non-zombie) processes whose process group is `pgid`. A group id stays reserved while any member lives,
    so a recycled pid cannot be mistaken for a group we created."""
    if pgid <= 1:
        return []
    out: list[int] = []
    if have_proc():
        for entry in PROC.iterdir():
            if not entry.name.isdigit():
                continue
            try:
                stat = (entry / "stat").read_text()
            except OSError:
                continue
            f = stat.rsplit(")", 1)[-1].split()
            if len(f) > 2 and f[0] != "Z" and f[2] == str(pgid):
                out.append(int(entry.name))
        return out
    text = _run(["ps", "-A", "-o", "pid=,pgid=,stat="])
    for line in (text or "").splitlines():
        f = line.split()
        if len(f) >= 3 and f[1] == str(pgid) and not f[2].startswith("Z"):
            with_int = f[0]
            if with_int.isdigit():
                out.append(int(with_int))
    return out


def group_listening(pgid: int, port: int) -> bool | None:
    """True when a live member of the group holds a TCP listener on `port`; None when that cannot be told."""
    if not have_proc():
        return None
    inodes: set[str] = set()
    for name in ("tcp", "tcp6"):
        try:
            lines = (PROC / "net" / name).read_text().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            f = line.split()
            if len(f) > 9 and f[3] == "0A":
                try:
                    if int(f[1].rpartition(":")[2], 16) == port:
                        inodes.add(f[9])
                except ValueError:
                    continue
    if not inodes:
        return False
    for pid in group_pids(pgid):
        try:
            for fd in (PROC / str(pid) / "fd").iterdir():
                try:
                    link = os.readlink(fd)
                except OSError:
                    continue
                if link.startswith("socket:[") and link[8:-1] in inodes:
                    return True
        except OSError:
            continue
    return False


def stat_ids(pid: int) -> tuple[int, int] | None:
    """(process group id, session id) of a live process from /proc, or None (also without /proc)."""
    if not have_proc() or not isinstance(pid, int) or isinstance(pid, bool) or not 1 <= pid <= 4194304:
        return None
    try:
        f = (PROC / str(pid) / "stat").read_text().rsplit(")", 1)[-1].split()
        return int(f[2]), int(f[3])
    except (OSError, ValueError, IndexError):
        return None


def parent_pid(pid: int) -> int | None:
    """The parent pid of a live process from /proc, or None."""
    if not have_proc() or not isinstance(pid, int) or isinstance(pid, bool) or not 1 <= pid <= 4194304:
        return None
    try:
        return int((PROC / str(pid) / "stat").read_text().rsplit(")", 1)[-1].split()[1])
    except (OSError, ValueError, IndexError):
        return None


def descends_from(pid: int, ancestor: int, ancestor_ticks: str | None) -> bool:
    """True when `ancestor` (still the very process that started at `ancestor_ticks`) is on `pid`'s parent chain.
    A process that was re-parented (its parent exited) has lost the chain: False."""
    if ancestor_ticks is None or ancestor <= 1 or start_ticks(ancestor) != ancestor_ticks:
        return False
    cur = pid
    for _ in range(64):
        cur = parent_pid(cur) or 0
        if cur <= 1:
            return False
        if cur == ancestor:
            return start_ticks(ancestor) == ancestor_ticks
    return False


def listener_pids(port: int) -> set[int] | None:
    """Pids (of processes we may inspect) holding a TCP listener on `port`; None when that cannot be told."""
    if not have_proc():
        return None
    inodes: set[str] = set()
    for name in ("tcp", "tcp6"):
        try:
            lines = (PROC / "net" / name).read_text().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            f = line.split()
            if len(f) > 9 and f[3] == "0A":
                try:
                    if int(f[1].rpartition(":")[2], 16) == port:
                        inodes.add(f[9])
                except ValueError:
                    continue
    out: set[int] = set()
    if not inodes:
        return out
    for entry in PROC.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            for fd in (entry / "fd").iterdir():
                try:
                    link = os.readlink(fd)
                except OSError:
                    continue
                if link.startswith("socket:[") and link[8:-1] in inodes:
                    out.add(int(entry.name))
        except OSError:
            continue
    return out


def owned_by_me(pid: int) -> bool:
    try:
        return (PROC / str(pid)).stat().st_uid == os.getuid()
    except OSError:
        return False


def hash_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _run(argv: list[str]) -> str | None:
    try:
        r = subprocess.run(
            argv, capture_output=True, text=True, timeout=3, check=False, stdin=subprocess.DEVNULL
        )  # noqa: S603
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


def _hex_ip(h: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    chunks = [bytes.fromhex(h[i : i + 8])[::-1] for i in range(0, len(h), 8)]
    raw = b"".join(chunks)
    return ipaddress.IPv4Address(raw) if len(raw) == 4 else ipaddress.IPv6Address(raw)


def _is_loopback(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped.is_loopback
    return ip.is_loopback


def listeners(port: int) -> list[tuple[str, bool]] | None:
    """Every TCP listener on `port` as (address, is_loopback). [] when nothing listens; None when it cannot be told."""
    if have_proc():
        out: list[tuple[str, bool]] = []
        for name in ("tcp", "tcp6"):
            try:
                lines = (PROC / "net" / name).read_text().splitlines()[1:]
            except OSError:
                continue
            for line in lines:
                f = line.split()
                if len(f) < 4 or f[3] != "0A":
                    continue
                addr, _, p = f[1].partition(":")
                try:
                    if int(p, 16) != port:
                        continue
                    ip = _hex_ip(addr)
                except ValueError:
                    continue
                out.append((str(ip), _is_loopback(ip)))
        return out
    text = _run(["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-Fn"])
    if text is None:
        return [] if _run(["lsof", "-v"]) is not None else None  # lsof ran and found nothing, or is missing
    found: list[tuple[str, bool]] = []
    for line in text.splitlines():
        if line.startswith("n"):
            host = line[1:].rsplit(":", 1)[0].strip("[]")
            found.append((host, host in ("127.0.0.1", "::1", "localhost")))
    return found
