"""Read-only inventory: user units, menu entries, launchers, login entries, ports and data folders.

Nothing is written and no changing systemctl verb is sent. From a unit file only two facts are kept: the
ExecStart line and a port (from `--port N`, or a `PA_PORT=` line in the unit, a drop-in or an EnvironmentFile). Other
Environment values are never read into the result, so the inventory can be pasted into a pull request.
"""

from __future__ import annotations

import re
import socket
from collections.abc import Callable
from pathlib import Path

from personal_assistant.switchover.model import (
    JARVIS_AUTOSTART,
    JARVIS_BIN,
    JARVIS_DESKTOP,
    JARVIS_LIKE,
    JARVIS_UNIT,
    MANAGED_KEY,
    RETIRE_BIN,
    RETIRE_DESKTOP,
    RETIRE_UNITS,
    FileInfo,
    Inventory,
    Root,
    UnitInfo,
    is_never,
)
from personal_assistant.switchover.systemctl import Systemctl

Probe = Callable[[int], bool]
KNOWN_NEVER_UNITS = ("ydotool.service",)
_PORT_ARG = re.compile(r"--port[= ](\d{2,5})\b")
_PA_PORT = re.compile(r"^(?:Environment=)?\"?PA_PORT=(\d{2,5})\"?\s*$", re.MULTILINE)
_MAX = 64 * 1024


def tcp_probe(port: int) -> bool:
    """Is something accepting connections on 127.0.0.1:port? One connect, nothing sent."""
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def _read(p: Path) -> str:
    try:
        if not p.is_file():
            return ""
        with p.open("r", encoding="utf-8", errors="replace") as f:
            return f.read(_MAX)
    except OSError:
        return ""


def _key(text: str, key: str) -> list[str]:
    return [ln.split("=", 1)[1].strip() for ln in text.splitlines() if ln.startswith(key + "=")]


def _unit_port(root: Root, texts: list[str], exec_start: str) -> int | None:
    m = _PORT_ARG.search(exec_start)
    if m:
        return int(m.group(1))
    for t in texts:
        m = _PA_PORT.search(t)
        if m:
            return int(m.group(1))
    for t in texts:
        for ef in _key(t, "EnvironmentFile"):
            path = ef.lstrip("-").replace("%h", str(root.home))
            m = _PA_PORT.search(_read(Path(path))) if path.startswith("/") else None
            if m:
                return int(m.group(1))
    return None


def _unit(root: Root, sc: Systemctl, probe: Probe, name: str, role: str) -> UnitInfo:
    f = root.units / name
    text = _read(f)
    dropdir = root.units / f"{name}.d"
    drops = sorted(p for p in dropdir.glob("*.conf")) if dropdir.is_dir() else []
    texts = [text] + [_read(p) for p in drops]
    exec_start = (_key(text, "ExecStart") or [""])[0]
    enabled, active = sc.query("is-enabled", name), sc.query("is-active", name)
    old = RETIRE_UNITS.get(name)
    # a voice daemon listens on the microphone, not on a port (its PA_PORT only says which assistant it talks to)
    port = None if old is not None and old.microphone else _unit_port(root, texts, exec_start)
    if port is None and old is not None and (text or enabled not in ("not-found", "unknown")):
        port = old.default_port
    info = UnitInfo(
        name=name, role=role, installed=bool(text) or enabled not in ("not-found", "unknown"),
        enabled=enabled, active=active, exec_start=exec_start if role != "other" else "", port=port,
        data_dir=old.data_dir if old else None, dropins=[p.name for p in drops],
    )  # fmt: skip
    if port is not None and role != "other":
        info.listening = probe(port)
    if info.data_dir:
        info.data_exists = (root.data / info.data_dir).is_dir()
    return info


def _unit_role(name: str, text: str) -> str:
    exec_start = (_key(text, "ExecStart") or [""])[0]
    if is_never(name, exec_start):
        return "never"
    return "unlisted" if JARVIS_LIKE.search(name) or JARVIS_LIKE.search(exec_start) else "other"


def _file_role(kind: str, name: str, exec_line: str) -> str:
    if is_never(name, exec_line):
        return "never"
    if kind == "bin":
        if name in RETIRE_BIN:
            return "old"
        if name == JARVIS_BIN:
            return "jarvis"
        return "unlisted" if JARVIS_LIKE.search(name) else "other"
    if name in RETIRE_DESKTOP:
        return "old"
    if (kind == "desktop" and name == JARVIS_DESKTOP) or (kind == "autostart" and name == JARVIS_AUTOSTART):
        return "jarvis"
    return "unlisted" if JARVIS_LIKE.search(name) or JARVIS_LIKE.search(exec_line) else "other"


def _files(root: Root) -> list[FileInfo]:
    out: list[FileInfo] = []
    for kind, d in root.entry_dirs().items():
        if not d.is_dir():
            continue
        for p in sorted(d.iterdir()):
            if kind != "bin" and p.suffix != ".desktop":
                continue
            if p.is_dir() and not p.is_symlink():
                continue
            text = "" if kind == "bin" else _read(p)
            exec_line = (_key(text, "Exec") or [""])[0]
            role = _file_role(kind, p.name, exec_line)
            out.append(FileInfo(kind=kind, name=p.name, path=str(p), role=role,
                                exec=exec_line if role != "other" else "", symlink=p.is_symlink(),
                                managed=bool(_key(text, MANAGED_KEY))))  # fmt: skip
    return out


def take(
    root: Root, sc: Systemctl, probe: Probe, *, new_port: int | None, data_dirs: tuple[str, ...] = ()
) -> Inventory:
    names: dict[str, str] = {n: "old" for n in RETIRE_UNITS}
    names[JARVIS_UNIT] = "jarvis"
    for n in KNOWN_NEVER_UNITS:
        names[n] = "never"
    if root.units.is_dir():
        for p in sorted(root.units.glob("*.service")):
            if p.name not in names:
                names[p.name] = _unit_role(p.name, _read(p))
    units = [_unit(root, sc, probe, n, role) for n, role in names.items()]
    dirs = sorted({u.data_dir for u in RETIRE_UNITS.values() if u.data_dir} | set(data_dirs))
    known = [u for u in units if u.role in ("old", "jarvis", "never")]
    return Inventory(
        units=units,
        files=_files(root),
        data_dirs={d: (root.data / d).is_dir() for d in dirs},
        new_port=new_port,
        new_port_listening=probe(new_port) if new_port is not None else None,
        systemctl_ok=any(u.enabled != "unknown" for u in known),
    )
