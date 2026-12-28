"""Other audio clients, read from `pw-dump` (pactl is absent on the author's machine).

`pw-dump` lists every node; a stream's owner is joined through its `client.id` to the Client object, which carries the
process id and binary. The command line of that process (via /proc) tells Vocalinux, whose PipeWire name is the
generic "PipeWire ALSA [python3.12]", from other Python programs.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from personal_assistant.coexist.runner import Runner, default_runner

OUR_MARKERS = ("personal_assistant", "personal-assistant", "/bin/pa ", " pa voice", "pa-voice")


@dataclass(frozen=True)
class Stream:
    node_id: int
    direction: str  # capture | playback
    state: str  # running | idle | suspended | ...
    app: str
    binary: str
    node_name: str
    pid: int | None
    cmdline: str

    @property
    def haystack(self) -> str:
        return " ".join((self.app, self.binary, self.node_name, self.cmdline)).lower()

    @property
    def running(self) -> bool:
        return self.state == "running"


def _cmdline(proc: Path, pid: int | None) -> str:
    if pid is None:
        return ""
    try:
        raw = (proc / str(pid) / "cmdline").read_bytes()
    except OSError:
        return ""
    return raw.decode(errors="replace").replace("\0", " ").strip()[:400]


def parse_streams(dump: Any, proc_root: Path | str = "/proc") -> list[Stream]:
    proc = Path(proc_root)
    clients: dict[int, dict[str, Any]] = {}
    for o in dump if isinstance(dump, list) else []:
        if o.get("type") == "PipeWire:Interface:Client":
            clients[o["id"]] = (o.get("info") or {}).get("props") or {}
    out: list[Stream] = []
    for o in dump if isinstance(dump, list) else []:
        info = o.get("info") or {}
        p = info.get("props") or {}
        cls = str(p.get("media.class") or "")
        if o.get("type") != "PipeWire:Interface:Node" or not cls.startswith("Stream/"):
            continue
        if cls.endswith("/Internal"):
            continue
        direction = (
            "capture"
            if cls.startswith("Stream/Input")
            else "playback"
            if cls.startswith("Stream/Output")
            else ""
        )
        if not direction:
            continue
        cid = p.get("client.id")
        cp = clients.get(cid, {}) if isinstance(cid, int) else {}
        pid = p.get("application.process.id", cp.get("application.process.id"))
        pid = pid if isinstance(pid, int) else None
        out.append(
            Stream(
                node_id=int(o.get("id", -1)),
                direction=direction,
                state=str(info.get("state") or ""),
                app=str(p.get("application.name") or cp.get("application.name") or ""),
                binary=str(p.get("application.process.binary") or cp.get("application.process.binary") or ""),
                node_name=str(p.get("node.name") or ""),
                pid=pid,
                cmdline=_cmdline(proc, pid),
            )
        )
    return out


def snapshot(run: Runner = default_runner, proc_root: Path | str = "/proc") -> list[Stream] | None:
    """All stream nodes, or None when `pw-dump` is unavailable or unreadable (unknown, never "none")."""
    rc, out = run(["pw-dump"])
    if rc != 0:
        return None
    try:
        return parse_streams(json.loads(out), proc_root)
    except (ValueError, KeyError, TypeError):
        return None


def is_ours(s: Stream, own_pid: int | None = None) -> bool:
    if s.pid is not None and s.pid == (os.getpid() if own_pid is None else own_pid):
        return True
    text = f" {s.cmdline} ".lower()
    return any(m in text for m in OUR_MARKERS)


def matching(
    streams: Iterable[Stream], patterns: Iterable[str], own_pid: int | None = None
) -> list[tuple[str, Stream]]:
    """(pattern, stream) pairs for other processes' streams whose haystack contains a pattern."""
    pats = [p.lower() for p in patterns if p]
    hits = []
    for s in streams:
        if is_ours(s, own_pid):
            continue
        for p in pats:
            if p in s.haystack:
                hits.append((p, s))
                break
    return hits
