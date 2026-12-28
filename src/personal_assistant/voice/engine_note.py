"""Which speech recogniser the running server loaded, noted in the state folder for `pa status` (another process).

Holds engine names and a process id only: nothing the user said, no paths, no keys."""

from __future__ import annotations

import json
import os
from pathlib import Path

from personal_assistant import paths


def _file() -> Path:
    return paths.state_dir() / "voice-engine.json"


def _started(pid: int) -> str:
    """The process's start time (Linux; "" elsewhere), so a reused pid after a reboot is not taken for the writer."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        return stat.rsplit(")", 1)[1].split()[19]  # field 22; the name in brackets may hold spaces
    except (OSError, IndexError, ValueError):
        return ""


def _save(note: dict[str, str]) -> None:
    """Best effort: a note that cannot be written must never stop voice from starting."""
    pid = os.getpid()
    try:
        _file().parent.mkdir(parents=True, exist_ok=True)
        _file().write_text(json.dumps({**note, "pid": pid, "start": _started(pid)}), encoding="utf-8")
    except OSError:
        pass


def write(stt: str, tts: str) -> None:
    _save({"stt": stt, "tts": tts})


def write_failed() -> None:
    """No engine loaded. A flag only: the error text may hold paths."""
    _save({"failed": "yes"})


def read() -> dict[str, str] | None:
    """The note, only while the process that wrote it is still running."""
    try:
        d = json.loads(_file().read_text(encoding="utf-8"))
        pid = int(d["pid"])
        if pid <= 0:
            return None
        os.kill(pid, 0)
        if d.get("start") and d["start"] != _started(pid):
            return None
        if d.get("failed"):
            return {"failed": "yes"}
        return {"stt": str(d["stt"])[:80], "tts": str(d["tts"])[:80]}
    except (OSError, ValueError, KeyError, TypeError, OverflowError, AttributeError):
        return None
