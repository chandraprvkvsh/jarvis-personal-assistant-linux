"""The voice daemon's status channel for the console: $XDG_RUNTIME_DIR/personal-assistant/voice-status.json.

The daemon writes it atomically (temp file + rename, 0600, folder 0700) on every phase change and every few seconds;
the web app reads it through `app.state.voice_status`. Only the six documented
keys are written and read back: no transcript, reason text or device name. A file that is a symlink, not ours, readable
by others, too big or malformed is ignored; one not refreshed for STALE_S means the daemon is gone ("off").
"""

from __future__ import annotations

import contextlib
import json
import os
import stat
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from personal_assistant.voice.native.control import prepare_dir, socket_path

NAME = "voice-status.json"
KEYS = ("state", "since", "muted", "mode", "headphones", "conversation")  # conversation:
STALE_S = 10.0  # the daemon refreshes every HEARTBEAT_S
HEARTBEAT_S = 3.0
MAX_BYTES = 1024


def status_path() -> Path:
    return socket_path().parent / NAME


def _clean(snap: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k in ("state", "mode", "conversation"):
        if isinstance(snap.get(k), str):
            out[k] = snap[k][:30]
    if isinstance(snap.get("since"), int | float) and not isinstance(snap.get("since"), bool):
        out["since"] = int(snap["since"])
    for k in ("muted", "headphones"):
        if isinstance(snap.get(k), bool):
            out[k] = snap[k]
    return out


def write_status(snap: dict[str, Any], path: Path | None = None, now: float | None = None) -> None:
    p = path or status_path()
    prepare_dir(p)
    body = json.dumps({**_clean(snap), "updated": int(time.time() if now is None else now)}).encode()
    fd, tmp = tempfile.mkstemp(prefix=".voice-status.", dir=p.parent)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, body)
        os.close(fd)
        fd = -1
        os.replace(tmp, p)
    except BaseException:
        if fd >= 0:
            os.close(fd)
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def voice_status(path: Path | None = None, now: Callable[[], float] = time.time) -> dict[str, Any] | None:
    """{state, since, muted, mode, headphones}, {"state": "off", ...} when stale, or None when there is no usable file."""
    p = path or status_path()
    try:
        fd = os.open(
            p, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
        )  # FIFO-safe
    except OSError:
        return None  # missing, or a symlink (O_NOFOLLOW)
    try:
        st = os.fstat(fd)
        if (
            not stat.S_ISREG(st.st_mode)
            or st.st_uid != os.getuid()
            or st.st_mode & 0o077
            or st.st_size > MAX_BYTES
        ):
            return None
        raw = json.loads(os.read(fd, MAX_BYTES + 1))
    except (OSError, ValueError):
        return None
    finally:
        os.close(fd)
    if not isinstance(raw, dict):
        return None
    snap = _clean(raw)
    updated = raw.get("updated")
    if "state" not in snap or not isinstance(updated, int):
        return None
    if now() - updated > STALE_S:
        snap = {"state": "off", "since": updated, "muted": False}
    return {k: snap[k] for k in KEYS if k in snap}


def register(app: Any, path: Path | None = None) -> None:
    """Make the console overview show the voice state (the web app reads; it never controls voice through this)."""
    app.state.voice_status = lambda: voice_status(path)
