"""Where the Jarvis window was: its size and position, kept in one small file beside the browser profile.

the browser does not bring an app window back where it was left (checked with Chrome under Xvfb: the saved
placement is ignored on the next start), so every start opened at the default size. The window's own page reports its
size and position (web/static/js/windowmem.js -> POST /api/v1/console/window), this module keeps the last report in
`<data>/app/window.json` (0600), and `pa app` passes it back as `--window-size` / `--window-position`.

Only four whole numbers are kept. Anything out of range is refused on the way in and ignored on the way out, so a
damaged file can never push the window off the screen or onto a command line as text."""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from typing import Any

from personal_assistant.appshell import desktop

FILE_NAME = "window.json"
MIN_W, MIN_H = 480, 360  # smaller than this is a collapsed or broken report, not a size anyone chose
MAX_SIDE = 16384
MAX_POS = 32767


def path() -> Path:
    return desktop.app_dir() / FILE_NAME


def _int(v: Any) -> int | None:
    if isinstance(v, bool) or not isinstance(v, int | float) or v != v or abs(v) > 1e9:  # noqa: PLR0124 - NaN check
        return None
    return int(v)


def clean(raw: Any) -> dict[str, int] | None:
    """{"w", "h", "x", "y"} as whole numbers inside sane bounds, or None. x/y are optional (Wayland reports none)."""
    if not isinstance(raw, dict):
        return None
    w, h = _int(raw.get("w")), _int(raw.get("h"))
    if w is None or h is None or not (MIN_W <= w <= MAX_SIDE and MIN_H <= h <= MAX_SIDE):
        return None
    out = {"w": w, "h": h}
    x, y = _int(raw.get("x")), _int(raw.get("y"))
    if x is not None and y is not None and 0 <= x <= MAX_POS and 0 <= y <= MAX_POS:
        out.update(x=x, y=y)
    return out


def save(raw: Any) -> dict[str, int] | None:
    """Keep a report (after `clean`). Returns what was kept, or None when the report was refused."""
    geom = clean(raw)
    if geom is None:
        return None
    p = path()
    desktop._private_dir(p.parent)
    desktop._atomic_write(p, json.dumps(geom, sort_keys=True).encode(), 0o600)
    return geom


def load() -> dict[str, int] | None:
    try:
        fd = os.open(path(), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return None
    try:
        raw = json.loads(os.read(fd, 4096))
    except ValueError:
        return None
    finally:
        os.close(fd)
    return clean(raw)


def forget() -> None:
    with contextlib.suppress(FileNotFoundError):
        path().unlink()


def browser_args(geom: dict[str, int] | None = None) -> list[str]:
    """The browser switches for the remembered window; none on a first start (the browser then picks its default)."""
    g = load() if geom is None else clean(geom)
    if g is None:
        return []
    args = [f"--window-size={g['w']},{g['h']}"]
    if "x" in g:
        args.append(f"--window-position={g['x']},{g['y']}")
    return args
