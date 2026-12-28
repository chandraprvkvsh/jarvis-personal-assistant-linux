"""Which `pa` a menu entry, login entry, systemd unit or hotkey runs, and with which folders and ports.

Real-install defects D2 and D4: an isolated install (its own XDG folders and offset ports, run through a
wrapper such as `jpa`) wrote a menu entry, units and GNOME shortcuts that ran the bare venv `pa` with none of that
environment. Started from there, Jarvis used the live install's folders and port 8780 (and would migrate its database).

Rule: whatever starts `pa` later, outside this shell, gets the same isolation this process has.
- PA_LAUNCHER (an absolute path to an executable, e.g. the `jpa` wrapper) wins: it is run instead of `pa`.
- Otherwise the allow-listed isolation variables present in this environment are pinned on the command line
  (`/usr/bin/env K=V ... pa`) or as systemd `Environment=` lines.
Only folder and port variables are ever copied: never a model URL, key or any other secret (LLM_* stay in llm.env,
which the pinned XDG_CONFIG_HOME already selects). A value with a space or shell character is refused, never quoted.
"""

from __future__ import annotations

import os
import re
import shutil
import sys
from collections.abc import Mapping
from pathlib import Path

LAUNCHER_ENV = "PA_LAUNCHER"
ENV_PROGRAM = "/usr/bin/env"
_EXACT = (
    "XDG_DATA_HOME",
    "XDG_CONFIG_HOME",
    "XDG_STATE_HOME",
    "XDG_CACHE_HOME",
    "PA_CONSOLE_PORT_OFFSET",
    "PA_PORT",
)
_PATTERN = re.compile(r"^(PA_PORT_[A-Z0-9_]+|PA_[A-Z0-9]+_DATA)$")
_SAFE_VALUE = re.compile(r"^[A-Za-z0-9_./+=:-]+$")
_PORT = re.compile(r"^[0-9]{1,5}$")


class IsolationError(ValueError):
    pass


def _wanted(name: str) -> bool:
    return name in _EXACT or bool(_PATTERN.match(name))


def pinned_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """The isolation variables to carry, sorted by name. Raises IsolationError on a value that cannot be carried
    safely (better no entry than one that silently points at the live install)."""
    e = os.environ if env is None else env
    out: dict[str, str] = {}
    for k in sorted(e):
        if not _wanted(k):
            continue
        v = e[k].strip()
        if not v:
            continue
        if not _SAFE_VALUE.match(v):
            raise IsolationError(
                f"{k} has a space or special character; move the folder or set {LAUNCHER_ENV}"
            )
        if (k.startswith("XDG_") or k.endswith("_DATA")) and not os.path.isabs(v):
            raise IsolationError(f"{k} must be an absolute path")
        if (k.startswith("PA_PORT") or k == "PA_CONSOLE_PORT_OFFSET") and not _PORT.match(v):
            raise IsolationError(f"{k} must be a number")
        out[k] = v
    return out


def launcher(env: Mapping[str, str] | None = None) -> str | None:
    """PA_LAUNCHER when it names an executable file by absolute path with safe characters, else None."""
    e = os.environ if env is None else env
    raw = (e.get(LAUNCHER_ENV) or "").strip()
    if not raw:
        return None
    if not os.path.isabs(raw) or not _SAFE_VALUE.match(raw):
        raise IsolationError(f"{LAUNCHER_ENV} must be an absolute path without spaces or special characters")
    if not (os.path.isfile(raw) and os.access(raw, os.X_OK)):
        raise IsolationError(f"{LAUNCHER_ENV}={raw} is not an executable file")
    return raw


def pa_program() -> list[str]:
    """The bare program: the `pa` next to this Python (the venv), else `pa` on PATH, else `python -m`."""
    here = Path(sys.executable).parent / "pa"
    if here.is_file() and os.access(here, os.X_OK):
        return [str(here)]
    found = shutil.which("pa")
    if found and os.path.isabs(found):
        return [found]
    return [sys.executable, "-m", "personal_assistant.cli"]


def pa_argv(env: Mapping[str, str] | None = None) -> list[str]:
    """argv prefix that runs this install's `pa` with this install's folders and ports, from anywhere."""
    lw = launcher(env)
    if lw:
        return [lw]
    pinned = pinned_env(env)
    prog = pa_program()
    if not pinned:
        return prog
    return [ENV_PROGRAM, *(f"{k}={v}" for k, v in pinned.items()), *prog]


def systemd_environment(env: Mapping[str, str] | None = None) -> str:
    """`Environment=K=V` lines (newline-joined, no trailing newline) for a unit; '' when nothing is isolated."""
    return "\n".join(f"Environment={k}={v}" for k, v in pinned_env(env).items())


def describe(env: Mapping[str, str] | None = None) -> str:
    lw = launcher(env)
    if lw:
        return f"runs {lw} ({LAUNCHER_ENV})"
    pinned = pinned_env(env)
    if pinned:
        return "pins " + ", ".join(pinned)
    return "default folders and ports (no isolation variables set)"
