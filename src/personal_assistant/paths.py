"""Filesystem locations.

The assistant's own files use platformdirs. Sibling apps use $XDG_DATA_HOME/<app> (else ~/.local/share/<app>) and
~/.config/<app> on both OSes (their own XDG fallback), so those helpers do not use platformdirs; a per-app
PA_<APP>_DATA override wins (see `sibling_data_dir`).
Everything is a function so tests can monkeypatch HOME / XDG_* at call time.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Mapping
from pathlib import Path

from platformdirs import PlatformDirs

try:
    import pwd
except ImportError:  # pragma: no cover - not on POSIX
    pwd = None  # type: ignore[assignment]

APP_NAME = "personal-assistant"


def _dirs() -> PlatformDirs:
    return PlatformDirs(APP_NAME)


def config_dir() -> Path:
    return Path(_dirs().user_config_dir)


def base_data_dir() -> Path:
    """The assistant's data folder before any console sandbox (the console keeps its own files here)."""
    return Path(_dirs().user_data_dir)


def in_console_sandbox() -> Path | None:
    """XDG_DATA_HOME when this process was started by a console on shifted ports (<console>/sandbox/data), else None."""
    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    return Path(xdg) if xdg and Path(xdg).parts[-3:] == ("console", "sandbox", "data") else None


def console_root() -> Path:
    """The console's own folder: pid records, logs, locks, and the sandbox it hands out. An app the console started on
    shifted ports runs INSIDE that sandbox; for it this is the starting console's folder, not a second one under the
    sandbox (the web app's Console panel could not see what the console had started)."""
    inside = in_console_sandbox()
    return inside.parent.parent if inside is not None else base_data_dir() / "console"


def console_sandbox() -> Path | None:
    """The one sandbox a console run on shifted ports (PA_CONSOLE_PORT_OFFSET > 0, live ports not allowed)
    gives every app it starts (supervisor `_env`). A `pa` command run with the same offset uses it too, so the CLI and
    the console-started server read and write the same database. None when not in offset mode, or when this process
    already runs inside the sandbox (a console child: its XDG_DATA_HOME is the sandbox)."""
    raw = os.environ.get("PA_CONSOLE_PORT_OFFSET", "").strip()
    if (
        not (raw.isascii() and raw.isdigit())
        or int(raw) == 0
        or os.environ.get("PA_CONSOLE_ALLOW_LIVE_PORTS") == "1"
    ):
        return None
    if in_console_sandbox() is not None:
        return None
    try:
        from personal_assistant.console.registry import allow_live_ports_configured

        if allow_live_ports_configured():
            return None
    except Exception:  # an unreadable config: the console refuses to start anyway; stay in the sandbox
        pass
    return base_data_dir() / "console" / "sandbox"


def data_dir() -> Path:
    sb = console_sandbox()
    return sb / "data" / APP_NAME if sb is not None else base_data_dir()


def state_dir() -> Path:
    return Path(_dirs().user_state_dir)


def cache_dir() -> Path:
    return Path(_dirs().user_cache_dir)


def log_dir() -> Path:
    return Path(_dirs().user_log_dir)


def models_dir() -> Path:
    return cache_dir() / "models"


def db_path() -> Path:
    return data_dir() / "assistant.db"


def user_config_home(home: Path | None = None, env: Mapping[str, str] | None = None) -> Path:
    """The user's config root: $XDG_CONFIG_HOME when it is an absolute path, else ~/.config (the XDG Base Directory
       rule; systemd --user reads its units from here too). With an explicit `home` the caller chose the root, so the
       environment is not consulted. Every writer under "~/.config" goes through this (a hard-coded
    ~/.config made an isolated install overwrite the user's live llm.env)."""
    if home is not None:
        return home / ".config"
    e = os.environ if env is None else env
    xdg = (e.get("XDG_CONFIG_HOME") or os.environ.get("XDG_CONFIG_HOME") or "").strip()
    return Path(xdg) if xdg and Path(xdg).is_absolute() else Path.home() / ".config"


def sibling_config_dir() -> Path:
    """$XDG_CONFIG_HOME/personal-assistant when that is an absolute path (same rule as the data helpers), else
    ~/.config/personal-assistant on both OSes (sibling convention). it used to ignore XDG_CONFIG_HOME, so a
    sandbox with its own XDG_CONFIG_HOME still read and wrote the user's real llm.env."""
    return user_config_home() / APP_NAME


# per-app override of a sibling's data folder. The product names come first; PA_<FOLDER>_DATA also works.
SIBLING_DATA_ENV = {
    "momentum": "PA_PLANNER_DATA",
    "vitalis": "PA_VITALIS_DATA",
    "business-hub": "PA_WORK_DATA",
    "focus-shield": "PA_FOCUS_DATA",
    "project-wellbeing": "PA_WELLBEING_DATA",
}
_NOTICED: set[str] = set()
log = logging.getLogger(__name__)


def sibling_data_env(app: str) -> list[str]:
    generic = "PA_" + re.sub(r"[^A-Z0-9]+", "_", app.upper()).strip("_") + "_DATA"
    named = SIBLING_DATA_ENV.get(app)
    return [n for n in (named, generic) if n]


SIBLING_DATA_ROOT_ENV = "PA_SIBLING_DATA_ROOT"  # absolute folder holding <app>/ for every sibling
ALLOW_LIVE_SIBLINGS_ENV = (
    "PA_SANDBOX_ALLOW_LIVE_SIBLINGS"  # "1": a sandboxed process may still call the live apps
)


def sibling_data_dir(app: str) -> Path:
    """<app>'s data folder, resolved at call time: PA_<APP>_DATA (absolute), else PA_SIBLING_DATA_ROOT/<app> (absolute),
    else the console sandbox, else $XDG_DATA_HOME/<app> (absolute), else $HOME/.local/share/<app> (the siblings' own XDG
    fallback, on both OSes). A sandbox that moves XDG_DATA_HOME or HOME therefore never reads the user's real sibling
    databases; `sibling_sandboxed` closes the other way in, the live apps' loopback ports."""
    out: Path | None = None
    for name in sibling_data_env(app):
        raw = os.environ.get(name, "").strip()
        if raw and Path(raw).is_absolute():
            out = Path(raw)
            break
    if out is None:
        root = os.environ.get(SIBLING_DATA_ROOT_ENV, "").strip()
        if root and Path(root).is_absolute():
            out = Path(root) / app  # one switch for every sibling: a sandbox names its own root
    if out is None and (sb := console_sandbox()) is not None:
        out = sb / "data" / app  # the sibling the console started on shifted ports
    if out is None:
        xdg = os.environ.get("XDG_DATA_HOME", "").strip()
        out = Path(xdg) / app if xdg and Path(xdg).is_absolute() else Path.home() / ".local" / "share" / app
    _notice_real_home(app, out)
    return out


def sibling_sandboxed(app: str) -> bool:
    """True when this process keeps <app>'s data outside the account's real home (HOME, XDG_DATA_HOME,
    PA_SIBLING_DATA_ROOT or PA_<APP>_DATA moved it): a sandbox. The user's live <app> on its default loopback port then
    is NOT this process's sibling, and the adapters refuse to call it (adapters/base.py `live_port_refused`).
    False when the real home cannot be found (no password entry: a container), so nothing changes there."""
    try:
        real = _real_home()
        return not _under(sibling_data_dir(app), real)
    except Exception:  # noqa: BLE001 - never raises; an unknown home is not a sandbox
        return False


def _real_home() -> Path:
    """The account's home from the password database (not $HOME, which a sandbox may move)."""
    return Path(pwd.getpwuid(os.getuid()).pw_dir) if pwd is not None else Path.home()


def _in_tests() -> bool:
    return "PYTEST_CURRENT_TEST" in os.environ


def _under(p: Path, root: Path) -> bool:
    try:
        return p.resolve().is_relative_to(root.resolve())
    except (OSError, RuntimeError):
        return False


def _notice_real_home(app: str, path: Path) -> None:
    """One loud line per app when a sandboxed process (its own data, state or config moved out of the real home) is
    about to use a sibling path inside the real home. Never in tests; never raises."""
    if app in _NOTICED or _in_tests():
        return
    try:
        real = _real_home()
        if not _under(path, real):
            return
        own = (data_dir(), state_dir(), config_dir())
        if all(_under(d, real) for d in own) and _under(Path.home(), real):
            return  # a normal install: everything lives in the user's home
    except Exception:
        return
    _NOTICED.add(app)
    log.warning(
        "sibling data for %s is read from the real home (%s) although this process is sandboxed; set %s or "
        "XDG_DATA_HOME to keep it out",
        app, path, sibling_data_env(app)[0],
    )  # fmt: skip


def llm_env_candidates() -> list[Path]:
    """The only llm.env paths the loader may open, in order."""
    out = [sibling_config_dir() / "llm.env", config_dir() / "llm.env"]
    seen: list[Path] = []
    for p in out:
        if p not in seen:
            seen.append(p)
    return seen
