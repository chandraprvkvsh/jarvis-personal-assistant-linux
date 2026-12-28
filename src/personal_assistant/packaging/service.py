"""Render and install the systemd user unit and the launchd agent.

Preview is the default; nothing is written or run without `--write` / `--enable`. External commands run
as fixed argument lists through an injectable runner, so tests never touch a real service manager.
"""

from __future__ import annotations

import os
import plistlib
import string
import subprocess
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from personal_assistant import isolation, paths

UNIT_NAME = "personal-assistant.service"
PLIST_LABEL = "local.personal-assistant"
Runner = Callable[[Sequence[str]], int]


class ServiceError(RuntimeError):
    pass


@dataclass(frozen=True)
class ServicePlan:
    platform: str  # linux | darwin
    target: Path
    content: str
    enable_commands: tuple[tuple[str, ...], ...]


def _template(name: str) -> string.Template:
    return string.Template(
        resources.files("personal_assistant.packaging").joinpath("templates", name).read_text("utf-8")
    )


def _running_pa() -> str | None:
    """Absolute path of the `pa` next to the running interpreter (a checkout's venv), if it exists."""
    cand = Path(sys.executable).parent / "pa"
    return str(cand) if cand.is_file() and os.access(cand, os.X_OK) else None


def default_exec_start(platform: str, home: Path) -> str:
    """The installer's venv `pa`; when that does not exist (checkout install), the running venv's `pa`."""
    if platform == "linux":
        installed = home / ".local" / "share" / "personal-assistant" / "venv" / "bin" / "pa"
        tmpl = "%h/.local/share/personal-assistant/venv/bin/pa"  # systemd expands %h
    else:
        installed = home / "Library" / "Application Support" / "personal-assistant" / "venv" / "bin" / "pa"
        tmpl = str(installed)
    if not installed.exists():
        running = _running_pa()
        if running:
            return running
    return tmpl


def _check_path(p: str) -> str:
    if not p or any(c in p for c in "\n\r\0") or (p != p.strip()):
        raise ServiceError("unsafe path for the service file")
    return p


def unit_environment() -> str:
    """This install's folder/port variables as Environment= lines (a unit enabled from an isolated install
    must never run against the live install's data or ports)."""
    try:
        return (
            isolation.systemd_environment() or "# no isolation variables were set when this unit was written"
        )
    except isolation.IsolationError as e:
        raise ServiceError(str(e)) from None


def default_launcher() -> str | None:
    try:
        return isolation.launcher()
    except isolation.IsolationError as e:
        raise ServiceError(str(e)) from None


def render_systemd(exec_start: str) -> str:
    p = _check_path(exec_start)
    if " " in p:
        raise ServiceError("the pa path must not contain spaces for the systemd unit")
    return _template("personal-assistant.service.tmpl").substitute(
        exec_start=p, environment=unit_environment()
    )


def render_plist(exec_start: str, log_dir: str) -> str:
    return _template("local.personal-assistant.plist.tmpl").substitute(
        exec_start=escape(_check_path(exec_start)), log_dir=escape(_check_path(log_dir))
    )


def make_plan(
    platform: str | None = None,
    home: Path | None = None,
    exec_start: str | None = None,
    uid: int | None = None,
) -> ServicePlan:
    plat = platform or ("darwin" if sys.platform == "darwin" else "linux")
    h = home or Path.home()
    exe = exec_start if exec_start is not None else (default_launcher() or default_exec_start(plat, h))
    if plat == "linux":
        target = paths.user_config_home(home) / "systemd" / "user" / UNIT_NAME
        cmds = (
            ("systemctl", "--user", "daemon-reload"),
            ("systemctl", "--user", "enable", "--now", "personal-assistant"),
        )
        return ServicePlan("linux", target, render_systemd(exe), cmds)
    if plat == "darwin":
        target = h / "Library" / "LaunchAgents" / f"{PLIST_LABEL}.plist"
        logs = str(h / "Library" / "Logs" / "personal-assistant")
        u = os.getuid() if uid is None else uid
        return ServicePlan(
            "darwin", target, render_plist(exe, logs), (("launchctl", "bootstrap", f"gui/{u}", str(target)),)
        )
    raise ServiceError(f"unsupported platform {plat!r}")


def validate(plan: ServicePlan) -> None:
    """Parse what we are about to write (plist via plistlib; unit sections checked)."""
    if plan.platform == "darwin":
        data: Any = plistlib.loads(plan.content.encode())
        if data["Label"] != PLIST_LABEL or data["ProgramArguments"][1] != "serve":
            raise ServiceError("rendered plist is wrong")
    elif "[Service]" not in plan.content or "ExecStart=" not in plan.content:
        raise ServiceError("rendered unit is wrong")


def _default_runner(argv: Sequence[str]) -> int:
    return subprocess.run(list(argv), check=False, timeout=60).returncode  # noqa: S603


def install(plan: ServicePlan, *, write: bool, enable: bool, runner: Runner = _default_runner) -> list[str]:
    """Returns the lines to show. With neither flag it only previews."""
    validate(plan)
    out = [f"target: {plan.target}", "--- content ---", plan.content.rstrip(), "--- end ---"]
    if enable and not write:
        raise ServiceError("--enable needs --write (the file must exist first)")
    if not write:
        out.append("preview only; nothing written. Use --write to create the file, --enable to start it.")
        for c in plan.enable_commands:
            out.append("would run on --enable: " + " ".join(c))
        return out
    if plan.target.is_symlink():
        raise ServiceError(f"refusing to write through a symlink: {plan.target}")
    plan.target.parent.mkdir(parents=True, exist_ok=True)
    tmp = plan.target.with_suffix(plan.target.suffix + ".tmp")
    tmp.write_text(plan.content, encoding="utf-8")
    os.chmod(tmp, 0o644)
    os.replace(tmp, plan.target)
    out.append(f"wrote {plan.target}")
    if plan.platform == "darwin":
        paths.log_dir().mkdir(parents=True, exist_ok=True)
    if enable:
        if plan.platform == "darwin" and plan.enable_commands:
            # re-running --enable must not fail because the agent is already loaded: unload it first, ignore the result
            argv = plan.enable_commands[0]
            if argv[:2] == ("launchctl", "bootstrap") and len(argv) >= 3:
                out.append(
                    f"ran: launchctl bootout {argv[2]}/{PLIST_LABEL} -> {runner(('launchctl', 'bootout', f'{argv[2]}/{PLIST_LABEL}'))} (ignored)"
                )
        for c in plan.enable_commands:
            rc = runner(c)
            out.append(f"ran: {' '.join(c)} -> {rc}")
            if rc != 0:
                raise ServiceError(f"command failed ({rc}): {' '.join(c)}")
    return out
