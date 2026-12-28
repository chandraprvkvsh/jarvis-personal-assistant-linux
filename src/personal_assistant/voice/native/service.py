"""Render and install the voice daemon's systemd user unit / launchd agent (`pa voice install-service`).

Preview is the default (`--dry-run` says so explicitly); nothing is written without --write, and the unit is NEVER
enabled or started by this command: it prints the exact command instead. The unit is
`jarvis-console-voice.service` (the README's name; the old `personal-assistant-voice.service` is reported, never
touched), its ExecStart is the `pa` of the venv running this command, and the target honours HOME / XDG_CONFIG_HOME.
"""

from __future__ import annotations

import os
import plistlib
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from personal_assistant import paths
from personal_assistant.packaging import service as base

UNIT_NAME = "jarvis-console-voice.service"
OLD_UNIT_NAME = "personal-assistant-voice.service"
ENABLE_HINT = f"systemctl --user daemon-reload && systemctl --user enable --now {UNIT_NAME}"
PLIST_LABEL = "local.personal-assistant.voice"
Runner = Callable[[Sequence[str]], int]


def render_systemd(exec_start: str) -> str:
    p = base._check_path(exec_start)
    if " " in p:
        raise base.ServiceError("the pa path must not contain spaces for the systemd unit")
    return base._template("personal-assistant-voice.service.tmpl").substitute(
        exec_start=p, environment=base.unit_environment()
    )


def render_plist(exec_start: str, log_dir: str) -> str:
    return base._template("local.personal-assistant.voice.plist.tmpl").substitute(
        exec_start=escape(base._check_path(exec_start)), log_dir=escape(base._check_path(log_dir))
    )


def make_plan(
    platform: str | None = None,
    home: Path | None = None,
    exec_start: str | None = None,
    uid: int | None = None,
) -> base.ServicePlan:
    plat = platform or ("darwin" if sys.platform == "darwin" else "linux")
    h = home or Path.home()  # Path.home() reads $HOME at call time
    exe = (
        exec_start
        if exec_start is not None
        else (base.default_launcher() or base._running_pa() or base.default_exec_start(plat, h))
    )
    if plat == "linux":
        target = paths.user_config_home(home) / "systemd" / "user" / UNIT_NAME
        cmds = (
            ("systemctl", "--user", "daemon-reload"),
            ("systemctl", "--user", "enable", "--now", UNIT_NAME),
        )
        return base.ServicePlan("linux", target, render_systemd(exe), cmds)
    if plat == "darwin":
        target = h / "Library" / "LaunchAgents" / f"{PLIST_LABEL}.plist"
        logs = str(h / "Library" / "Logs" / "personal-assistant")
        u = os.getuid() if uid is None else uid
        return base.ServicePlan(
            "darwin", target, render_plist(exe, logs), (("launchctl", "bootstrap", f"gui/{u}", str(target)),)
        )
    raise base.ServiceError(f"unsupported platform {plat!r}")


def validate(plan: base.ServicePlan) -> None:
    if plan.platform == "darwin":
        data: Any = plistlib.loads(plan.content.encode())
        if data["Label"] != PLIST_LABEL or data["ProgramArguments"][1] != "voice":
            raise base.ServiceError("rendered voice plist is wrong")
    else:
        need = (
            "[Service]",
            "ExecStart=",
            "CPUQuota=50%",
            "MemoryMax=500M",
            "WantedBy=graphical-session.target",
        )
        if any(n not in plan.content for n in need):
            raise base.ServiceError("rendered voice unit is wrong")


def _run(argv: Sequence[str]) -> int:
    return subprocess.run(list(argv), check=False, timeout=60).returncode  # noqa: S603


def install(plan: base.ServicePlan, *, write: bool, enable: bool, runner: Runner = _run) -> list[str]:
    """Preview, or write the file. Never enables or starts anything (`runner` is kept for the callers' signature)."""
    validate(plan)
    hint = ENABLE_HINT if plan.platform == "linux" else " ".join(plan.enable_commands[0])
    if enable:
        raise base.ServiceError(
            ("--enable needs --write (the file must exist first); " if not write else "")
            + f"this installer never enables the unit. After --write, run: {hint}"
        )
    out = [f"target: {plan.target}", "--- content ---", plan.content.rstrip(), "--- end ---"]
    old = plan.target.parent / OLD_UNIT_NAME
    if plan.platform == "linux" and (old.exists() or old.is_symlink()):
        out.append(
            f"note: an old unit {old} exists; it is left alone. Stop it before starting the new one: "
            f"systemctl --user disable --now {OLD_UNIT_NAME}"
        )
    if not write:
        out.append("preview only (dry run); nothing written. Use --write to create the file.")
        out.append(f"to start it after --write (not done for you): {hint}")
        return out
    if plan.target.is_symlink():
        raise base.ServiceError(f"refusing to write through a symlink: {plan.target}")
    plan.target.parent.mkdir(parents=True, exist_ok=True)
    tmp = plan.target.with_suffix(plan.target.suffix + ".tmp")
    tmp.write_text(plan.content, encoding="utf-8")
    os.chmod(tmp, 0o644)
    os.replace(tmp, plan.target)
    out.append(f"wrote {plan.target}")
    if plan.platform == "darwin":
        from personal_assistant import paths

        paths.log_dir().mkdir(parents=True, exist_ok=True)
    out.append(f"not enabled. To start it at login, run: {hint}")
    return out
