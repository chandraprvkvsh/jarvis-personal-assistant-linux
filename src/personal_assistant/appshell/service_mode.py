"""One launch path: when jarvis.service (`pa services run`) is installed, the app defers to it.

Without this the desktop had two ways to start Jarvis at login: the app's own jarvis-autostart.desktop (`pa app
--background`, console supervisor on the offset ports) and jarvis.service (every service on 28601-28610). Two servers on
one assistant database is not a supported setup. So, once the unit file exists:

- `pa app` opens the window on the service's assistant (catalogue port) and, if it is not answering, starts the unit
  (`systemctl --user start jarvis.service`); it never starts a second copy through the console supervisor.
- "Start at login" (CLI and settings page) enables or disables jarvis.service and removes the app's own autostart entry.

Without the unit file nothing changes: the app's own autostart entry and the console supervisor are the one path.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

from personal_assistant import paths

UNIT_NAME = "jarvis.service"  # services.unit.UNIT_NAME (kept literal: this module must import cheaply)
HOST = "127.0.0.1"
APPS = ("planner", "vitalis", "wellbeing")  # the apps Jarvis answers from: they run whenever Jarvis does

Runner = Callable[[list[str]], "subprocess.CompletedProcess[str]"]


def unit_path() -> Path:
    return paths.user_config_home() / "systemd" / "user" / UNIT_NAME


def installed() -> bool:
    p = unit_path()
    return p.is_file() and not p.is_symlink()


def assistant_base() -> str:
    """The service's assistant address, from the services catalogue (owner overrides included)."""
    from personal_assistant.services.catalogue import load

    port = load().get("assistant").port
    if not port:
        raise ValueError("the services catalogue has no port for the assistant")
    return f"http://{HOST}:{port}"


def _systemctl() -> str:
    return os.environ.get("JARVIS_SYSTEMCTL", "").strip() or shutil.which("systemctl") or "systemctl"


def _run(argv: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, check=False, capture_output=True, text=True, timeout=60)  # noqa: S603


def systemctl(args: list[str], run: Runner = _run) -> subprocess.CompletedProcess[str]:
    return run([_systemctl(), "--user", *args])


def start(run: Runner = _run) -> bool:
    """False when systemd refused. The unit is Type=notify and may settle for minutes: a slow start is still a start
    (stopping the systemctl client does not cancel the job), and the caller waits for the assistant itself."""
    try:
        return systemctl(["start", UNIT_NAME], run).returncode == 0
    except subprocess.TimeoutExpired:
        return True
    except (OSError, subprocess.SubprocessError):
        return False


def ensure_apps() -> bool:
    """Opening Jarvis brings back Momentum, Vitalis and Project Wellbeing when one of them was stopped by hand. Apps that
    run are left alone; an app the user turned off in services.toml stays off. False when no manager answered."""
    from personal_assistant.services import daemon
    from personal_assistant.services.catalogue import load

    try:
        services = load().services
        names = [n for n in APPS if n in services and services[n].enabled and services[n].start_at_login]
        reply = daemon.request({"op": "up", "names": names}, timeout=5) if names else None
    except Exception:  # noqa: BLE001 - the window opens either way
        return False
    return bool(reply and reply.get("ok"))


def enabled(run: Runner = _run) -> bool:
    try:
        r = systemctl(["is-enabled", UNIT_NAME], run)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0 and r.stdout.strip() == "enabled"


def set_enabled(on: bool, run: Runner = _run) -> tuple[bool, str]:
    try:
        r = systemctl(["enable" if on else "disable", UNIT_NAME], run)
    except (OSError, subprocess.SubprocessError) as e:
        return False, f"systemctl could not run ({type(e).__name__})"
    if r.returncode != 0:
        return False, f"systemctl --user {'enable' if on else 'disable'} {UNIT_NAME} failed"
    return True, f"{UNIT_NAME} {'starts' if on else 'no longer starts'} at login"
