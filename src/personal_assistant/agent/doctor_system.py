"""Doctor checks for the desktop side: audio libraries, system-state probes, the native voice daemon and the announcer."""

from __future__ import annotations

import shutil
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from personal_assistant import ports
from personal_assistant.console.clock_procs import other_reminder_daemons

Result = dict[str, str]


def _r(name: str, status: str, detail: str, fix: str = "") -> Result:
    r = {"name": name, "status": status, "detail": detail}
    if fix:
        r["fix"] = fix  # printed on its own line by agent.doctor.format_results
    return r


def audio_library() -> Result:
    try:
        import sounddevice  # noqa: F401
    except ImportError:
        return _r(
            "audio library",
            "warn",
            "sounddevice is not installed (native voice needs the native-audio extra)",
            "pip install -e '.[native-audio]'",
        )
    except OSError:
        fix = "sudo apt install libportaudio2" if sys.platform == "linux" else "brew install portaudio"
        return _r(
            "audio library",
            "warn",
            "PortAudio is missing, so the native voice daemon cannot open the microphone",
            fix,
        )
    except Exception as e:
        from personal_assistant.voice.native.devices import SOUND_SERVER_HINT, sound_server_down

        if not sound_server_down(e):
            raise
        return _r(
            "audio library",
            "warn",
            "the sound server is not reachable, so the native voice daemon cannot open the microphone or speaker",
            SOUND_SERVER_HINT[0].upper() + SOUND_SERVER_HINT[1:],
        )
    return _r("audio library", "ok", "sounddevice and PortAudio load")


def audio_tools() -> Result:
    if sys.platform != "linux":
        return _r("audio tools", "ok", "not needed on this OS")
    found = [t for t in ("pactl", "pw-dump") if shutil.which(t)]
    if not found:
        return _r(
            "audio tools",
            "warn",
            "neither pactl nor pw-dump found: headphone and microphone-in-use detection is limited",
            "sudo apt install pulseaudio-utils",
        )
    return _r("audio tools", "ok", ", ".join(found))


def desktop_state(probe: Any | None = None) -> list[Result]:
    if sys.platform != "linux" and probe is None:
        return []
    if probe is None:
        from personal_assistant.announce.sysstate import SystemProbe

        probe = SystemProbe()
    out: list[Result] = []
    checks = [("do-not-disturb", probe.dnd), ("screen lock", probe.locked)]
    if hasattr(probe, "mic_in_use"):
        checks.append(("meeting (mic in use)", probe.mic_in_use))
    for name, fn in checks:
        value, how = fn()
        if value is None:
            out.append(
                _r(
                    name,
                    "warn",
                    f"cannot tell ({how}): the announcer will assume the worst and send a plain notification instead of speaking",
                )
            )
        else:
            out.append(_r(name, "ok", f"{'on' if value else 'off'} (via {how})"))
    return out


RESTART_WEB = "systemctl --user restart personal-assistant"
# The web service's user units, jarvis-console.service first
# (`pa console`, which starts the assistant); `pa install-service --write` writes personal-assistant.service.
WEB_UNITS = ("jarvis-console", "personal-assistant")


@dataclass(frozen=True)
class UnitState:
    name: str
    present: bool  # the unit file exists in ~/.config/systemd/user
    enabled: str  # `systemctl --user is-enabled` (enabled, disabled, ...), "" when unknown
    active: str  # `systemctl --user is-active` (active, inactive, failed, ...), "" when unknown


def _systemctl(args: list[str]) -> str:
    """Read-only query (is-enabled / is-active only); "" when systemctl is missing or fails."""
    import subprocess

    if args[:2] != ["systemctl", "--user"] or args[2] not in ("is-enabled", "is-active", "show"):
        raise ValueError("read-only systemctl queries only")
    if shutil.which("systemctl") is None:
        return ""
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=3, check=False).stdout.strip()  # noqa: S603
    except (OSError, subprocess.SubprocessError):
        return ""


def assistant_units(run: Callable[[list[str]], str] | None = None) -> list[UnitState]:
    from personal_assistant import paths

    unit_dir = (
        paths.user_config_home() / "systemd" / "user"
    )  # = firstrun.steps.unit_dir (no firstrun import here)
    q = run or _systemctl
    out = []
    for n in WEB_UNITS:
        present = (unit_dir / f"{n}.service").exists()
        en = q(["systemctl", "--user", "is-enabled", f"{n}.service"]) if present else ""
        ac = q(["systemctl", "--user", "is-active", f"{n}.service"]) if present else ""
        out.append(UnitState(n, present, en.splitlines()[0] if en else "", ac.splitlines()[0] if ac else ""))
    return out


def web_unit_name(units: list[UnitState] | None = None) -> str:
    """The unit that runs the web service: the active one, else the enabled one, else the one whose file exists,
    else personal-assistant (the name `pa install-service` writes)."""
    us = units if units is not None else assistant_units()
    tests: tuple[Callable[[UnitState], bool], ...] = (
        lambda u: u.active == "active", lambda u: u.enabled == "enabled", lambda u: u.present,
    )  # fmt: skip
    for test in tests:
        for u in us:
            if test(u):
                return u.name
    return "personal-assistant"


def restart_web(units: list[UnitState] | None = None) -> str:
    return f"systemctl --user restart {web_unit_name(units)}"


def backup_dirs() -> list[str]:
    """Every app folder on this machine that holds the user's data (read-only listing: existing folders only)."""
    from personal_assistant import paths

    apps = [paths.sibling_data_dir(a) for a in ("momentum", "focus-shield", "business-hub", "vitalis")]
    out = []
    for d in [*apps, paths.data_dir()]:
        if d.is_dir() and str(d) not in out:
            out.append(str(d))
    return out


def backup_plan() -> list[str]:
    """The exact commands to back up every folder from `backup_dirs` (printed, never run)."""
    import shlex
    from pathlib import Path

    dirs = backup_dirs()
    if not dirs:
        return ["no app data folders found on this machine yet"]
    lines = [
        "Stop the apps first (pa console down all), so no database is being written, then:",
        "  mkdir -m 700 -p ~/pa-backups",
    ]
    for d in dirs:
        label = Path(d).name
        lines.append(
            f"  tar -C {shlex.quote(str(Path(d).parent))} -czf ~/pa-backups/{shlex.quote(label)}-$(date +%F).tar.gz "
            f"{shlex.quote(label)}"
        )
    lines += [
        "Nothing runs these for you, and ~/pa-backups is on this disk: copy the archives to another device.",
        "The archives do not hold the vault key (the file PA_VAULT_KEY_FILE names). Keep a copy of it somewhere else:",
        "  without it, encrypted memories in a restored backup cannot be read.",
    ]
    return lines


def systemd_unit(name: str | None = None) -> dict[str, str] | None:
    """ActiveState and NRestarts of a user unit; None when systemd or the unit is not there."""
    import subprocess

    name = name or web_unit_name()
    if shutil.which("systemctl") is None:
        return None
    try:
        out = subprocess.run(  # noqa: S603
            ["systemctl", "--user", "show", name, "-p", "LoadState,ActiveState,NRestarts"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    kv = dict(line.split("=", 1) for line in out.splitlines() if "=" in line)
    return None if kv.get("LoadState") in (None, "not-found") else kv


def web_service(
    get: Callable[..., Any] | None = None, unit: Callable[[], dict[str, str] | None] = systemd_unit
) -> Result:
    """Is the web service answering on its port (8780 unless configured), and is systemd keeping it up (a rising restart count = crash loop)?"""
    import httpx

    from personal_assistant.agent.doctor import sandboxed

    if sandboxed() and ports.assistant_port() == ports.ASSISTANT_DEFAULT_PORT:
        return _r(
            "web service",
            "ok",
            f"skipped in sandbox mode: default port {ports.ASSISTANT_DEFAULT_PORT} is never probed",
        )
    get = get or httpx.get
    u = unit()
    restarts = int((u or {}).get("NRestarts", "0") or 0)
    try:
        r = get(f"{ports.assistant_url()}/api/v1/health", timeout=1.5)
        up = r.status_code == 200
    except (httpx.HTTPError, OSError):
        up = False
    if not up:
        state = f" (systemd: {u.get('ActiveState')})" if u else ""
        return _r(
            "web service",
            "warn",
            f"not answering on 127.0.0.1:{ports.assistant_port()}{state}",
            restart_web(),
        )
    if restarts >= 3:
        return _r(
            "web service",
            "warn",
            f"up, but systemd restarted it {restarts} times: it is crashing; see `journalctl --user -u {web_unit_name()}`",
        )
    return _r(
        "web service",
        "ok",
        f"answering on 127.0.0.1:{ports.assistant_port()}" + (f", {restarts} restarts" if u else ""),
    )


def model_reachable(base_url: str, api_key: str | None, get: Callable[..., Any] | None = None) -> Result:
    """Cheap reachability probe of the Qwen endpoint (GET /models). Down means spoken answers say so; fast commands work."""
    import httpx

    get = get or httpx.get
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        # trust_env=False: the API key must never go through an HTTP(S)_PROXY from the environment (or .netrc)
        r = get(
            base_url.rstrip("/") + "/models",
            headers=headers,
            timeout=3.0,
            follow_redirects=False,
            trust_env=False,
        )
    except (httpx.HTTPError, OSError):
        return _r(
            "model endpoint",
            "warn",
            "unreachable: the assistant will say it cannot reach its language model; quick commands still work",
            "start the model server, or check LLM_BASE_URL (`pa doctor --llm` for detail)",
        )
    if r.status_code >= 500:
        return _r(
            "model endpoint",
            "warn",
            f"answers HTTP {r.status_code}; spoken answers will say the model is down",
        )
    return _r("model endpoint", "ok", f"answers (HTTP {r.status_code})")


def microphone(input_name: str | None, devices: Callable[[], list[dict[str, Any]]] | None = None) -> Result:
    """The microphone chosen for the daemon (voice.native input) must exist right now (USB mic unplugged?)."""
    if not input_name:
        return _r("microphone", "ok", "system default")
    try:
        if devices is None:
            from personal_assistant.voice.native.devices import import_sounddevice, list_devices

            sd = import_sounddevice()
            devs = list_devices(sd)
        else:
            devs = devices()
    except Exception as e:
        return _r("microphone", "ok", f"cannot list devices ({type(e).__name__}); see the audio library row")
    if any(d["inputs"] > 0 and input_name.lower() in d["name"].lower() for d in devs):
        return _r("microphone", "ok", f"'{input_name}' present")
    return _r(
        "microphone",
        "warn",
        f"'{input_name}' not found: unplugged? The daemon waits for it and picks it up on replug",
        "replug it, then `pa voice devices` to see the names",
    )


def voice_daemon(request: Callable[..., dict[str, Any]] | None = None) -> Result:
    if request is None:
        from personal_assistant.voice.native import control

        request = control.request
    try:
        r = request("status", timeout=1.0)
    except (OSError, ValueError) as e:
        return _r("native voice daemon", "ok", f"not running ({type(e).__name__}); optional: `pa voice`")
    if not r.get("ok", True) or "state" not in r:
        return _r("native voice daemon", "ok", "not running (optional): start it with `pa voice`")
    detail = f"{r.get('state')}, mode {r.get('mode')}, connected {r.get('connected')}, muted {r.get('muted')}"
    if not r.get("connected", True):
        return _r(
            "native voice daemon",
            "warn",
            detail
            + "; the web service is unreachable, the daemon reconnects by itself (retries up to every 30 s)",
            RESTART_WEB,
        )
    if not r.get("mic_ok", True):
        name = r.get("input") or "default"
        return _r(
            "native voice daemon",
            "warn",
            detail + f", microphone '{name}' not working (unplugged?); it retries and recovers on replug",
        )
    if r.get("output_ok") is False:
        return _r(
            "native voice daemon", "warn", detail + ", speaker stream is down; it retries every few seconds"
        )
    return _r("native voice daemon", "ok", detail)


def announcer() -> Result:
    from personal_assistant import paths

    db = paths.db_path()
    if not db.exists():
        return _r("announcer", "ok", "database not created yet")
    from personal_assistant.announce.store import load_settings
    from personal_assistant.data.db import connect
    from personal_assistant.memory.store import SettingsStore

    conn = connect(db)
    try:
        if SettingsStore(conn).get_sync().kill_switch:
            return _r("announcer", "warn", "the kill switch is on: the announcer is skipped and says nothing")
        cfg = load_settings(conn)
    finally:
        conn.close()
    return _r("announcer", "ok", "on" if cfg.enabled else "off in settings")


def reminders(
    which: Callable[[str], str | None] = shutil.which,
    age: float | None | bool = False,
    procs: list[dict[str, Any]] | None = None,
) -> Result:
    """Is the Planner's reminder clock ticking, and can a desktop notification be shown?"""
    import os

    if age is False:
        from personal_assistant.notify.reminders_cli import _adapter

        try:
            age = _adapter().reminder_clock_age_sync()
        except Exception:  # noqa: BLE001 - an unreadable Planner is "not running" here
            age = None
    from personal_assistant.announce.ownership import reminder_owner

    running = reminder_owner(age if isinstance(age, float | int) else None) == "app"
    bus = bool(os.environ.get("DBUS_SESSION_BUS_ADDRESS"))
    tool = which("notify-send") is not None
    parts = [
        f"reminder daemon running (beat {int(age)} s ago)"  # type: ignore[arg-type]
        if running
        else "reminder daemon not running: nothing fires; start it with `pa console up all`",
        "notifier available: DBUS_SESSION_BUS_ADDRESS present"
        if bus
        else "notifier: DBUS_SESSION_BUS_ADDRESS missing",
        "notify-send found" if tool else "notify-send not found (sudo apt install libnotify-bin)",
    ]
    ok = running and (bus or tool)
    try:
        from personal_assistant.adapters.base import source_cfgs

        db = source_cfgs()["momentum"].db
        found = other_reminder_daemons(db, None, procs) if db is not None else []
    except Exception:  # noqa: BLE001 - a doctor row never raises
        found = []
    if (
        len(found) > 1
    ):  # one clock is the normal case, whoever started it (jarvis.service, the console, systemd)
        ok = False
        pids = ", ".join(str(p) for p in found[:4])
        parts.append(
            f"{len(found)} momentum daemons (pids {pids}) use the same Planner database, e.g. the systemd "
            "momentum.service next to Jarvis's own: only one of them ticks (the others stand by, nothing is sent "
            "twice), but keep one (`systemctl --user stop momentum.service` if Jarvis runs the clock)"
        )
    return _r("reminders", "ok" if ok else "warn", "; ".join(parts))


def voice_readiness(
    probe: Any | None = None, library: Result | None = None, tools: Result | None = None
) -> Result:
    """One summary line for hands-free voice: what works, and for each gap the exact command that fixes it."""
    lib, tl = library or audio_library(), tools or audio_tools()
    parts: list[str] = []
    fixes: list[str] = []
    parts.append("PortAudio " + ("ok" if lib["status"] == "ok" else "MISSING"))
    if lib["status"] != "ok":
        fixes.append(
            "sudo apt install libportaudio2" if sys.platform == "linux" else "brew install portaudio"
        )
        if "not installed" in lib["detail"]:
            fixes.append("pip install -e '.[native-audio]'")
    parts.append("pactl/pw-dump " + ("ok" if tl["status"] == "ok" else "MISSING"))
    if tl["status"] != "ok":
        fixes.append("sudo apt install pipewire-bin pulseaudio-utils")
    if probe is None and sys.platform == "linux":
        from personal_assistant.announce.sysstate import SystemProbe

        probe = SystemProbe()
    if probe is not None:
        for label, fn, fix in (
            (
                "lock",
                probe.locked,
                "loginctl must work in this session (check `loginctl show-session $XDG_SESSION_ID`)",
            ),
            ("DND", probe.dnd, "gsettings must work (GNOME): `sudo apt install gsettings-desktop-schemas`"),
            (
                "headphones",
                getattr(probe, "headphones", lambda: (None, "unavailable")),
                "needs pactl or pw-dump (see above)",
            ),
        ):
            value, how = fn()
            if value is None:
                parts.append(f"{label} unknown")
                fixes.append(fix)
            else:
                parts.append(f"{label} via {how}")
    from personal_assistant.voice.native.wake import WakeBudget

    wb = WakeBudget()
    parts.append(f"wake budget {wb.limit} per {int(wb.window_s)} s, pause {int(wb.pause_s)} s after")
    status = "ok" if not fixes else "warn"
    return _r(
        "voice readiness",
        status,
        "; ".join(parts) + (". Fix: " + " | ".join(dict.fromkeys(fixes)) if fixes else ""),
    )


def backups() -> Result:
    """The backup commands cover every app folder that holds the user's data."""
    dirs = backup_dirs()
    return _r("backups", "ok", f"{len(dirs)} data folder(s) to back up", "\n".join(backup_plan()))


def system_checks() -> list[Result]:
    lib, tools = audio_library(), audio_tools()
    from personal_assistant.voice.native.cli import native_settings

    rows = [web_service(), backups()]
    try:
        from personal_assistant.config import load_llm_config

        cfg = load_llm_config()
        if cfg is not None:
            rows.append(model_reachable(cfg.base_url, cfg.api_key))
    except Exception:
        pass
    return [
        *rows,
        lib,
        tools,
        microphone(native_settings().get("input")),
        *desktop_state(),
        voice_daemon(),
        announcer(),
        reminders(),
        voice_readiness(library=lib, tools=tools),
    ]
