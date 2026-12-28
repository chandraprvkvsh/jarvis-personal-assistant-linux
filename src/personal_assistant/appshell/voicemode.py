"""The three-state voice control (Wake phrase / Push-to-talk / Muted) shared by the console header, `pa app voice`,
`pa app status` and the optional tray.

Reading asks the running voice daemon over its same-user control socket (`pa voice status` does the same). Changing
the mode calls the code `pa voice set mode` calls (config_cli.set_value: saved, audited by name) and then asks the
daemon to reload, which switches it at once; muting uses the daemon's `mute` command (`pa voice mute on`). Honest states:
a daemon that did not switch (an older one, or one started with `--mode`) still shows a saved mode that differs from the
live one, with the restart command; nothing here ever starts, restarts or stops the voice service.

Only fixed sentences and short, filtered app names leave this module (no transcript, device name or error text).
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Callable
from typing import Any

from personal_assistant import voice_switch

MODES = ("wake", "ptt", "muted")
LABEL = {"wake": "Wake phrase", "ptt": "Push-to-talk", "muted": "Muted"}
UNIT = "jarvis-console-voice.service"
START_COMMAND = f"systemctl --user start {UNIT}"
RESTART_COMMAND = f"systemctl --user restart {UNIT}"
SERVICE_START_COMMAND = "pa services up voice"  # jarvis.service installed: voice is one of its services
SERVICE_RESTART_COMMAND = "pa services restart voice"


def _service_mode() -> bool:
    try:
        from personal_assistant.appshell import service_mode

        return service_mode.installed()
    except Exception:  # noqa: BLE001 - cannot tell: the stand-alone unit's command
        return False


def start_command() -> str:
    return SERVICE_START_COMMAND if _service_mode() else START_COMMAND


def restart_command() -> str:
    return SERVICE_RESTART_COMMAND if _service_mode() else RESTART_COMMAND


_NAME = re.compile(r"^[a-z0-9][a-z0-9 ._-]{0,29}$")
KNOWN_NAMES = {"vocalinux": "Vocalinux", "jarvis": "jarvis-computer-use-agent"}

Request = Callable[..., dict[str, Any]]


def _request(cmd: str, arg: str | None = None) -> dict[str, Any]:
    from personal_assistant.voice.native import control

    try:
        # a busy computer must not lose a pause or a resume, so the change itself waits longer than a status read
        return control.request(cmd, arg, timeout=5.0 if cmd in ("mute", "reload") else 1.5)
    except (OSError, ValueError):
        # slow to answer or a broken reply (`control.request` itself says "not running"): it may well be running, with the
        # microphone open, so this is never the same as "not running"
        return {"ok": False, "busy": True, "error": "busy"}


def _conn() -> sqlite3.Connection:
    from personal_assistant import paths
    from personal_assistant.data.db import connect

    return connect(paths.db_path())


def _saved_mode(conn: sqlite3.Connection) -> str:
    from personal_assistant.memory.store import SettingsStore

    try:
        m = SettingsStore(conn).get_sync().voice.mode
    except Exception:  # noqa: BLE001 - unreadable settings: say push-to-talk (the safe default), never crash the header
        return "ptt"
    return "wake" if m == "handsfree" else "ptt"


def is_paused(conn_factory: Callable[[], sqlite3.Connection] = _conn) -> bool:
    """Off: Freefall is turned on, or the saved pause (the `enabled` switch of the voice service). Unreadable settings:
    not paused."""
    from personal_assistant.voice.native.config_cli import load_native

    if freefall_on():
        return True
    try:
        conn = conn_factory()
    except Exception:  # noqa: BLE001
        return False
    try:
        return load_native(conn).get("enabled") is False
    except Exception:  # noqa: BLE001
        return False
    finally:
        conn.close()


def freefall_on() -> bool:
    """Freefall is turned on, so Jarvis is off (voice_switch.py)."""
    try:
        return voice_switch.wanted() != "jarvis"
    except OSError:
        return False  # the microphone stays closed in that case: Hold.take() fails too


def _turn_on() -> None:
    """Jarvis on means Freefall off: returns once it has stopped."""
    try:
        ok = voice_switch.turn_on("jarvis", force=True)
    except OSError:
        raise ModeError("The switch between Jarvis and Freefall cannot be used; nothing changed.") from None
    if not ok:
        raise ModeError("Freefall did not stop, so Jarvis stays off. Close Freefall, then try again.")


def _save_paused(on: bool, conn_factory: Callable[[], sqlite3.Connection]) -> None:
    from personal_assistant.voice.native.config_cli import set_enabled

    try:
        conn = conn_factory()
    except Exception:  # noqa: BLE001 - locked, newer schema
        raise ModeError("The settings database could not be opened; nothing changed.") from None
    try:
        set_enabled(conn, not on)
    finally:
        conn.close()


def _try_save_paused(conn_factory: Callable[[], sqlite3.Connection]) -> bool:
    """Save a pause. False when it cannot be saved: that never stops the mute itself."""
    try:
        _save_paused(True, conn_factory)
    except (ModeError, OSError, sqlite3.Error):
        return False
    return True


def _stopped(reply: dict[str, Any]) -> bool:
    return not reply.get("ok") and str(reply.get("error") or "").startswith("not running")


def _unsure_pause(saved: bool) -> str:
    """The mute timed out: the voice service may still carry it out, so it is neither done nor failed."""
    return f"{'Saved' if saved else 'Not saved'}, but not confirmed: the microphone may still be open."


UNSURE_RESUME = "Saved, but not confirmed: the microphone may open shortly."
PAUSE_NOT_SAVED = (
    "The microphone is off now, but the pause could not be saved: it ends when the voice service restarts."
)


def set_paused(
    on: bool,
    request: Request | None = None,
    conn_factory: Callable[[], sqlite3.Connection] = _conn,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Pause Jarvis: saved first, so a restart stays paused, then the running voice service closes the
    microphone. Resume opens it again in the saved mode. Works with the voice service off. Raises ModeError."""
    request = request or _request
    say = progress or (lambda _line: None)
    if not on:
        if _freefall_running():
            say("Stopping Freefall...")
        _turn_on()
    saved = True
    if on:
        saved = _try_save_paused(conn_factory)
    else:
        _save_paused(False, conn_factory)
    say(("Saved." if saved else "Not saved.") + " Telling the voice service...")
    status = request("status")
    # a pause is always sent, whatever the status read said; only "not running" from the mute itself ends it
    if on or status.get("ok") or status.get("busy"):
        r = request("mute", "on" if on else "off")
        if r.get("busy"):
            raise ModeError(_unsure_pause(saved) if on else UNSURE_RESUME)
        if on and _stopped(r):
            if not saved:
                raise ModeError("The settings database could not be opened; nothing changed.")
        elif not r.get("ok") or r.get("muted") is not on:
            raise ModeError(
                f"{'Saved' if saved else 'Not saved'}, but the running voice service did not pause: restart it." if on
                else "Saved, but the running voice service did not resume: restart it."
            )  # fmt: skip
        elif not saved:
            raise ModeError(PAUSE_NOT_SAVED)
        else:
            _audit("voice.muted" if on else "voice.unmuted", conn_factory)
    out = read(request, conn_factory)
    if on:
        out["message"] = "Jarvis is paused. The microphone is off for Jarvis."
    elif out["running"]:
        out["message"] = f"Jarvis is back: {LABEL.get(str(out['mode']), 'on')}." + _waiting(out)
    elif _is_busy(out):
        out["message"] = (
            "Jarvis is no longer paused. The voice service is busy and has not reported its state."
        )
    else:
        out["message"] = "Jarvis is no longer paused. The voice service is not running."
    return out


def _freefall_running() -> bool:
    try:
        return voice_switch.running("freefall")
    except OSError:
        return False  # only for the progress line; _turn_on() reports a switch that cannot be used


def _is_busy(state: dict[str, Any]) -> bool:
    return any(note.get("code") == "busy" for note in state.get("notes") or [])


def _waiting(state: dict[str, Any]) -> str:
    """Why hands-free is still not listening after a resume (heat, or another app has the microphone)."""
    out = ""
    for note in state.get("notes") or []:
        if note.get("code") == "heat":
            out += f" {note['text']} It starts again by itself once the computer has cooled."
        elif note.get("code") == "yielded":
            out += f" {note['text']}"
    return out


def _names(raw: object) -> list[str]:
    out = []
    for n in raw if isinstance(raw, list) else []:
        if isinstance(n, str) and _NAME.match(n.strip().lower()):
            key = n.strip().lower()
            out.append(KNOWN_NAMES.get(key, key))
    return out[:3]


def read(
    request: Request = _request, conn_factory: Callable[[], sqlite3.Connection] = _conn
) -> dict[str, Any]:
    try:
        conn = conn_factory()
    except Exception:  # noqa: BLE001 - an unreadable database must not break the header: show push-to-talk (the default)
        saved = "ptt"
    else:
        try:
            saved = _saved_mode(conn)
        finally:
            conn.close()
    r = request("status")
    if not r.get("ok"):
        return {
            "running": False,
            "unreachable": bool(r.get("busy")),  # it did not answer: running or not is unknown
            "mode": None,
            "paused": is_paused(conn_factory),
            "freefall_on": freefall_on(),
            "saved_mode": saved,
            "restart_needed": False,
            "notes": [
                {"code": "busy", "text": "The voice service is busy and did not answer."}
                if r.get("busy")
                else {"code": "not_running", "text": "Voice service not running."}
            ],
            "start_command": start_command(),
            "labels": LABEL,
        }
    live_mode = "wake" if r.get("mode") == "handsfree" else "ptt"
    mode = "muted" if r.get("muted") is True else live_mode
    notes: list[dict[str, str]] = []
    names = _names(r.get("yielded_to"))
    if live_mode == "wake" and names:
        notes.append(
            {
                "code": "yielded",
                "text": f"Another app is using the mic ({', '.join(names)}) so hands-free is paused.",
            }
        )
    if live_mode == "wake" and r.get("heat_paused") is True:
        notes.append({"code": "heat", "text": "The computer is hot, so hands-free listening is paused."})
    if (live_mode == "wake" or saved == "wake") and r.get("wake_engine") == "text":
        notes.append(
            {"code": "no_wake_model", "text": "No wake model: using spoken phrase detection (slower)."}
        )
    restart = saved != live_mode
    if restart:
        notes.append(
            {
                "code": "restart_needed",
                "text": f"{LABEL[saved]} is saved; the voice service switches to it when it restarts.",
            }
        )
    return {
        "running": True,
        "mode": mode,
        "paused": mode == "muted" or freefall_on(),
        "freefall_on": freefall_on(),
        "saved_mode": saved,
        "restart_needed": restart,
        "notes": notes,
        "start_command": restart_command() if restart else None,
        "labels": LABEL,
    }


class ModeError(Exception):
    pass


def set_mode(
    target: str, request: Request = _request, conn_factory: Callable[[], sqlite3.Connection] = _conn
) -> dict[str, Any]:
    """Change to `target` (wake | ptt | muted). Returns read() afterwards plus a `message`. Raises ModeError."""
    if target not in MODES:
        raise ModeError("mode is wake, ptt or muted")
    if target == "muted":
        # sent first and always: a busy or failed status read must not refuse a mute
        r = request("mute", "on")
        if r.get("busy"):
            raise ModeError(_unsure_pause(_try_save_paused(conn_factory)))
        if _stopped(r):
            raise ModeError("Voice service not running: there is no microphone to mute.")
        if not r.get("ok"):
            raise ModeError("The voice service did not accept the change.")
        if not _try_save_paused(conn_factory):
            raise ModeError(PAUSE_NOT_SAVED)
        _audit("voice.muted", conn_factory)
        message = "Muted."
    else:
        from personal_assistant.voice.native import config_cli

        status = request("status")
        running = bool(status.get("ok") or status.get("busy"))
        _turn_on()
        try:
            conn = conn_factory()
        except Exception:  # noqa: BLE001 - the settings database is unusable (locked, newer schema): say so plainly
            raise ModeError("The settings database could not be opened; nothing changed.") from None
        try:
            res = config_cli.set_value(conn, "mode", "hands-free" if target == "wake" else "push-to-talk")
        finally:
            conn.close()
        if not res.ok:
            raise ModeError("The mode could not be saved.")
        _save_paused(False, conn_factory)
        message = f"{LABEL[target]} saved."
        if running:
            request("reload")
            r = request("mute", "off")
            if r.get("ok") and r.get("muted") is False:
                _audit("voice.unmuted", conn_factory)
            elif r.get("busy"):
                message += " Not confirmed: the voice service is busy and the microphone may open shortly."
        else:
            message += " It applies when the voice service starts."
    out = read(request, conn_factory)
    if out.get("restart_needed"):
        message += " Restart the voice service to switch now."
    out["message"] = message
    return out


def cycle_from(state: dict[str, Any]) -> str | None:
    """The mode the hotkey cycles from. A busy service gives no live mode: use what is saved, so that the key still
    goes from push-to-talk to muted instead of starting over at the wake phrase."""
    if _is_busy(state):
        return "muted" if state.get("paused") else state.get("saved_mode")
    mode = state.get("mode")
    return mode if isinstance(mode, str) else None


def next_mode(current: str | None) -> str:
    """The order a hotkey cycles through: Wake phrase -> Push-to-talk -> Muted -> Wake phrase."""
    order = list(MODES)
    return order[(order.index(current) + 1) % len(order)] if current in order else "wake"


def _audit(event: str, conn_factory: Callable[[], sqlite3.Connection]) -> None:
    from personal_assistant.data.db import audit

    conn = conn_factory()
    try:
        audit(conn, "user", event, outcome="ok")
    finally:
        conn.close()


def summary_from_status_file() -> str:
    """A few words from the daemon's status file (read-only, cheap): for `pa app status` and the tray label."""
    from personal_assistant.voice.native.status_file import voice_status

    s = voice_status()
    if not s or s.get("state") == "off":
        return "not running"
    if s.get("muted"):
        return "muted"
    mode = "wake phrase" if s.get("mode") == "hands_free" else "push-to-talk"
    state = s.get("state")
    if state == "paused-by-budget":  # the daemon's own word for it: a hot computer or a noisy room
        state = "paused for heat or noise"
    elif (
        state == "idle" and s.get("mode") == "hands_free"
    ):  # it would listen, but another app has the microphone
        state = "not listening right now"
    return f"{mode} ({state})" if isinstance(state, str) else mode


def pause_reply(text: str) -> str | None:
    """Typed "pause Jarvis" / "resume Jarvis" (the whole message): done at once, with one fixed line. None otherwise."""
    from personal_assistant.voice import pause_words

    on = pause_words.is_pause(text)
    if not on and not pause_words.is_resume(text):
        return None
    try:
        return str(set_paused(on)["message"])
    except ModeError as e:
        return str(e)


def paused_in(conn: sqlite3.Connection) -> bool:
    """Off (Freefall is on, or the saved pause), read on an open connection."""
    if freefall_on():
        return True
    row = conn.execute("SELECT value_json FROM settings WHERE key='voice.native'").fetchone()
    val = json.loads(row[0]) if row else {}
    return isinstance(val, dict) and val.get("enabled") is False
