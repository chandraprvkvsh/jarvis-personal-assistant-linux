"""Voice settings without the web UI: `pa voice status | enable | disable | set KEY VALUE | voices`.

Persisted in the existing settings table: the shared `VoiceSettings` (key `app`: mode, voice, wake phrase, barge-in)
and the daemon's own keys (key `voice.native`: mode, headphones, enabled, cues, quiet_hours, wake_model). Every
change is audited as `voice.setting_changed` with the setting NAME only (a wake phrase or a model path is never
logged). A running daemon is asked to reload; otherwise changes apply when `pa voice` next starts.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from personal_assistant.data.db import audit, now
from personal_assistant.voice.native.state import CUE_MODES, DEFAULT_QUIET_HOURS, parse_quiet_hours
from personal_assistant.voice.native.wake import (
    PINNED_WAKE_LICENCE,
    PINNED_WAKE_MODEL,
    PINNED_WAKE_PHRASE,
    WAKE_ENGINES,
    clean_wake_phrase,
)
from personal_assistant.voice.speak.voices import DEFAULT_VOICE, FEMALE_VOICES, safe_voice_name

NATIVE_KEY = "voice.native"
FALLBACK_VOICE = "af_bella"
SETTABLE = (
    "spoken-approval",
    "wake-phrase",
    "mode",
    "headphones",
    "voice",
    "cues",
    "quiet-hours",
    "wake-model",
    "wake-engine",
    "wake-threshold",
    "coexist",
)
COEXIST_KEY = "voice.coexist"
_TOOL_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{1,39}$")
COEXIST_USAGE = "coexist takes: always-open NAME[,NAME...] (e.g. vocalinux) or always-open none"
KOKORO_LICENCE = (
    "Licences: Kokoro-82M weights and voices Apache-2.0 (huggingface.co/hexgrad/Kokoro-82M; its training data "
    "includes CC BY datasets, which ask for attribution); kokoro-onnx runtime MIT."
)
PIPER_NOTE = (
    "Kokoro is not installed (fetch it with: pa models fetch kokoro-int8). Fallback: Piper "
    "(en_US-lessac-medium; Piper's code is GPL-3.0, and that voice was trained on the Blizzard 2013 Lessac corpus, "
    "whose terms limit commercial use: check before shipping it); otherwise a short tone (espeak only with "
    "PA_VOICE_ALLOW_ESPEAK=1)."
)


@dataclass(frozen=True)
class Result:
    ok: bool
    message: str


def load_native(conn: sqlite3.Connection) -> dict[str, Any]:
    row = conn.execute("SELECT value_json FROM settings WHERE key=?", (NATIVE_KEY,)).fetchone()
    try:
        val = json.loads(row[0]) if row else {}
    except ValueError:
        val = {}
    return val if isinstance(val, dict) else {}


def _save_native(conn: sqlite3.Connection, val: dict[str, Any]) -> None:
    conn.execute(
        "INSERT INTO settings(key,value_json,updated_utc) VALUES(?,?,?) "
        "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_utc=excluded.updated_utc",
        (NATIVE_KEY, json.dumps(val), now()),
    )


def _put_voice(conn: sqlite3.Connection, **update: Any) -> None:
    from personal_assistant.memory.store import SettingsStore

    store = SettingsStore(conn)
    cur = store.get_sync()
    cur.voice = cur.voice.model_copy(update=update)
    t = now()
    conn.execute(  # same write as SettingsStore.put, without its generic audit line (ours names the setting)
        "INSERT INTO settings(key,value_json,updated_utc) VALUES('app',?,?) "
        "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_utc=excluded.updated_utc",
        (cur.model_dump_json(exclude={"sources"}), t),
    )


def _changed(conn: sqlite3.Connection, *names: str) -> None:
    audit(conn, "user", "voice.setting_changed", outcome="ok", detail={"setting": ",".join(names)})


def installed_kokoro_voices(voices_file: Path | None) -> list[str] | None:
    """Voice names in Kokoro's voices file (an npz archive); None when it is missing or unreadable."""
    if voices_file is None or not voices_file.is_file():
        return None
    try:
        import numpy as np

        with np.load(voices_file, allow_pickle=False) as z:
            return sorted(z.files)
    except Exception:
        return None


def default_voices_file() -> Path | None:
    try:
        from personal_assistant.voice import models as mm

        spec = mm.load_manifest()["kokoro-int8"]
        return mm.model_dir(spec) / "voices-v1.0.bin"
    except Exception:
        return None


def load_coexist(conn: sqlite3.Connection) -> dict[str, Any]:
    row = conn.execute("SELECT value_json FROM settings WHERE key=?", (COEXIST_KEY,)).fetchone()
    try:
        val = json.loads(row[0]) if row else {}
    except ValueError:
        val = {}
    return val if isinstance(val, dict) else {}


def parse_tool_names(raw: str) -> list[str]:
    """'vocalinux, foo' -> ['vocalinux', 'foo']; 'none'/'' -> []. Raises ValueError on a bad name (max 8 names)."""
    v = raw.strip().lower()
    if v in ("", "none", "off", "[]"):
        return []
    names = [x.strip() for x in v.replace(" ", ",").split(",") if x.strip()]
    if len(names) > 8 or not all(_TOOL_NAME.match(n) for n in names):
        raise ValueError("tool names are 2-40 letters, digits, . _ - (at most 8, comma separated)")
    return sorted(set(names))


def set_always_open(conn: sqlite3.Connection, names: list[str]) -> Result:
    """`voice.coexist.always_open`: tools whose microphone stream stays open while idle (Vocalinux). Their idle
    stream then no longer pauses hands-free listening or spoken approvals. Other keys are kept."""
    val = load_coexist(conn)
    val["always_open"] = list(names)
    conn.execute(
        "INSERT INTO settings(key,value_json,updated_utc) VALUES(?,?,?) "
        "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_utc=excluded.updated_utc",
        (COEXIST_KEY, json.dumps(val), now()),
    )
    _changed(conn, "coexist.always_open")
    if not names:
        return Result(
            True, "always-open list cleared: any other app using the microphone pauses hands-free listening"
        )
    return Result(
        True,
        f"always-open: {', '.join(names)}. Their idle microphone stream no longer pauses hands-free listening; "
        "trade-off: Jarvis hears you while you dictate to them, so do not say the wake phrase then. "
        "Restart the voice daemon to apply.",
    )


def set_enabled(conn: sqlite3.Connection, on: bool) -> Result:
    val = load_native(conn)
    val["enabled"] = on
    _save_native(conn, val)
    audit(conn, "user", "voice.enabled" if on else "voice.disabled", outcome="ok")
    return Result(
        True, "voice enabled" if on else "voice disabled: the daemon stays muted until `pa voice enable`"
    )


def set_value(conn: sqlite3.Connection, key: str, value: str, *, voices_file: Path | None = None) -> Result:
    key = key.strip().lower()
    v = value.strip()
    native = load_native(conn)
    if key == "wake-phrase":
        try:
            phrase = clean_wake_phrase(v)
        except ValueError as e:
            return Result(False, str(e))
        _put_voice(conn, wake_phrase=phrase)
        _changed(conn, "wake_phrase")
        return Result(True, f"wake phrase set to: {phrase}" if phrase else "wake phrase cleared")
    if key == "mode":
        m = {"hands-free": "handsfree", "handsfree": "handsfree", "push-to-talk": "ptt", "ptt": "ptt"}.get(
            v.lower()
        )
        if m is None:
            return Result(False, "mode is hands-free or push-to-talk")
        _put_voice(conn, mode=m)
        native["mode"] = m
        _save_native(conn, native)
        _changed(conn, "mode")
        note = ""
        if m == "handsfree":
            from personal_assistant.memory.store import SettingsStore

            if not SettingsStore(conn).get_sync().voice.wake_phrase:
                note = ' (no wake phrase yet: pa voice set wake-phrase "hey jarvis")'
        return Result(True, f"mode set to {'hands-free' if m == 'handsfree' else 'push-to-talk'}{note}")
    if key == "spoken-approval":
        mode = {"yes": "yes", "code": "standard"}.get(v.lower())
        if mode is None:
            return Result(False, "spoken-approval is yes or code")
        from personal_assistant.agent.voice_approval import load_settings, save_settings

        cur = load_settings(conn).model_copy(update={"mode": mode})
        save_settings(conn, cur, now())
        audit(conn, "user", "approval.settings_changed", outcome="ok", detail=cur.model_dump())
        return Result(
            True,
            'spoken approval: "yes" approves the newest card you asked for; what cannot be undone is asked twice'
            if mode == "yes"
            else 'spoken approval: "yes" for small things, "confirm" plus a two-word code for the rest',
        )
    if key == "headphones":
        on = {"on": True, "yes": True, "off": False, "no": False}.get(v.lower())
        if on is None:
            return Result(False, "headphones is on or off")
        native["headphones"] = "yes" if on else "no"
        _save_native(conn, native)
        _put_voice(conn, barge_in=on)  # talking over the assistant interrupts it, only with headphones
        _changed(conn, "headphones", "barge_in")
        return Result(
            True,
            "headphones on: you can interrupt the assistant by talking"
            if on
            else "headphones off: the mic is muted while the assistant speaks (no barge-in on speakers)",
        )
    if key == "voice":
        if not safe_voice_name(v) or v not in FEMALE_VOICES:
            return Result(False, f"voice must be one of: {', '.join(FEMALE_VOICES)}")
        names = installed_kokoro_voices(voices_file if voices_file is not None else default_voices_file())
        if names is None:
            return Result(False, PIPER_NOTE)
        if v not in names:
            return Result(False, f"{v} is not in the installed Kokoro voices file")
        _put_voice(conn, voice=v)
        _changed(conn, "voice")
        return Result(True, f"voice set to {v}")
    if key == "cues":
        if v.lower() not in CUE_MODES:
            return Result(False, "cues is off or soft")
        native["cues"] = v.lower()
        _save_native(conn, native)
        _changed(conn, "cues")
        return Result(True, f"cues {v.lower()} (never in quiet hours)")
    if key == "quiet-hours":
        try:
            window = parse_quiet_hours(v)
        except ValueError as e:
            return Result(False, str(e))
        native["quiet_hours"] = "off" if window is None else v
        _save_native(conn, native)
        _changed(conn, "quiet_hours")
        return Result(True, f"quiet hours {native['quiet_hours']}")
    if key == "wake-model":
        if v.lower() in ("off", "none", ""):
            native.pop("wake_model", None)
            _save_native(conn, native)
            _changed(conn, "wake_model")
            back = (
                "the pinned 'hey jarvis' model"
                if native.get("wake_engine") == "acoustic"
                else "text wake check"
            )
            return Result(True, f"your acoustic wake model is off ({back})")
        p = Path(v).expanduser()
        if p.suffix not in (".onnx", ".tflite") or not p.is_absolute():
            return Result(False, "give the absolute path to your own .onnx or .tflite wake model (see docs)")
        if not p.is_file():
            return Result(False, "that wake model file does not exist")
        native["wake_model"] = str(p)
        _save_native(conn, native)
        _changed(conn, "wake_model")
        return Result(True, "acoustic wake model set (needs the optional openwakeword package)")
    if key == "wake-engine":
        eng = v.lower()
        if eng not in WAKE_ENGINES:
            return Result(False, "wake-engine is text or acoustic")
        native["wake_engine"] = eng
        _save_native(conn, native)
        _changed(conn, "wake_engine")
        if eng == "text":
            return Result(True, "wake engine: text check (every speech segment is transcribed)")
        if native.get("wake_model"):
            return Result(True, "wake engine: acoustic, with your own model (wake-model)")
        from personal_assistant.memory.store import SettingsStore

        phrase = (SettingsStore(conn).get_sync().voice.wake_phrase or "").strip().lower()
        note = "" if phrase == PINNED_WAKE_PHRASE else (
            f"; NOTE: it only hears '{PINNED_WAKE_PHRASE}' (your phrase: {phrase or 'not set'}), "
            f'set it with: pa voice set wake-phrase "{PINNED_WAKE_PHRASE}"')  # fmt: skip
        return Result(
            True,
            f"wake engine: acoustic 'hey jarvis' (needs: pa models fetch {PINNED_WAKE_MODEL}){note}. "
            + PINNED_WAKE_LICENCE,
        )
    if key == "wake-threshold":
        try:
            th = float(v)
        except ValueError:
            th = -1.0
        if not 0.05 <= th <= 0.99:
            return Result(
                False,
                "wake-threshold is a number from 0.05 to 0.99 (default 0.5; higher = fewer false wakes)",
            )
        native["wake_threshold"] = th
        _save_native(conn, native)
        _changed(conn, "wake_threshold")
        return Result(True, f"acoustic wake threshold {th:g}")
    if key == "coexist":
        parts = v.split(None, 1)
        if not parts or parts[0].lower().replace("_", "-") != "always-open":
            return Result(False, COEXIST_USAGE)
        try:
            names = parse_tool_names(parts[1] if len(parts) > 1 else "")
        except ValueError as e:
            return Result(False, f"{e}. {COEXIST_USAGE}")
        return set_always_open(conn, names)
    return Result(False, f"unknown setting; one of: {', '.join(SETTABLE)}")


def voices_report(voices_file: Path | None, *, current: str) -> list[str]:
    names = installed_kokoro_voices(voices_file)
    if names is None:
        return [PIPER_NOTE]
    female = [v for v in FEMALE_VOICES if v in names]
    out = ["Kokoro voices (female allowlist):"]
    for v in female:
        tags = [t for t, on in (("default", v == DEFAULT_VOICE), ("fallback", v == FALLBACK_VOICE),
                                ("current", v == current)) if on]  # fmt: skip
        out.append(f"  {v}" + (f"  ({', '.join(tags)})" if tags else ""))
    if DEFAULT_VOICE not in names:
        out.append(f"  note: the default {DEFAULT_VOICE} is missing; {FALLBACK_VOICE} is used")
    others = [v for v in names if v not in FEMALE_VOICES]
    if others:
        out.append(f"Other installed Kokoro voices (not selectable here): {len(others)}")
    out.append(KOKORO_LICENCE)
    return out


def status_report(conn: sqlite3.Connection, daemon: dict[str, Any]) -> list[str]:
    from personal_assistant.memory.store import SettingsStore

    vs = SettingsStore(conn).get_sync().voice
    nat = load_native(conn)
    out = [
        f"voice: {'enabled' if nat.get('enabled', True) else 'DISABLED'}",
        f"mode: {'hands-free' if vs.mode == 'handsfree' else 'push-to-talk'}",
        f"wake phrase: {vs.wake_phrase or 'not set'}",
        f"wake engine: {_engine_label(nat)}",
        f"headphones: {nat.get('headphones', 'auto')}  barge-in: {'on' if vs.barge_in else 'off'}",
        f"voice: {vs.voice}",
        f"cues: {nat.get('cues', 'off')}  quiet hours: {nat.get('quiet_hours', DEFAULT_QUIET_HOURS)}",
    ]
    if daemon.get("ok"):
        out.append(
            f"daemon: {str(daemon.get('phase', daemon.get('state', '?'))).upper()}"
            + (f" ({daemon['phase_reason']})" if daemon.get("phase_reason") else "")
            + f"  mic_ok={daemon.get('mic_ok')} connected={daemon.get('connected')}"
        )
        if daemon.get("last_error"):
            out.append(f"last error: {daemon['last_error']}")
    else:
        out.append("daemon: not running (start it: pa voice, or the user service)")
    return out


def _engine_label(nat: dict[str, Any]) -> str:
    eng = nat.get("wake_engine") or ("acoustic" if nat.get("wake_model") else "text")
    if eng != "acoustic":
        return "text check"
    if nat.get("wake_model"):
        return "acoustic (your model)"
    return f"acoustic 'hey jarvis' (threshold {nat.get('wake_threshold', 0.5)})"
