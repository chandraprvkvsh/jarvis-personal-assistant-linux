"""Settings read from the saved database, best effort and cached for a few seconds.

The wake phrase must come from here, not from a testing: while the announcer waits for a spoken answer
it blanks `session.settings.wake_phrase`, and that must not switch the stripping off.
"""

from __future__ import annotations

import time

from personal_assistant.voice.speak.settings import SpeechSettings, load_speech_settings

_TTL_S = 5.0
_cache: dict[str, tuple[float, object]] = {}


def _db() -> object | None:
    from personal_assistant import paths
    from personal_assistant.data.db import connect

    if not paths.db_path().exists():
        return None
    return connect(paths.db_path())


def stored_wake_phrase() -> str | None:
    """The wake phrase in the saved settings (None when unset or unreadable)."""
    hit = _cache.get("wake")
    if hit and time.monotonic() - hit[0] < _TTL_S:
        return hit[1]  # type: ignore[return-value]
    val: str | None = None
    try:
        from personal_assistant.memory.store import SettingsStore

        conn = _db()
        if conn is not None:
            try:
                val = SettingsStore(conn).get_sync().voice.wake_phrase or None  # type: ignore[arg-type]
            finally:
                conn.close()  # type: ignore[attr-defined]
    except Exception:
        val = None
    _cache["wake"] = (time.monotonic(), val)
    return val


def stored_privacy_mode() -> bool:
    """Announcer privacy mode (guests present) from the saved settings. Fails closed: unreadable = on."""
    hit = _cache.get("privacy")
    if hit and time.monotonic() - hit[0] < 2.0:
        return bool(hit[1])
    val = True
    try:
        from personal_assistant.announce.store import load_settings

        conn = _db()
        if conn is None:
            val = False  # no database yet: nothing is saved, so no privacy mode was ever turned on
        else:
            try:
                val = bool(load_settings(conn).privacy_mode)  # type: ignore[arg-type]
            finally:
                conn.close()  # type: ignore[attr-defined]
    except Exception:
        val = True
    _cache["privacy"] = (time.monotonic(), val)
    return val


def stored_speech_settings() -> SpeechSettings:
    try:
        conn = _db()
        if conn is None:
            return SpeechSettings()
        try:
            return load_speech_settings(conn)  # type: ignore[arg-type]
        finally:
            conn.close()  # type: ignore[attr-defined]
    except Exception:
        return SpeechSettings()


def clear_cache() -> None:
    _cache.clear()
