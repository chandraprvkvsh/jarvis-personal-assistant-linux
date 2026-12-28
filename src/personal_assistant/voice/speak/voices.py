"""Voice names: the female allowlist and the configured voice (read from settings, never hard-coded)."""

from __future__ import annotations

import re

FEMALE_VOICES = ("af_heart", "af_bella", "bf_emma", "af_sarah", "af_kore")
DEFAULT_VOICE = "af_heart"
_SAFE = re.compile(r"[a-z][a-z0-9_]{1,31}")
_ALIASES = {v.split("_", 1)[1]: v for v in FEMALE_VOICES}  # "emma" -> "bf_emma"


def is_female_voice(name: str) -> bool:
    return name in FEMALE_VOICES


def safe_voice_name(name: str) -> bool:
    return bool(_SAFE.fullmatch(name))


def voice_from_phrase(text: str) -> str | None:
    """'use the Emma voice' / 'switch voice to Bella' -> 'bf_emma' / 'af_bella'; None when it is no such request."""
    t = text.lower().strip().rstrip(".!?")
    m = re.fullmatch(
        r"(?:please\s+)?(?:use|switch to|change to|set)\s+(?:the\s+)?([a-z]+)\s+voice|"
        r"(?:please\s+)?(?:switch|change|set)\s+(?:the\s+)?voice\s+to\s+([a-z_]+)",
        t,
    )
    if not m:
        return None
    word = m.group(1) or m.group(2)
    return _ALIASES.get(word) or (word if word in FEMALE_VOICES else None)


def configured_voice() -> str:
    """The voice in the saved settings; the default when settings cannot be read or hold a bad name."""
    try:
        from personal_assistant import paths
        from personal_assistant.data.db import connect
        from personal_assistant.memory.store import SettingsStore

        if not paths.db_path().exists():
            return DEFAULT_VOICE
        name = SettingsStore(connect(paths.db_path())).get_sync().voice.voice
    except Exception:
        return DEFAULT_VOICE
    return name if safe_voice_name(name) else DEFAULT_VOICE
