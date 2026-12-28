"""Coexistence settings: the optional `voice.coexist` settings key (read-only here), defaults below.

Patterns are case-insensitive substrings matched against a PipeWire stream's application name, process binary, node
name and the owning process's command line (that is how Vocalinux, whose stream is just "PipeWire ALSA [python3.12]",
is recognised: its command line contains "vocalinux").
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field, fields
from typing import Any

SETTINGS_KEY = "voice.coexist"


def _strs(v: Any, default: tuple[str, ...]) -> tuple[str, ...]:
    if isinstance(v, (list, tuple)) and all(isinstance(x, str) for x in v):
        return tuple(x.lower() for x in v if x)
    return default


def _num(v: Any, default: float, lo: float, hi: float) -> float:
    if isinstance(v, (int, float)) and not isinstance(v, bool) and lo <= v <= hi:
        return float(v)
    return default


@dataclass(frozen=True)
class CoexistConfig:
    enabled: bool = True
    # Other tools whose live microphone capture makes the wake/hands-free listener yield.
    yield_to: tuple[str, ...] = ("vocalinux", "jarvis")
    # Tools that keep a capture stream open while idle (Vocalinux does, observed): their stream alone is NOT counted.
    always_open: tuple[str, ...] = ()
    # Playback streams that count as "someone else is speaking".
    speech_patterns: tuple[str, ...] = (
        "espeak",
        "jarvis",
        "vocalinux",
        "spd-say",
        "speech-dispatcher",
        "pw-play",
    )
    min_free_vram_mb: int = 1500
    release_vram_mb: int = 400
    vram_poll_s: int = 60
    heat_pause_c: float = (
        92.0  # wake listening pauses above this (never below 90 by default); spoken at most once per 10 min
    )
    heat_resume_c: float = 80.0
    other_wake_words: tuple[str, ...] = field(default=("linux", "jarvis"))

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> CoexistConfig:
        d = d if isinstance(d, dict) else {}
        base = cls()
        pause = _num(d.get("heat_pause_c"), base.heat_pause_c, 60, 105)
        resume = _num(d.get("heat_resume_c"), base.heat_resume_c, 40, 100)
        if resume >= pause:  # no hysteresis would flap: keep the defaults
            pause, resume = base.heat_pause_c, base.heat_resume_c
        free = int(_num(d.get("min_free_vram_mb"), base.min_free_vram_mb, 200, 64000))
        rel = int(_num(d.get("release_vram_mb"), base.release_vram_mb, 100, 64000))
        if rel >= free:
            free, rel = base.min_free_vram_mb, base.release_vram_mb
        return cls(
            enabled=d.get("enabled") is not False,
            yield_to=_strs(d.get("yield_to"), base.yield_to),
            always_open=_strs(d.get("always_open"), base.always_open),
            speech_patterns=_strs(d.get("speech_patterns"), base.speech_patterns),
            min_free_vram_mb=free,
            release_vram_mb=rel,
            vram_poll_s=int(_num(d.get("vram_poll_s"), base.vram_poll_s, 5, 3600)),
            heat_pause_c=pause,
            heat_resume_c=resume,
            other_wake_words=_strs(d.get("other_wake_words"), base.other_wake_words),
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            f.name: (list(v) if isinstance(v := getattr(self, f.name), tuple) else v) for f in fields(self)
        }


def load_config() -> CoexistConfig:
    """Read the `voice.coexist` key without writing; defaults on any problem."""
    try:
        from personal_assistant import paths

        db = paths.db_path()
        if not db.exists():
            return CoexistConfig()
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=2)
        try:
            row = con.execute("SELECT value_json FROM settings WHERE key=?", (SETTINGS_KEY,)).fetchone()
        finally:
            con.close()
        return CoexistConfig.from_dict(json.loads(row[0]) if row else None)
    except Exception:
        return CoexistConfig()
