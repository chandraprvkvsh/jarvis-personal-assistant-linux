"""Speech settings that live outside contracts/ (settings table, key 'speech'), like `ops_baseline`."""

from __future__ import annotations

import sqlite3

from pydantic import BaseModel, Field

SETTINGS_KEY = "speech"


class SpeechSettings(BaseModel):
    short_answers: bool = True  # trim voice answers to 3 sentences / ~60 words
    max_sentences: int = Field(default=3, ge=1, le=10)
    max_words: int = Field(default=60, ge=10, le=300)
    filler: bool = True  # "One moment." / "Still working." / long-wait phrase on the model path
    readback_low_confidence: bool = (
        True  # "Did you say: ...?" before WRITE intents that were not heard clearly (on)
    )
    readback_logprob: float = (
        -0.6
    )  # avg_logprob below this counts as low confidence (clear speech ends at -0.5)
    # speech this little above the room's noise is unclear however sure the recogniser sounds: at 5 dB it wrote
    # "phones are under a new keyboard" for "at four to order a new keyboard", with an ordinary score
    readback_noise_db: float = 10.0
    readback_compression: float = 2.4  # compression_ratio above this counts as low confidence
    no_speech_prob: float = 0.6  # above this the transcript is probably not speech


def load_speech_settings(conn: sqlite3.Connection | None) -> SpeechSettings:
    if conn is None:
        return SpeechSettings()
    try:
        row = conn.execute("SELECT value_json FROM settings WHERE key=?", (SETTINGS_KEY,)).fetchone()
        return SpeechSettings.model_validate_json(row[0]) if row else SpeechSettings()
    except Exception:
        return SpeechSettings()
