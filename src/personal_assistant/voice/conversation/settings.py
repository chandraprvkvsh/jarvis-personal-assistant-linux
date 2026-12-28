"""Conversation settings (settings table, key 'conversation'), like voice/speak/settings.py's 'speech'."""

from __future__ import annotations

import sqlite3
from typing import Literal

from pydantic import BaseModel, Field

SETTINGS_KEY = "conversation"


class ConversationSettings(BaseModel):
    # after an answer that invites a reply, the mic stays open this long without the wake phrase; 0 turns it off
    followup_s: float = Field(default=6.0, ge=0.0, le=30.0)
    # the session ends after this many follow-up windows pass with nothing said
    idle_windows: int = Field(default=2, ge=1, le=5)
    # "Anything else?" after an answer: never, once per session after a change was made, or after every answer
    anything_else: Literal["never", "after_actions", "always"] = "after_actions"
    sentence_pause_ms: int = Field(default=120, ge=0, le=800)  # silence between spoken sentences
    volume: float = Field(default=1.0, ge=0.3, le=2.0)  # output gain (louder / quieter adjust it per session)
    earcons: Literal["off", "soft"] = (
        "soft"  # follow-up open / listening ends / approval needed / error tones
    )
    # optional Kokoro voice mix for slight warmth, e.g. "af_heart*0.8+af_bella*0.2" (None: the plain voice)
    warmth: str | None = None
    max_not_caught: int = Field(
        default=2, ge=1, le=5
    )  # "I didn't catch that" this many times, then suggest typing


def load_conversation_settings(conn: sqlite3.Connection | None) -> ConversationSettings:
    if conn is None:
        return ConversationSettings()
    try:
        row = conn.execute("SELECT value_json FROM settings WHERE key=?", (SETTINGS_KEY,)).fetchone()
        return ConversationSettings.model_validate_json(row[0]) if row else ConversationSettings()
    except Exception:
        return ConversationSettings()


def save_conversation_settings(conn: sqlite3.Connection, s: ConversationSettings) -> None:
    from datetime import UTC, datetime

    conn.execute(
        "INSERT INTO settings(key,value_json,updated_utc) VALUES(?,?,?) "
        "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_utc=excluded.updated_utc",
        (SETTINGS_KEY, s.model_dump_json(), datetime.now(UTC).isoformat()),
    )
    conn.commit()


def stored_conversation_settings() -> ConversationSettings:
    """The saved settings from the assistant DB; defaults when there is none or it cannot be read."""
    try:
        from personal_assistant import paths
        from personal_assistant.data.db import connect

        if not paths.db_path().exists():
            return ConversationSettings()
        conn = connect(paths.db_path())
        try:
            return load_conversation_settings(conn)
        finally:
            conn.close()
    except Exception:
        return ConversationSettings()
