"""Crisis turns in the conversation history.

The card says "This message was not sent to the assistant model". That has to stay true for every LATER request too:
- the crisis text itself is never stored: the user row holds `CRISIS_PLACEHOLDER` (the ids-only `crisis.shown` audit
  row, agent/crisis_audit.py, records that a card was shown);
- the placeholder row, the card's system note and the keep-talking yes/no with its fixed answer are tagged with the
  `CRISIS` marker in `messages.categories`;
- every replay to a model (planner and advice history, the rolling summariser) skips tagged rows (`NOT_CRISIS_SQL`).
  An unknown category is also always denied by `ConsentStore.denies`, so a reader that forgets the filter replays the
  generic placeholder, never the text (defence in depth).
The user's transcript (GET /api/v1/conversations/<id>/messages) shows the placeholder and the card note; the live card
is drawn from the turn's own `crisis` event, never from the database.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from personal_assistant.security.consent import decode_cats

CRISIS = "crisis"  # the marker in messages.categories (not a consent category: always denied)
CRISIS_PLACEHOLDER = "[a private message was handled locally]"
CRISIS_CATS = json.dumps([CRISIS])
# SQL fragment for `messages` readers that build model input (the marker is stored exactly as CRISIS_CATS)
NOT_CRISIS_SQL = "(categories IS NULL OR categories != '" + CRISIS_CATS.replace("'", "''") + "')"
# messages the user later called a password. They stay in the transcript and are never replayed to a model.
SECRET = "secret"
SECRET_CATS = json.dumps([SECRET])
NOT_CRISIS_SQL += " AND (categories IS NULL OR categories != '" + SECRET_CATS + "')"
# a forgotten memory was still answered from the chat, and offered to be saved again. Deleting a memory records
# the newest message id (memory/store.py); nothing up to it is replayed to a model. The transcript keeps every message.
FORGET_FLOOR_KEY = "history_forget_floor"
NOT_CRISIS_SQL += (
    " AND id > COALESCE((SELECT CAST(value_json AS INTEGER) FROM settings WHERE key='"
    + FORGET_FLOOR_KEY
    + "'), 0)"
)


def is_secret(raw: str | None) -> bool:
    """The stored tags hold the password marker, alone or among others."""
    return SECRET in decode_cats(raw)


def keep_hold(old: str | None, new: str) -> str:
    """The tags to store when a row tagged `old` is tagged `new`: a crisis or password hold is never replaced by an
    ordinary tag, and is stored alone, the exact form NOT_CRISIS_SQL reads. Crisis wins over password."""
    tags = {*decode_cats(old), *decode_cats(new)}
    if CRISIS in tags:
        return CRISIS_CATS
    return SECRET_CATS if SECRET in tags else new


def held_secrets(rows: Iterable[Any]) -> list[str]:
    """The texts of the (content, categories) rows that the user later called a password."""
    return [said for r in rows if is_secret(r[1]) and (said := str(r[0]).strip())]


__all__ = [
    "CRISIS",
    "CRISIS_CATS",
    "CRISIS_PLACEHOLDER",
    "FORGET_FLOOR_KEY",
    "NOT_CRISIS_SQL",
    "SECRET_CATS",
    "held_secrets",
    "is_secret",
    "keep_hold",
]
