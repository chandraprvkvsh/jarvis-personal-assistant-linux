"""Shared types for rituals: the prompt dataclass the proactive digest consumes, settings, errors, input hygiene."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

_HHMM = re.compile(r"([01]\d|2[0-3]):[0-5]\d")
__all__ = [
    "MEDICAL_NOTE",
    "PRIVATE",
    "RitualError",
    "RitualNotFound",
    "RitualPrompt",
    "RitualSettings",
    "SETTINGS_KEY",
    "clean_text",
    "clean_category",
]

SETTINGS_KEY = "rituals"
MEDICAL_NOTE = "This is not a medical assessment."
PRIVATE = frozenset({"health", "relationship"})
CATEGORIES = ("health", "relationship", "startup", "finance", "general")


class RitualError(ValueError):
    """A refused input. The message is written by us and never echoes what the user typed."""


class RitualNotFound(RitualError):
    """The id the user named does not exist."""


@dataclass(frozen=True)
class RitualPrompt:
    """One thing that is due today. STABLE: the proactive-digest agent depends on these five fields."""

    kind: str  # e.g. "weekly_review", "decision.review", "relationship.digest", "recovery.gap"
    text: str  # already redacted for `category` (generic wording unless the user turned speak_private on)
    priority: int  # 1 (low) .. 3 (high)
    category: str  # consent category of what the text is about
    id: str  # stable id for dedupe


class RitualSettings(BaseModel):
    """Owner-set switches. Recovery thresholds have no default: the user must choose them."""

    model_config = ConfigDict(extra="forbid")

    weekly_review_enabled: bool = True
    review_weekday: int = Field(default=4, ge=0, le=6)  # Monday=0; the prompt runs from this day to Sunday
    daily_prompt_cap: int = Field(default=3, ge=0, le=10)
    speak_private: bool = (
        False  # relationship/health wording may appear in prompts that get spoken or notified
    )
    date_lead_days: int = Field(default=3, ge=0, le=14)
    appreciation_enabled: bool = False
    appreciation_weekday: int = Field(default=6, ge=0, le=6)
    recovery_enabled: bool = False
    recovery_after_hour: int | None = Field(default=None, ge=0, le=23)
    recovery_max_days: int | None = Field(default=None, ge=2, le=30)
    evening_enabled: bool = False  # the evening review prompt: off until the user turns it on
    evening_time: str = "21:00"  # local HH:MM; quiet hours still apply

    @field_validator("evening_time")
    @classmethod
    def _evening_hhmm(cls, v: str) -> str:
        if not isinstance(v, str) or not _HHMM.fullmatch(v):
            raise ValueError("evening_time must be HH:MM (24 hour)")
        return v


# Control characters, DEL/C1, zero-width and bidi controls, line/paragraph separators, BOM.
_BAD = re.compile("[\x00-\x08\x0b-\x1f\x7f-\x9f\u200b-\u200f\u2028-\u202e\u2060-\u206f\ufeff]")


def clean_text(value: Any, limit: int, field: str) -> str:
    """NFC, control and bidi characters replaced by spaces, whitespace collapsed. Empty or too long is refused."""
    if not isinstance(value, str):
        raise RitualError(f"{field} must be text")
    if len(value) > limit * 8:  # refuse before doing any work on a huge string
        raise RitualError(f"{field} is too long (at most {limit} characters)")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        raise RitualError(f"{field} contains characters that cannot be stored") from None
    text = " ".join(_BAD.sub(" ", unicodedata.normalize("NFC", value)).split())
    if not text:
        raise RitualError(f"{field} must not be empty")
    if len(text) > limit:
        raise RitualError(f"{field} is too long (at most {limit} characters)")
    return text


def clean_category(
    value: str | None,
    default: str,
    allowed: tuple[str, ...] = ("general", "startup", "relationship", "health"),
) -> str:
    cat = default if value is None else value
    if cat not in allowed:
        raise RitualError(f"category must be one of: {', '.join(allowed)}")
    return cat
