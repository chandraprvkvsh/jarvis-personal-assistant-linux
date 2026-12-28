"""Glue between the digest and the announcer: when it is due, its key (once per local day), its Candidate."""

from __future__ import annotations

from datetime import datetime, time, timedelta, tzinfo
from typing import TYPE_CHECKING

from personal_assistant.announce.models import Candidate

if TYPE_CHECKING:
    from personal_assistant.proactive.digest import Digest
from personal_assistant.proactive.policy import local_day

KIND = "proactive.digest"
REPLACED_KINDS = frozenset(
    {"briefing.spoken", "briefing.daily"}
)  # the older morning briefings: there is ONE digest
REPLACED_REASON = "replaced by the daily digest"


def key_for(now: float, tz: tzinfo) -> str:
    """One announcement row per local day: the primary key is what makes delivery idempotent across restarts."""
    return f"{KIND}:{local_day(now, tz)}"


def is_due(now: float, tz: tzinfo, digest_time: str) -> bool:
    h, _, m = digest_time.partition(":")
    local = datetime.fromtimestamp(now, tz)
    return local.hour * 60 + local.minute >= int(h) * 60 + int(m)


def end_of_day(now: float, tz: tzinfo) -> float:
    """Next local midnight: after that the digest is stale and is never spoken."""
    d = datetime.fromtimestamp(now, tz).date() + timedelta(days=1)
    return datetime.combine(d, time(0, 0), tzinfo=tz).timestamp()


def candidate(d: Digest, now: float, tz: tzinfo) -> Candidate:
    return Candidate(
        key=key_for(now, tz), kind=KIND, importance=2, line=d.text, generic_line=d.generic_text, due_utc=now,
        expires_utc=end_of_day(now, tz), names=d.has_names or d.has_private,
        payload={"day": d.day, "words": d.word_count, "rituals": list(d.ritual_ids)},
    )  # fmt: skip
