"""Announcer data types and settings (builder N). Settings live in their own `settings` keys, not in contracts/."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field

SETTINGS_KEY = "announcer"
STATE_KEY = "announcer_state"

# state machine values (match the CHECK in the migration)
PENDING, SPOKEN, NOTIFIED, QUEUED = "pending", "spoken", "notified", "queued"
ACKED, SNOOZED, MUTED, EXPIRED, SUPPRESSED = "acked", "snoozed", "muted", "expired", "suppressed"
STATES = (PENDING, SPOKEN, NOTIFIED, QUEUED, ACKED, SNOOZED, MUTED, EXPIRED, SUPPRESSED)
TERMINAL = frozenset({SPOKEN, NOTIFIED, ACKED, SNOOZED, MUTED, EXPIRED, SUPPRESSED})

# kind -> (spoken label for digests, default switch)
KINDS: dict[str, tuple[str, bool]] = {
    "reminder.due": ("reminder", True),
    "plan.checkin": ("time block", True),
    "assist.focus_soon": ("focus block soon", True),  # 5 minutes before a focus block
    "assist.overdue": ("overdue check-in", True),  # once per high-priority task overdue 2 days
    "focus.limit": ("focus limit", True),
    "pace.gym": ("gym suggestion", True),
    "pace.outreach": ("outreach suggestion", True),
    "followup.overdue": ("follow-up digest", True),
    "deadline.application": ("application deadline", True),
    "briefing.daily": ("briefing", True),
    "briefing.spoken": ("morning briefing", True),
    "suggest.tomorrow": ("tomorrow suggestion", True),
    "approval.pending": ("approval", True),
    "routine.result": ("routine result", True),
    "health.nudge": ("health reminder", False),  # opt-in, neutral line only
    "wellbeing.nudge": ("wellbeing", False),  # never spoken whatever the switch says
    "digest": ("digest", True),  # internal: queued items spoken once when DND, lock or quiet hours end
    "proactive.digest": ("daily digest", True),  # the ONE daily digest (proactive/): once per local day
    "system.error": ("system alert", True),  # P0 emergency: passes the daily budget and quiet hours
    "safety.alert": ("safety alert", True),  # P0 emergency
}


# kind -> the app it comes from (a flapping sibling app must not be able to talk without limit)
SOURCE_OF: dict[str, str] = {
    "reminder.due": "momentum", "plan.checkin": "momentum", "assist.focus_soon": "momentum", "assist.overdue": "momentum", "focus.limit": "focus_shield",
    "pace.gym": "focus_shield", "pace.outreach": "focus_shield", "followup.overdue": "business_hub",
    "deadline.application": "business_hub", "briefing.daily": "assistant",
    "briefing.spoken": "assistant", "suggest.tomorrow": "momentum", "approval.pending": "assistant",
    "routine.result": "assistant", "health.nudge": "vitalis", "wellbeing.nudge": "wellbeing", "digest": "assistant",
    "proactive.digest": "assistant", "system.error": "assistant", "safety.alert": "assistant",
}  # fmt: skip
SOURCE_PER_HOUR = 4


class Budget(BaseModel):
    min_gap_s: int = Field(default=300, ge=0, le=86400)
    per_hour: int = Field(default=8, ge=0, le=100)
    per_day: int = Field(default=40, ge=0, le=500)
    kind_per_day: int = Field(default=10, ge=1, le=100)  # most per kind per rolling 24 h; learning lowers it


class AnnounceSettings(BaseModel):
    enabled: bool = True
    kinds: dict[str, bool] = Field(default_factory=lambda: {k: v[1] for k, v in KINDS.items()})
    budget: Budget = Field(default_factory=Budget)
    headphones_only_names: bool = True  # names of contacts, orgs and deals are spoken only on headphones
    headphones: Literal["auto", "yes", "no"] = "auto"
    allow_unacked_clients: bool = (
        True  # clients that never send `played`: speak anyway (until every client acks)
    )
    health_neutral: bool = (
        True  # health.* kinds, when enabled, send one neutral notification and nothing spoken
    )
    privacy_mode: bool = False  # guests present: every announcement is generic
    speak_routine_results: bool = False
    speak_balance: bool = False  # weekly Balance counts (startup, rest) in the spoken morning briefing; off
    speak_balance_private: bool = False  # also body and relationship counts; needs speak_balance; off
    suggestions_per_day: int = Field(default=3, ge=0, le=10)
    response_window_s: float = Field(default=6.0, ge=2, le=30)
    meeting_ignore_apps: list[str] = Field(default_factory=list, max_length=20)
    followup_digest_time: str = Field(default="10:00", pattern=r"^\d{2}:\d{2}$")
    pace_time: str = Field(default="18:00", pattern=r"^\d{2}:\d{2}$")

    def kind_on(self, kind: str) -> bool:
        return bool(self.kinds.get(kind, False))


@dataclass(frozen=True)
class Candidate:
    key: str
    kind: str
    importance: int  # 1 notification, 2 chime + spoken if budget, 3 spoken
    line: str  # templated, <= 20 words, may contain names
    generic_line: str  # same event with no names
    due_utc: float
    expires_utc: float | None = None
    privacy: Literal["normal", "health", "mental_health"] = "normal"
    names: bool = False  # `line` contains contact / organisation / deal names
    payload: Mapping[str, Any] = field(default_factory=dict)
    detail: str = ""  # read on "more"; same privacy rules as `line`
    suggestion: bool = False


@dataclass(frozen=True)
class SysState:
    """Desktop state. None means UNKNOWN (probe failed): the policy then fails closed, never open."""

    dnd: bool | None = False
    locked: bool | None = False
    meeting: bool | None = False
    headphones: bool = False  # True only on positive evidence
    other_speech: bool | None = (
        False  # another tool (Jarvis, espeak, Vocalinux) is speaking; None = unknown, queue
    )
    detail: Mapping[str, str] = field(default_factory=dict)  # how each flag was obtained

    @property
    def screen_private(self) -> bool:
        """Known unlocked and no meeting: notifications may show their text."""
        return self.locked is False and self.meeting is False


class Action(StrEnum):
    DROP = "drop"
    EXPIRE = "expire"
    NOTIFY = "notify"
    QUEUE = "queue"
    WAIT = "wait"
    SPEAK = "speak"


@dataclass(frozen=True)
class Decision:
    action: Action
    rule: int  # 1..12, the policy rule that decided
    reason: str
    new_state: str | None = None  # None: leave the row as it is
    chime: bool = False
    generic: bool = False  # use generic_line
    digest: bool = False  # also include in the next digest


@dataclass(frozen=True)
class Facts:
    now: float  # epoch seconds
    local_hour_min: int  # minutes since local midnight
    kill_switch: bool
    settings: AnnounceSettings
    quiet_start: str
    quiet_end: str
    sys: SysState
    turn_active: bool
    wait_since: float | None = None
    spoken_log: tuple[float, ...] = ()  # epoch of each spoken utterance in the last 24 h
    source_spoken: Mapping[str, tuple[float, ...]] = field(default_factory=dict)  # same, per source app
    dnd_until: float = 0.0
    muted_until: Mapping[str, float] = field(default_factory=dict)
    state: str | None = None  # existing row state
    deliveries: int = 0
    last_delivered: float | None = None
    not_before: float | None = None
    suggestions_today: int = 0
    suggestion_cooldown_until: float = 0.0
    kind_spoken: Mapping[str, tuple[float, ...]] = field(
        default_factory=dict
    )  # spoken times per kind, last 24 h
    voice_paused: bool = False  # the user paused Jarvis: nothing is spoken
    kind_caps: Mapping[str, int] = field(default_factory=dict)  # today's learned cap per kind
