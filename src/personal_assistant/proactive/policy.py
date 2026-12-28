"""Proactive policy as PURE functions: priorities, the verdict for one nudge, stale drop, the collapsed line.

P0  owner-set reminders and emergencies (safety, system errors): never counted against the budget
P1  things with a deadline today   P2  useful updates   P3  suggestions and nice-to-know
Rules, first match wins: stale (valid_until passed) -> drop | emergency -> deliver | quiet hours -> hold (a user-set
reminder becomes a silent notification, never speech) | P0 -> deliver | day budget spent -> wait for the digest | deliver.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, tzinfo
from enum import IntEnum, StrEnum

from personal_assistant.proactive import templates


class Priority(IntEnum):
    P0 = 0
    P1 = 1
    P2 = 2
    P3 = 3


class Verdict(StrEnum):
    DELIVER = "deliver"
    DELIVER_SILENT = "deliver_silent"  # a user-set reminder in quiet hours: notification only
    HOLD_QUIET = "hold_quiet"  # waits for the end of quiet hours, then joins one collapsed line
    HOLD_BUDGET = "hold_budget"  # the day's budget is spent: waits for the daily digest
    DROP_STALE = "drop_stale"  # past its valid_until: never read out late


@dataclass(frozen=True)
class Nudge:
    key: str
    priority: Priority
    emergency: bool = False  # P0 safety / system error: passes quiet hours too
    valid_until: float | None = None  # epoch seconds; None = does not go stale


# announcer kind -> priority. Unknown kinds are P2: nothing unlisted can ever be P0.
KIND_PRIORITY: dict[str, Priority] = {
    "reminder.due": Priority.P0, "system.error": Priority.P0, "safety.alert": Priority.P0,
    "approval.pending": Priority.P1, "deadline.application": Priority.P1, "plan.checkin": Priority.P1, "assist.focus_soon": Priority.P1,
    "focus.limit": Priority.P2, "followup.overdue": Priority.P2, "assist.overdue": Priority.P2, "routine.result": Priority.P2,
    "briefing.daily": Priority.P2, "briefing.spoken": Priority.P2,
    "pace.gym": Priority.P3, "pace.outreach": Priority.P3, "suggest.tomorrow": Priority.P3,
    "health.nudge": Priority.P3, "wellbeing.nudge": Priority.P3,
}  # fmt: skip
EMERGENCY_KINDS = frozenset({"system.error", "safety.alert"})


def priority_of_kind(kind: str) -> Priority:
    return KIND_PRIORITY.get(kind, Priority.P2)


def local_day(now: float, tz: tzinfo) -> str:
    """The user's calendar day. Budgets reset on this, never on a 24 h window (DST days are 23 or 25 hours long)."""
    return datetime.fromtimestamp(now, tz).date().isoformat()


def is_stale(n: Nudge, now: float) -> bool:
    return n.valid_until is not None and now > n.valid_until


def drop_stale(nudges: Iterable[Nudge], now: float) -> tuple[list[Nudge], list[Nudge]]:
    """(still valid, dropped)."""
    fresh: list[Nudge] = []
    stale: list[Nudge] = []
    for n in nudges:
        (stale if is_stale(n, now) else fresh).append(n)
    return fresh, stale


def decide_nudge(
    n: Nudge, *, now: float, quiet: bool, used_today: int, budget: int, counted: bool = False
) -> Verdict:
    if is_stale(n, now):
        return Verdict.DROP_STALE
    if n.emergency and n.priority is Priority.P0:
        return Verdict.DELIVER
    if quiet:
        return Verdict.DELIVER_SILENT if n.priority is Priority.P0 else Verdict.HOLD_QUIET
    if n.priority is Priority.P0 or counted:
        return Verdict.DELIVER
    if used_today >= budget:
        return Verdict.HOLD_BUDGET
    return Verdict.DELIVER


def collapse_line(count: int) -> str:
    """One line for a whole quiet-hours backlog."""
    if count <= 0:
        return ""
    return templates.HELD_OVERNIGHT_ONE if count == 1 else templates.HELD_OVERNIGHT_MANY.format(n=count)


HELD_REASON = (
    "held for the daily digest"  # the announcement row's reason; the digest counts these for "what changed"
)
QUIET_REASON = "held in quiet hours"
STALE_REASON = "stale: past its valid_until, dropped"
