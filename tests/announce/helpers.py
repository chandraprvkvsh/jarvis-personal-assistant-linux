# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
from __future__ import annotations

from dataclasses import replace
from typing import Any

from personal_assistant.announce.models import AnnounceSettings, Candidate, Facts, SysState

NOON = 1_800_000_000.0  # an arbitrary epoch; the policy only compares numbers


def cand(**kw: Any) -> Candidate:
    base: dict[str, Any] = dict(
        key="momentum.reminder:1:100",
        kind="reminder.due",
        importance=3,
        line="Reminder: call mum.",
        generic_line="You have a reminder.",
        due_utc=NOON,
        expires_utc=NOON + 6 * 3600,
    )
    base.update(kw)
    return Candidate(**base)


def facts(**kw: Any) -> Facts:
    base: dict[str, Any] = dict(
        now=NOON + 5,
        local_hour_min=12 * 60,
        kill_switch=False,
        settings=AnnounceSettings(),
        quiet_start="22:00",
        quiet_end="07:00",
        sys=SysState(),
        turn_active=False,
    )
    base.update(kw)
    return Facts(**base)


def with_settings(f: Facts, **kw: Any) -> Facts:
    return replace(f, settings=f.settings.model_copy(update=kw))
