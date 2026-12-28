# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
"""Interruption budget, quiet hours, P0 pass-through and stale drop, all on fake clocks (no real time, no model)."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from personal_assistant.data.db import connect
from personal_assistant.proactive.gate import ProactiveGate
from personal_assistant.proactive.policy import (
    Nudge,
    Priority,
    Verdict,
    collapse_line,
    drop_stale,
    priority_of_kind,
)
from personal_assistant.proactive.settings import ProactiveSettings, load_settings, save_settings

IST = ZoneInfo("Asia/Kolkata")
NY = ZoneInfo("America/New_York")


def ts(tz, y, mo, d, h, mi=0):
    return datetime(y, mo, d, h, mi, tzinfo=tz).timestamp()


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


@pytest.fixture
def conn(tmp_path):
    return connect(tmp_path / "a.db")


def gate(conn, tz, now, budget=5):
    save_settings(conn, ProactiveSettings(budget_per_day=budget), int(now))
    return ProactiveGate(conn, Clock(now), tz)


def nudge(key, prio=Priority.P2, **kw):
    return Nudge(key=key, priority=prio, **kw)


def test_default_budget_is_five_and_digest_is_off(conn):
    s = load_settings(conn)
    assert s.budget_per_day == 5 and s.digest_enabled is False and s.digest_time == "08:30"


def test_sixth_unsolicited_announcement_waits_for_the_digest(conn):
    now = ts(IST, 2026, 12, 10, 10)
    g = gate(conn, IST, now)
    assert [g.admit(nudge(f"k{i}"), now=now + i * 600, quiet=False) for i in range(5)] == [
        Verdict.DELIVER
    ] * 5
    assert g.admit(nudge("k5"), now=now + 3600, quiet=False) is Verdict.HOLD_BUDGET


def test_same_key_is_counted_once(conn):
    now = ts(IST, 2026, 12, 10, 10)
    g = gate(conn, IST, now, budget=1)
    assert g.admit(nudge("a"), now=now, quiet=False) is Verdict.DELIVER
    assert g.admit(nudge("a"), now=now + 60, quiet=False) is Verdict.DELIVER  # a retry of the same item
    assert g.admit(nudge("b"), now=now + 120, quiet=False) is Verdict.HOLD_BUDGET


def test_p0_passes_when_budget_is_spent_and_does_not_consume_it(conn):
    now = ts(IST, 2026, 12, 10, 10)
    g = gate(conn, IST, now, budget=1)
    for i in range(4):
        assert g.admit(nudge(f"r{i}", Priority.P0), now=now + i, quiet=False) is Verdict.DELIVER
    assert g.admit(nudge("x"), now=now + 10, quiet=False) is Verdict.DELIVER  # the one slot is still free
    assert g.admit(nudge("y"), now=now + 11, quiet=False) is Verdict.HOLD_BUDGET
    assert g.admit(nudge("r9", Priority.P0), now=now + 12, quiet=False) is Verdict.DELIVER


def test_budget_zero_holds_everything_but_p0(conn):
    now = ts(IST, 2026, 12, 10, 10)
    g = gate(conn, IST, now, budget=0)
    assert g.admit(nudge("a", Priority.P1), now=now, quiet=False) is Verdict.HOLD_BUDGET
    assert g.admit(nudge("b", Priority.P0), now=now, quiet=False) is Verdict.DELIVER


def test_budget_resets_at_local_midnight(conn):
    now = ts(IST, 2026, 12, 10, 23, 40)
    g = gate(conn, IST, now, budget=2)
    assert g.admit(nudge("a"), now=now, quiet=False) is Verdict.DELIVER
    assert g.admit(nudge("b"), now=now + 60, quiet=False) is Verdict.DELIVER
    assert g.admit(nudge("c"), now=now + 120, quiet=False) is Verdict.HOLD_BUDGET
    after = ts(IST, 2026, 12, 11, 0, 5)
    assert g.admit(nudge("c"), now=after, quiet=False) is Verdict.DELIVER
    assert g.used_today(after) == 1


def test_long_dst_day_is_one_budget_day(conn):
    """a rolling 24 h window would reopen the budget before local midnight."""
    first = ts(NY, 2026, 11, 1, 0, 10)
    g = gate(conn, NY, first, budget=1)
    assert g.admit(nudge("a"), now=first, quiet=False) is Verdict.DELIVER
    late = ts(NY, 2026, 11, 1, 23, 50)  # 24 h 40 min later in elapsed time, same local day
    assert late - first > 86400
    assert g.admit(nudge("b"), now=late, quiet=False) is Verdict.HOLD_BUDGET
    assert g.admit(nudge("b"), now=ts(NY, 2026, 11, 2, 0, 5), quiet=False) is Verdict.DELIVER


def test_short_dst_day_still_rolls_over_at_local_midnight(conn):
    """2026-03-08 in New York has 23 hours: the next local day starts less than 24 h after the previous evening."""
    eve = ts(NY, 2026, 3, 7, 23, 30)
    g = gate(conn, NY, eve, budget=1)
    assert g.admit(nudge("a"), now=eve, quiet=False) is Verdict.DELIVER
    assert g.admit(nudge("b"), now=eve + 600, quiet=False) is Verdict.HOLD_BUDGET
    assert g.admit(nudge("b"), now=ts(NY, 2026, 3, 8, 0, 30), quiet=False) is Verdict.DELIVER


def test_budget_survives_a_restart(conn):
    now = ts(IST, 2026, 12, 10, 10)
    g = gate(conn, IST, now, budget=1)
    g.admit(nudge("a"), now=now, quiet=False)
    g2 = ProactiveGate(conn, Clock(now), IST)  # a new process over the same database
    assert g2.admit(nudge("b"), now=now + 5, quiet=False) is Verdict.HOLD_BUDGET


def test_quiet_hours_hold_everything_but_p0_emergencies(conn):
    now = ts(IST, 2026, 12, 10, 23)
    g = gate(conn, IST, now)
    for p in (Priority.P1, Priority.P2, Priority.P3):
        assert g.admit(nudge(f"n{p}", p), now=now, quiet=True) is Verdict.HOLD_QUIET
    assert g.admit(nudge("sys", Priority.P0, emergency=True), now=now, quiet=True) is Verdict.DELIVER
    # a user-set reminder is never lost, but it never speaks in quiet hours either
    assert g.admit(nudge("rem", Priority.P0), now=now, quiet=True) is Verdict.DELIVER_SILENT
    assert g.used_today(now) == 0  # held items spend no budget


def test_quiet_held_items_do_not_spend_budget_and_collapse_to_one_line():
    assert collapse_line(0) == ""
    assert collapse_line(1) == "One item was held overnight."
    assert collapse_line(7) == "7 items were held overnight."


def test_stale_nudges_are_dropped_not_delivered_late(conn):
    now = ts(IST, 2026, 12, 10, 10)
    fresh, stale = drop_stale(
        [nudge("old", valid_until=now - 1), nudge("ok", valid_until=now + 60), nudge("none")], now
    )
    assert [n.key for n in fresh] == ["ok", "none"] and [n.key for n in stale] == ["old"]
    g = gate(conn, IST, now)
    assert g.admit(nudge("old", valid_until=now - 1), now=now, quiet=False) is Verdict.DROP_STALE
    assert (
        g.admit(nudge("sys", Priority.P0, emergency=True, valid_until=now - 1), now=now, quiet=False)
        is Verdict.DROP_STALE
    )
    assert g.used_today(now) == 0


def test_kind_priorities():
    assert priority_of_kind("reminder.due") is Priority.P0
    assert priority_of_kind("system.error") is Priority.P0
    assert priority_of_kind("pace.gym") is Priority.P3
    assert priority_of_kind("something.unknown") is Priority.P2  # unknown kinds are never P0


def test_settings_validate(conn):
    with pytest.raises(ValueError):
        ProactiveSettings(digest_time="25:00")
    with pytest.raises(ValueError):
        ProactiveSettings(budget_per_day=-1)


def test_quiet_hours_reuse_the_one_existing_setting(conn):
    from personal_assistant.agent.briefing import DEFAULTS
    from personal_assistant.proactive.settings import quiet_hours

    assert quiet_hours(conn) == (DEFAULTS["quiet_start"], DEFAULTS["quiet_end"])
    conn.execute(
        'INSERT INTO settings(key,value_json,updated_utc) VALUES(\'briefing\',\'{"quiet_start":"21:00","quiet_end":"06:30"}\',1)'
    )
    assert quiet_hours(conn) == ("21:00", "06:30")
    assert "quiet_start" not in ProactiveSettings.model_fields  # no second quiet-hours setting
