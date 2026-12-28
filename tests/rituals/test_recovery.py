# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
import json

import pytest

from personal_assistant.rituals.models import MEDICAL_NOTE, RitualError


def enable(svc, after=20, days=3):
    svc.settings.update({"recovery_enabled": True, "recovery_after_hour": after, "recovery_max_days": days})


def late(svc, *days, hour=22, count=4):
    for d in days:
        svc.recovery.record_activity(d, hour, count)


def kinds(svc, **kw):
    return [p.kind for p in svc.due_today(**kw)]


def test_defaults_are_off_and_thresholds_unset(svc):
    s = svc.settings.get()
    assert s.recovery_enabled is False
    assert s.recovery_after_hour is None and s.recovery_max_days is None


def test_cannot_enable_without_owner_thresholds(svc):
    with pytest.raises(RitualError):
        svc.settings.update({"recovery_enabled": True})
    with pytest.raises(RitualError):
        svc.settings.update({"recovery_enabled": True, "recovery_after_hour": 20})
    assert svc.settings.get().recovery_enabled is False


def test_threshold_bounds(svc):
    for bad in ({"recovery_after_hour": 24}, {"recovery_after_hour": -1}, {"recovery_max_days": 1},
                {"recovery_max_days": 31}, {"unknown_key": 1}):  # fmt: skip
        with pytest.raises(RitualError):
            svc.settings.update(bad)


def test_disabled_means_no_nudge_even_with_a_long_streak(svc):
    late(
        svc, "2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18", "2026-12-19", "2026-12-20", "2026-12-21"
    )
    assert "recovery.gap" not in kinds(svc)


def test_streak_counts_consecutive_late_days_ending_yesterday_or_today(svc, clock):
    enable(svc)
    late(svc, "2026-12-19", "2026-12-20", "2026-12-21")
    st = svc.recovery.state(clock())
    assert st["streak"] == 3 and st["streak_start"] == "2026-12-19" and st["due"] is True


def test_a_full_day_off_breaks_the_streak(svc, clock):
    enable(svc)
    late(svc, "2026-12-19", "2026-12-21")
    svc.recovery.record_activity("2026-12-20", 0, 0)  # recorded day with no activity: a day off
    assert svc.recovery.state(clock())["streak"] == 1


def test_a_missing_day_and_an_early_finish_break_the_streak(svc, clock):
    enable(svc)
    late(svc, "2026-12-19", "2026-12-21")  # 20th has no data
    assert svc.recovery.state(clock())["streak"] == 1
    svc.recovery.record_activity("2026-12-20", 17, 6)  # worked, but finished before 20:00
    assert svc.recovery.state(clock())["streak"] == 1


def test_below_threshold_is_not_due(svc, clock):
    enable(svc, days=4)
    late(svc, "2026-12-19", "2026-12-20", "2026-12-21")
    assert svc.recovery.state(clock())["due"] is False
    assert "recovery.gap" not in kinds(svc)


def test_nudge_text_is_gentle_has_fixed_note_and_health_category(svc):
    enable(svc)
    late(svc, "2026-12-19", "2026-12-20", "2026-12-21")
    (p,) = [p for p in svc.due_today() if p.kind == "recovery.gap"]
    assert MEDICAL_NOTE in p.text and MEDICAL_NOTE == "This is not a medical assessment."
    assert "3" in p.text and "20:00" in p.text
    assert p.category == "health"
    for harsh in ("must", "failing", "streak of", "lazy", "burnout"):
        assert harsh not in p.text.lower()


def test_once_per_streak_then_again_for_a_new_streak(svc, clock):
    enable(svc)
    late(svc, "2026-12-19", "2026-12-20", "2026-12-21")
    assert "recovery.gap" in kinds(svc)
    assert "recovery.gap" not in kinds(svc)  # same streak: not again today
    clock.advance(days=1)
    late(svc, "2026-12-22")  # streak is 4 now, same start: still no second nudge
    assert "recovery.gap" not in kinds(svc)
    # a day off, then a fresh run of late days
    svc.recovery.record_activity("2026-12-23", 0, 0)
    late(svc, "2026-12-24", "2026-12-25", "2026-12-26")
    clock.advance(days=4)  # 2026-12-27
    assert "recovery.gap" in kinds(svc)


def test_listing_without_marking_does_not_use_up_the_nudge(svc):
    enable(svc)
    late(svc, "2026-12-19", "2026-12-20", "2026-12-21")
    assert "recovery.gap" in kinds(svc, mark=False)
    assert "recovery.gap" in kinds(svc, mark=False)
    assert "recovery.gap" in kinds(svc)


def test_quiet_hours_hold_the_nudge_and_do_not_consume_it(svc, clock):
    enable(svc)
    late(svc, "2026-12-19", "2026-12-20", "2026-12-21")
    clock.at(23)  # default quiet hours 22:00-07:00
    assert kinds(svc) == []
    clock.at(5)
    assert kinds(svc) == []
    clock.at(8)
    assert "recovery.gap" in kinds(svc)


def test_owner_quiet_hours_from_briefing_settings_are_used(svc, clock, conn):
    enable(svc)
    late(svc, "2026-12-19", "2026-12-20", "2026-12-21")
    conn.execute("INSERT INTO settings(key,value_json,updated_utc) VALUES('briefing',?,1)",
                 (json.dumps({"quiet_start": "09:00", "quiet_end": "11:00"}),))  # fmt: skip
    assert kinds(svc) == []  # clock is 10:00
    clock.at(12)
    assert "recovery.gap" in kinds(svc)


def test_interruption_budget_hook_blocks_and_does_not_consume(conn, clock):
    from datetime import UTC

    from personal_assistant.rituals.service import RitualsService

    allowed = {"v": False}
    s = RitualsService(conn, clock=clock, tz=UTC, budget_ok=lambda kind: allowed["v"])
    enable(s)
    late(s, "2026-12-19", "2026-12-20", "2026-12-21")
    assert s.due_today() == []
    allowed["v"] = True
    assert [p.kind for p in s.due_today()] == ["recovery.gap"]


def test_activity_rows_store_numbers_only(svc):
    with pytest.raises(RitualError):
        svc.recovery.record_activity("2026-12-19", 25, 1)
    with pytest.raises(RitualError):
        svc.recovery.record_activity("2026-12-19", 22, -1)
    with pytest.raises(RitualError):
        svc.recovery.record_activity("garbage", 22, 1)
    svc.recovery.record_activity("2026-12-19", 22, 3)
    svc.recovery.record_activity("2026-12-19", 23, 5)  # upsert
    rows = svc.conn.execute("SELECT * FROM rit_activity").fetchall()
    assert len(rows) == 1 and rows[0]["last_hour"] == 23 and rows[0]["count"] == 5
