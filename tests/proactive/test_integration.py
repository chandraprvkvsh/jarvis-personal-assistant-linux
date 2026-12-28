# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
"""The proactive policy inside the real announcer: budget, quiet hours, stale drop, one digest, once per day."""

from __future__ import annotations

import pytest

from .world import World, at, cand

pytestmark = pytest.mark.anyio
_KINDS = ["focus.limit", "followup.overdue", "routine.result", "plan.checkin"]


async def _drip(w, n, kind=None, day=10, start_h=10):
    """n separate unsolicited announcements, 10 minutes apart (clear of the announcer's own 5-minute gap)."""
    for i in range(n):
        t = at(start_h, i * 10, day=day)
        k = (
            kind or _KINDS[i % len(_KINDS)]
        )  # several sources: the announcer also caps one source at 4 an hour
        w.feed = [cand(f"k{i}", k, t)]
        await w.tick(t)
        w.feed = []


async def test_sixth_unsolicited_announcement_is_held_and_budget_is_five_by_default(tmp_path):
    w = World(tmp_path, at(9, 55))
    await _drip(w, 6)
    assert len(w.said) == 5
    assert (
        w.row("k5").state == "suppressed"
    )  # digest off: it joins the existing collapsed digest instead of being lost


async def test_budget_spent_items_wait_for_the_daily_digest_when_it_is_on(tmp_path):
    w = World(tmp_path, at(9, 55))
    w.configure(digest_enabled=True, budget_per_day=2)
    await _drip(w, 4)
    assert len(w.said) == 2
    r = w.row("k3")
    assert r.state == "suppressed" and "daily digest" in (r.reason or "")
    assert w.notifier.sent == []  # nothing leaked out as a notification either


async def test_p0_reminder_still_speaks_after_the_budget_is_spent(tmp_path):
    w = World(tmp_path, at(9, 55))
    w.configure(budget_per_day=1)
    await _drip(w, 2)
    assert len(w.said) == 1
    w.remind(1, "Call the accountant", at(11, 0))
    await w.tick(at(11, 0, 30))
    assert w.said[-1].startswith("Reminder: Call the accountant")


async def test_quiet_hours_hold_non_p0_then_one_collapsed_line_at_the_end(tmp_path):
    w = World(tmp_path, at(22, 55))
    for i in range(3):
        w.feed = [cand(f"q{i}", "focus.limit", at(23, i))]
        await w.tick(at(23, 5 + i))
    w.feed = []
    assert w.said == [] and w.notifier.sent == []  # nothing speaks, nothing pops up
    await w.tick(at(6, 0, day=11))
    assert w.said == []  # still quiet
    await w.tick(at(7, 5, day=11))
    assert len(w.said) == 1 and "While you were away: 3 focus limits" in w.said[0]
    await w.tick(at(7, 30, day=11))
    assert len(w.said) == 1


async def test_quiet_hours_owner_set_reminder_is_a_silent_notification_not_speech(tmp_path):
    w = World(tmp_path, at(22, 58))
    w.remind(1, "Stand up and stretch", at(23, 0))
    await w.tick(at(23, 1))
    assert w.said == [] and len(w.notifier.sent) == 1


async def test_p0_emergency_passes_quiet_hours(tmp_path):
    w = World(tmp_path, at(22, 55))
    w.feed = [cand("e1", "system.error", at(23, 0), importance=3, line="The voice service stopped.")]
    await w.tick(at(23, 1))
    assert len(w.said) == 1 and "voice service stopped" in w.said[0]


async def test_stale_queued_nudge_is_dropped_never_read_out_late(tmp_path):
    w = World(tmp_path, at(22, 55))
    w.feed = [cand("old", "focus.limit", at(23, 0), expires_utc=at(23, 30))]
    await w.tick(at(23, 1))
    w.feed = [cand("fresh", "focus.limit", at(23, 2), expires_utc=at(23, 59, day=11))]
    await w.tick(at(23, 3))
    w.feed = []
    await w.tick(at(7, 5, day=11))
    assert w.row("old").state == "expired"
    assert len(w.said) == 1 and "1 focus limit." in w.said[0] and "2 focus" not in w.said[0]


async def test_daily_digest_is_off_until_enabled(tmp_path):
    w = World(tmp_path, at(8, 0))
    w.remind(1, "Pay rent", at(15, 0))
    await w.tick(at(8, 31))
    assert w.said == []


async def test_digest_spoken_once_at_the_chosen_time_and_never_again_that_day(tmp_path):
    w = World(tmp_path, at(8, 0))
    w.configure(digest_enabled=True, digest_time="08:30")
    w.remind(1, "Pay rent", at(15, 0))
    await w.tick(at(8, 29))
    assert w.said == []
    await w.tick(at(8, 31))
    assert len(w.said) == 1 and w.said[0].startswith("Good morning.") and "Pay rent" in w.said[0]
    for m in (40, 50, 59):
        await w.tick(at(8, m))
    await w.tick(at(13, 0))
    assert len(w.said) == 1
    w.restart()  # service restart
    await w.tick(at(13, 5))
    assert len(w.said) == 1
    await w.tick(at(8, 31, day=11))  # the next day
    assert len(w.said) == 2


async def test_digest_not_delivered_twice_when_a_restart_hits_before_it_was_spoken(tmp_path):
    w = World(tmp_path, at(8, 0))
    w.configure(digest_enabled=True)
    w.remind(1, "Pay rent", at(15, 0))
    w.client.busy = True  # the user is mid-conversation
    await w.tick(at(8, 31))
    assert w.said == []
    w.restart()
    w.client.busy = False
    await w.tick(at(8, 33))
    await w.tick(at(8, 34))
    assert len(w.said) == 1 and w.said[0].startswith("Good morning.")


async def test_digest_is_the_only_morning_briefing(tmp_path):
    w = World(tmp_path, at(8, 0))
    w.configure(digest_enabled=True)
    w.feed = [
        cand("b1", "briefing.spoken", at(8, 31), importance=2, line="Good morning. Nothing urgent today.")
    ]
    await w.tick(at(8, 31))
    assert len(w.said) == 1 and "Nothing urgent" not in w.said[0]
    assert w.row("b1").state == "suppressed"


async def test_held_items_show_up_in_the_digest_as_a_count(tmp_path):
    w = World(tmp_path, at(9, 55))
    w.configure(digest_enabled=True, budget_per_day=1)
    await _drip(w, 3)
    await w.tick(at(8, 31, day=11))
    assert any("Held for this digest: 1 follow-up digest and 1 routine result" in s for s in w.said)


async def test_digest_runs_without_any_model_call(tmp_path):
    w = World(tmp_path, at(8, 0))
    w.configure(digest_enabled=True)
    await w.tick(at(8, 31))
    assert len(w.said) == 1
