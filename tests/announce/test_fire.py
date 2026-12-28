# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
"""A reminder fires exactly once. The Planner daemon owns the desktop notification while its heartbeat is fresh;
the announcer is the one speaker; reminders that fell due while the assistant was off are summarised once."""

import pytest

from personal_assistant.announce import grammar
from personal_assistant.announce.ownership import reminder_owner

from .fakes import World, at

pytestmark = pytest.mark.anyio


def test_reminder_owner_rule():
    assert reminder_owner(10.0) == "app"  # the daemon beat 10 s ago: it notifies the desktop
    assert (
        reminder_owner(181.0) == "assistant"
    )  # stale: the daemon is down, the assistant must not stay silent
    assert reminder_owner(None) == "assistant"  # never ran / unreadable


async def test_a_claimed_instance_is_spoken(tmp_path):
    w = World(tmp_path, at(10, 0, 30))
    w.remind(1, "Call mum", at(10, 0), status="claimed")
    await w.tick()
    assert len(w.said) == 1 and "Call mum" in w.said[0]


async def test_daemon_alive_means_no_assistant_desktop_notification(tmp_path):
    w = World(tmp_path, at(10, 0, 30), with_client=False)
    w.mom.clock_age = 12.0
    w.remind(1, "Call mum", at(10, 0))
    await w.tick()
    await w.tick(at(10, 1, 30))
    assert w.notifier.sent == []  # the Planner daemon sent the one desktop notification
    assert w.row(f"momentum.reminder:1:{int(at(10, 0))}").state == "notified"


async def test_daemon_alive_with_voice_speaks_once_and_never_notifies(tmp_path):
    w = World(tmp_path, at(10, 0, 30))
    w.mom.clock_age = 12.0
    w.remind(1, "Call mum", at(10, 0))
    for s in range(0, 600, 60):
        await w.tick(at(10, 0, 30) + s)
    assert len(w.said) == 1 and w.notifier.sent == []


async def test_daemon_down_the_assistant_notifies_as_before(tmp_path):
    w = World(tmp_path, at(10, 0, 30), with_client=False)
    w.mom.clock_age = None
    w.remind(1, "Call mum", at(10, 0))
    await w.tick()
    assert len(w.notifier.sent) == 1


def _missed_world(tmp_path, start):
    w = World(tmp_path, start)
    titles = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf"]
    for i, t in enumerate(reversed(titles)):  # inserted out of order on purpose
        w.remind(10 + i, t, at(9, 0) + (len(titles) - 1 - i) * 600, status="delivered")
    w.mom.older.append(
        {"id": 99, "title": "yesterday call", "due_utc": int(at(22, 0, day=9)), "status": "delivered"}
    )
    w.mom.older.append({"id": 98, "title": "too old", "due_utc": int(at(9, 0, day=8)), "status": "missed"})
    return w


async def test_missed_while_down_is_one_line_in_order_capped_at_five(tmp_path):
    w = _missed_world(tmp_path, at(12, 0))
    await w.tick()
    assert len(w.said) == 1, w.said
    line = w.said[0]
    assert line.startswith("While I was off, you missed 8 reminders:"), line
    order = [line.index(t) for t in ("yesterday call", "alpha", "bravo", "charlie", "delta")]
    assert order == sorted(order), line
    assert "echo" not in line and "and 3 more" in line and "too old" not in line
    for _ in range(5):
        await w.tick(w.clock() + 60)
    assert len(w.said) == 1  # every covered reminder counts as handled: none is spoken again on its own


async def test_missed_summary_is_not_repeated_after_a_restart(tmp_path):
    w = _missed_world(tmp_path, at(12, 0))
    await w.tick()
    assert len(w.said) == 1
    w2 = _missed_world(tmp_path, at(12, 5))  # a new announcer process over the same assistant database
    await w2.tick()
    await w2.tick(at(12, 6))
    assert w2.said == []


async def test_one_missed_reminder_says_so_with_its_time(tmp_path):
    w = World(tmp_path, at(12, 0))
    w.remind(1, "call the bank", at(9, 0), status="delivered")
    await w.tick()
    assert len(w.said) == 1 and "missed 1 reminder: call the bank at 09:00" in w.said[0], w.said


async def test_a_reminder_spoken_before_the_daemon_picked_it_up_is_not_spoken_again(tmp_path):
    w = World(tmp_path, at(10, 0, 30))
    w.mom.rows.append(
        {
            "id": None,
            "reminder_id": 5,
            "title": "Call mum",
            "due_utc": int(at(10, 0)),
            "status": "not_delivered",
        }
    )
    await w.tick()
    assert len(w.said) == 1
    w.mom.rows = [
        {"id": 41, "reminder_id": 5, "title": "Call mum", "due_utc": int(at(10, 0)), "status": "delivered"}
    ]
    await w.tick(at(10, 2))
    await w.tick(at(10, 3))
    assert len(w.said) == 1


async def test_done_in_the_window_acknowledges_the_planner_instance(tmp_path):
    w = World(tmp_path, at(10, 0, 30))
    w.remind(7, "Call mum", at(10, 0))
    await w.tick()
    assert len(w.said) == 1
    out = await w.svc.handle_intent(grammar.parse("done"), "c1")
    assert w.mom.acked == [7] and out == "Okay."
    await w.tick(at(10, 1, 30))
    assert len(w.said) == 1


async def test_done_on_a_missed_summary_acknowledges_every_covered_instance(tmp_path):
    w = World(tmp_path, at(12, 0))
    w.remind(1, "call the bank", at(9, 0), status="delivered")
    w.remind(2, "pay rent", at(9, 30), status="delivered")
    await w.tick()
    await w.svc.handle_intent(grammar.parse("done"), "c1")
    assert sorted(w.mom.acked) == [1, 2]
