# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
"""The announcer owns a reminder when no Planner reminder clock runs (key `momentum.reminder:r<id>:<due>`, no
instance). Snooze and done on such a reminder must really move / end it in the Planner, so it fires once more after the
snooze (a notification in a meeting) and never after "done"; and a snooze asked for OUTSIDE the response window (the
router's tool call) must not be swallowed by the 30-minute anti-flapping rule."""

from typing import Any

import pytest

from personal_assistant.announce import grammar
from personal_assistant.announce.models import SysState

from .fakes import FakeMomentum, World, at

pytestmark = pytest.mark.anyio


class Planner(FakeMomentum):
    """A Planner with no reminder clock: reminders have no instance until `pick_up` creates one."""

    def __init__(self) -> None:
        super().__init__()
        self.picked: list[int] = []
        self.now: Any = None

    async def pick_up(self, reminder_id: int) -> dict[str, Any]:
        self.picked.append(reminder_id)
        for r in self.rows:
            if r.get("reminder_id") == reminder_id:
                if r["id"] is None:
                    r["id"], r["status"] = 100 + reminder_id, "pending"
                return {"reminder_id": reminder_id, "instance_id": r["id"]}
        raise RuntimeError("no such reminder")

    async def snooze(self, instance_id: int, option: str) -> dict[str, Any]:
        self.snoozed.append((instance_id, option))
        for r in self.rows:  # the real Planner: back to pending at now + the option, snooze_count + 1
            if r["id"] == instance_id:
                r["due_utc"] = int(self.now() + {"10m": 600, "1h": 3600}[option])
                r["status"], r["snooze_count"] = "pending", int(r.get("snooze_count") or 0) + 1
        return {"id": instance_id}


def world(tmp_path, start, **kw) -> World:
    w = World(tmp_path, start, **kw)
    mom = Planner()
    mom.now = w.clock
    w.mom = w.rt.env.momentum = w.svc.env.momentum = mom
    return w


def unpicked(w: World, rid: int, title: str, due: float) -> None:
    w.mom.rows.append(
        {"id": None, "reminder_id": rid, "title": title, "due_utc": int(due), "status": "not_delivered"}
    )


async def test_unpicked_reminder_fires_once_snoozed_in_the_window_fires_once_more_as_a_notification_in_a_meeting(
    tmp_path,
):
    w = world(tmp_path, at(10, 0, 20))
    unpicked(w, 3, "take a water break", at(10, 0))
    await w.tick()
    await w.tick(at(10, 0, 22))
    assert len(w.said) == 1 and "water break" in w.said[0] and w.notifier.sent == []
    out = await w.svc.handle_intent(grammar.parse("snooze it for ten minutes"), "c1")
    assert out == "Snoozed."
    assert w.mom.picked == [3] and w.mom.snoozed == [(103, "10m")]  # really moved in the Planner
    for t in (at(10, 1), at(10, 5), at(10, 9)):
        await w.tick(t)
    assert len(w.said) == 1 and w.notifier.sent == []  # quiet until the snooze ends
    w.sys.state = SysState(meeting=True, headphones=True)
    w.svc._sys_at = None
    await w.tick(at(10, 11))
    await w.tick(at(10, 12))
    assert len(w.said) == 1  # in a meeting: not spoken
    assert len(w.notifier.sent) == 1 and w.notifier.sent[0][0] == "Jarvis", w.notifier.sent
    assert "water" not in w.notifier.sent[0][1].lower()  # generic on screen


async def test_unpicked_reminder_done_in_the_window_ends_it_in_the_planner(tmp_path):
    w = world(tmp_path, at(10, 0, 20))
    unpicked(w, 3, "take a water break", at(10, 0))
    await w.tick()
    assert len(w.said) == 1
    out = await w.svc.handle_intent(grammar.parse("done"), "c1")
    assert out == "Okay." and w.mom.picked == [3] and w.mom.acked == [103]
    for t in (at(10, 2), at(10, 30), at(11, 0)):
        await w.tick(t)
    assert len(w.said) == 1 and w.notifier.sent == []


async def test_a_snooze_through_the_tool_outside_the_window_still_fires_again(tmp_path):
    """The router's "snooze that for 10 minutes" (said after the 6 s response window) calls the tool directly; the old
    announcement row stays `spoken`. The Planner counted a snooze, so this is the user's snooze, not a flapping due
    time: it is announced again when the snooze ends."""
    w = world(tmp_path, at(10, 0, 20))
    w.mom.rows.append({"id": 7, "reminder_id": 2, "title": "Call mum", "due_utc": int(at(10, 0)), "status": "pending",
                       "snooze_count": 0})  # fmt: skip
    await w.tick()
    assert len(w.said) == 1
    await w.mom.snooze(7, "10m")  # what momentum.snooze_reminder does, well after the window
    await w.tick(at(10, 5))
    assert len(w.said) == 1
    await w.tick(at(10, 11))
    await w.tick(at(10, 12))
    assert len(w.said) == 2 and "Call mum" in w.said[1], w.said


async def test_a_flapping_due_time_without_a_snooze_is_still_capped(tmp_path):
    w = world(tmp_path, at(10, 0, 20))
    row = {
        "id": 7,
        "reminder_id": 2,
        "title": "Call mum",
        "due_utc": int(at(10, 0)),
        "status": "pending",
        "snooze_count": 0,
    }
    w.mom.rows.append(row)
    await w.tick()
    for i in range(1, 6):  # a sibling app keeps moving the due time; nobody snoozed
        row["due_utc"] = int(at(10, 0) + i * 120)
        await w.tick(at(10, 0, 20) + i * 120)
    assert len(w.said) == 1


async def test_the_announcer_tells_the_router_which_reminder_it_just_fired(tmp_path):
    w = world(tmp_path, at(10, 0, 20))
    unpicked(w, 3, "take a water break", at(10, 0))
    w.mom.rows.append(
        {"id": 7, "reminder_id": 2, "title": "Call mum", "due_utc": int(at(10, 0)), "status": "pending"}
    )
    assert w.rt.env.announced_reminders() == []
    await w.tick()
    got = w.rt.env.announced_reminders()
    assert sorted((g["reminder_id"], g["instance_id"], g["due_utc"]) for g in got) == [
        (2, 7, int(at(10, 0))), (3, None, int(at(10, 0)))]  # fmt: skip
    await w.svc.handle_intent(grammar.parse("done"), "c1")
    assert w.rt.env.announced_reminders() == []  # acknowledged: no longer "that reminder"
    w.clock.to(at(17, 0))
    assert w.rt.env.announced_reminders() == []


async def _say(w: World, text: str) -> str:
    evs = [e async for e in w.rt.assistant.run_turn("c1", text, source="voice")]
    return "".join(e.text for e in evs if e.type == "text_delta")


async def test_a_whole_turn_after_the_window_snoozes_then_done_ends_the_reminder_jarvis_fired(tmp_path):
    """The acceptance run's d2.08 - d2.13 with no reminder clock: fired by the announcer, snoozed by a voice turn well
    after the response window, fired once more as a notification in a meeting, then "done, I drank the water"."""
    w = world(tmp_path, at(10, 0, 20))
    unpicked(w, 3, "take a water break", at(10, 0))
    await w.tick()
    w.clock.to(at(10, 1))  # the 6 s window is over
    said = await _say(w, "snooze it for ten minutes")
    assert "Snoozed the reminder for 10 minutes" in said and "take a water break" in said, said
    assert w.mom.picked == [3] and w.mom.snoozed == [(103, "10m")]
    w.sys.state = SysState(meeting=True, headphones=True)
    w.svc._sys_at = None
    await w.tick(at(10, 12))
    await w.tick(at(10, 13))
    assert len(w.said) == 1 and len(w.notifier.sent) == 1 and w.notifier.sent[0][0] == "Jarvis"
    said = await _say(w, "done, I drank the water")
    assert "Acknowledged the reminder" in said and w.mom.acked == [103], said
    for t in (at(10, 20), at(10, 45), at(11, 30)):
        await w.tick(t)
    assert len(w.said) == 1 and len(w.notifier.sent) == 1


async def test_done_i_drank_the_water_with_no_such_reminder_is_not_taken_as_a_reminder(tmp_path):
    w = world(tmp_path, at(10, 0, 20))
    w.mom.rows.append(
        {"id": 7, "reminder_id": 2, "title": "Call mum", "due_utc": int(at(10, 0)), "status": "pending"}
    )
    await w.tick()
    w.clock.to(at(10, 1))
    await _say(w, "done, I drank the water")
    assert w.mom.acked == [] and w.mom.picked == []


async def test_a_reminder_named_only_in_a_missed_summary_is_still_that_reminder(tmp_path):
    w = world(tmp_path, at(12, 0))
    w.mom.rows.append(
        {
            "id": 7,
            "reminder_id": 2,
            "title": "take a water break",
            "due_utc": int(at(11, 50)),
            "status": "delivered",
        }
    )
    await w.tick()
    assert len(w.said) == 1 and w.said[0].startswith("While I was off, you missed 1 reminder")
    assert w.rt.env.announced_reminders() == [
        {"instance_id": 7, "reminder_id": 2, "due_utc": int(at(11, 50))}
    ]
    w.clock.to(at(12, 1))
    said = await _say(w, "done, I drank the water")
    assert "Acknowledged the reminder" in said and w.mom.acked == [7]


async def test_delivered_reminders_are_known_after_they_were_answered(tmp_path):
    """ "what reminders fired today?" asks what was delivered, handled since or not."""
    w = world(tmp_path, at(10, 0, 20))
    unpicked(w, 3, "take a water break", at(10, 0))
    assert w.rt.env.announced_reminders(86400, answered=True) == []
    await w.tick()
    await w.svc.handle_intent(grammar.parse("done"), "c1")
    assert w.rt.env.announced_reminders(86400) == []
    (one,) = w.rt.env.announced_reminders(86400, answered=True)
    assert (one["reminder_id"], one["due_utc"]) == (3, int(at(10, 0)))
