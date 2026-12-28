# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
"""End-to-end announcer behaviour on a simulated clock (fake apps, fake voice client, real database and policy)."""

from __future__ import annotations

import logging

import pytest

from personal_assistant.announce import grammar
from personal_assistant.announce.models import SysState

from .fakes import CANARY, World, at

pytestmark = pytest.mark.anyio


async def test_reminder_spoken_once_at_due_time_within_60s(tmp_path):
    w = World(tmp_path, at(9, 58))
    w.remind(1, "Call the accountant", at(10, 0))
    await w.tick()
    assert w.said == []  # not due yet
    await w.tick(at(10, 0, 30))  # the next 60 s tick after due
    assert len(w.said) == 1
    assert w.said[0].startswith("Reminder: Call the accountant.") and w.said[0].endswith(
        "Say more, snooze, or done."
    )
    for i in range(1, 12):  # 10:01 .. 10:12: no repeats
        await w.tick(at(10, i, 30))
    assert len(w.said) == 1 and w.notifier.sent == []
    row = w.row(f"momentum.reminder:1:{int(at(10, 0))}")
    assert row.state == "spoken" and row.deliveries == 1 and row.channel == "voice"


async def test_unacknowledged_importance_3_is_announced_once_more_then_only_notified(tmp_path):
    w = World(tmp_path, at(10, 0, 30))
    w.remind(1, "Standup", at(10, 0))
    await w.tick()
    await w.tick(at(10, 14))
    assert len(w.said) == 1
    await w.tick(at(10, 16))  # 15 minutes after the first announcement
    assert len(w.said) == 2
    await w.tick(at(10, 31, 30))
    assert len(w.said) == 2 and len(w.notifier.sent) == 1  # now a notification
    for m in range(32, 50):
        await w.tick(at(10, m))
    assert len(w.said) == 2 and len(w.notifier.sent) == 1


async def test_acknowledged_reminder_is_not_repeated(tmp_path):
    w = World(tmp_path, at(10, 0, 30))
    w.remind(1, "Standup", at(10, 0))
    await w.tick()
    assert await w.svc.handle_intent(grammar.parse("got it"), "c1") == "Okay."
    await w.tick(at(10, 20))
    await w.tick(at(10, 40))
    assert len(w.said) == 1 and w.notifier.sent == []


async def test_snoozed_reminder_is_spoken_again_once(tmp_path):
    w = World(tmp_path, at(10, 0, 30))
    w.remind(7, "Take the parcel", at(10, 0))
    await w.tick()
    assert len(w.said) == 1
    reply = await w.svc.handle_intent(grammar.parse("snooze 10 minutes"), "c1")
    assert reply == "Snoozed." and w.mom.snoozed == [(7, "10m")]
    await w.tick(at(10, 5))
    assert len(w.said) == 1  # still snoozed
    await w.tick(at(10, 10, 20))  # new due time: 10:10
    assert len(w.said) == 2 and "Take the parcel" in w.said[1]
    assert await w.svc.handle_intent(grammar.parse("done"), "c1") == "Okay."
    for m in range(11, 59):
        await w.tick(at(10, m))
    assert len(w.said) == 2 and w.notifier.sent == [] and w.mom.snoozed == [(7, "10m")]


async def test_reminder_at_2330_is_a_notification_then_morning_digest(tmp_path):
    w = World(tmp_path, at(23, 30, 20))
    w.remind(3, "Pay rent", at(23, 30))
    await w.tick()
    assert w.said == [] and len(w.notifier.sent) == 1 and "Pay rent" in w.notifier.sent[0][1]
    key = f"momentum.reminder:3:{int(at(23, 30))}"
    assert w.row(key).state == "queued"
    for t in (at(23, 31), at(2, 0, day=11), at(6, 59, day=11)):
        await w.tick(t)
    assert w.said == [] and len(w.notifier.sent) == 1  # nothing in the night
    await w.tick(at(7, 0, 30, day=11))
    assert len(w.said) == 1 and w.said[0].startswith("While you were away: 1 reminder.")
    assert w.row(key).state == "spoken"
    await w.tick(at(7, 5, day=11))
    assert len(w.said) == 1 and len(w.notifier.sent) == 1  # once


async def test_dnd_queues_then_digest_when_it_ends(tmp_path):
    w = World(tmp_path, at(10, 0, 30))
    w.sys.state = SysState(dnd=True)
    w.remind(1, "Call mum", at(10, 0))
    await w.tick()
    assert w.said == [] and w.notifier.sent == []
    assert w.row(f"momentum.reminder:1:{int(at(10, 0))}").state == "queued"
    await w.tick(at(10, 5))
    assert w.said == []
    w.sys.state = SysState(dnd=False)
    await w.tick(at(10, 6))
    assert len(w.said) == 1 and w.said[0].startswith("While you were away: 1 reminder.")
    await w.tick(at(10, 20))
    assert len(w.said) == 1


async def test_locked_screen_queues_then_digest_on_unlock(tmp_path):
    w = World(tmp_path, at(10, 0, 30))
    w.sys.state = SysState(locked=True)
    w.remind(1, "Call mum", at(10, 0))
    w.remind(2, "Send deck", at(10, 0, 10))
    await w.tick()
    await w.tick(at(10, 30))
    assert w.said == []
    w.sys.state = SysState(locked=False)
    await w.tick(at(10, 31))
    assert len(w.said) == 1 and "2 reminders" in w.said[0]
    await w.tick(at(10, 40))
    assert len(w.said) == 1


async def test_meeting_means_notification_only(tmp_path):
    w = World(tmp_path, at(10, 0, 30))
    w.sys.state = SysState(meeting=True)
    w.remind(1, "Call mum", at(10, 0))
    await w.tick()
    assert w.said == [] and len(w.notifier.sent) == 1


async def test_two_events_in_one_window_become_one_utterance(tmp_path):
    w = World(tmp_path, at(10, 0, 30))
    w.remind(1, "Call mum", at(10, 0))
    w.remind(2, "Send deck", at(10, 0, 20))
    await w.tick()
    assert len(w.said) == 1
    assert w.said[0].startswith("Two things: Reminder: Call mum. Reminder: Send deck.")


async def test_importance_2_chimes_and_budget_turns_the_second_into_a_notification(tmp_path):
    w = World(tmp_path, at(11, 0))
    w.focus.status_body = {"targets": [], "distraction": {"over_limit": ["youtube"]}}
    await w.tick()
    assert len(w.said) == 1 and w.client.said[0][2] is True  # chime
    w.focus.status_body = {"targets": [], "distraction": {"over_limit": ["youtube", "reddit"]}}
    await w.tick(at(11, 2))  # 2 minutes later: inside the 5 minute gap
    assert len(w.said) == 1 and len(w.notifier.sent) == 1
    assert "reddit" in w.notifier.sent[0][1]


async def test_active_turn_waits_then_notifies_after_120s(tmp_path):
    w = World(tmp_path, at(10, 0, 30))
    w.client.busy = True
    w.remind(1, "Call mum", at(10, 0))
    await w.tick()
    await w.tick(at(10, 1, 30))
    assert w.said == [] and w.notifier.sent == []
    await w.tick(at(10, 2, 40))  # more than 120 s after the first wait
    assert w.said == [] and len(w.notifier.sent) == 1


async def test_active_turn_ends_in_time_and_it_is_spoken(tmp_path):
    w = World(tmp_path, at(10, 0, 30))
    w.client.busy = True
    w.remind(1, "Call mum", at(10, 0))
    await w.tick()
    w.client.busy = False
    await w.tick(at(10, 1, 30))
    assert len(w.said) == 1


async def test_no_voice_client_falls_back_to_the_notifier_then_to_the_queue(tmp_path):
    w = World(tmp_path, at(10, 0, 30), with_client=False)
    w.remind(1, "Call mum", at(10, 0))
    await w.tick()
    assert len(w.notifier.sent) == 1
    w2 = World(tmp_path / "b", at(10, 0, 30), with_client=False)
    w2.notifier.ok = False
    w2.remind(1, "Call mum", at(10, 0))
    await w2.tick()
    assert w2.row(f"momentum.reminder:1:{int(at(10, 0))}").state == "queued"


async def test_kill_switch_and_disabled_kind_say_nothing(tmp_path):
    w = World(tmp_path, at(10, 0, 30))
    w.remind(1, "Call mum", at(10, 0))
    w.svc.update_settings({"kinds": {"reminder.due": False}})
    await w.tick()
    assert w.said == [] and w.notifier.sent == []
    w.svc.update_settings({"kinds": {"reminder.due": True}})
    w.rt.settings.set_kill_switch(True)
    await w.tick(at(10, 1))
    assert w.said == []
    w.rt.settings.set_kill_switch(False)
    await w.tick(at(10, 2))
    assert len(w.said) == 1


async def test_not_today_mutes_the_kind_until_midnight(tmp_path):
    w = World(tmp_path, at(10, 0, 30))
    w.remind(1, "First", at(10, 0))
    await w.tick()
    assert (
        await w.svc.handle_intent(grammar.parse("not today"), "c1") == "Okay, quiet on that until tomorrow."
    )
    w.remind(2, "Second", at(10, 30))
    await w.tick(at(10, 30, 30))
    assert len(w.said) == 1  # muted
    w.remind(3, "Third", at(12, 0, day=11))
    await w.tick(at(12, 0, 30, day=11))
    assert len(w.said) == 2  # next day it speaks again


async def test_later_repeats_once_after_30_minutes(tmp_path):
    w = World(tmp_path, at(10, 0, 30))
    w.remind(1, "Standup", at(10, 0))
    await w.tick()
    assert "thirty minutes" in await w.svc.handle_intent(grammar.parse("later"), "c1")
    await w.tick(at(10, 20))
    assert len(w.said) == 1
    await w.tick(at(10, 31))
    assert len(w.said) == 2
    await w.tick(at(11, 10))
    assert len(w.said) == 2 and len(w.notifier.sent) == 1  # never a third speech; then one notification


async def test_quiet_for_an_hour_blocks_speech_for_an_hour(tmp_path):
    w = World(tmp_path, at(10, 0))
    assert (await w.svc.handle_intent(grammar.parse("quiet for an hour"), "c1")).startswith(
        "Quiet for an hour"
    )
    w.remind(1, "Call mum", at(10, 10))
    await w.tick(at(10, 10, 30))
    assert w.said == []
    await w.tick(at(11, 5))
    assert len(w.said) == 1 and "While you were away" in w.said[0]


async def test_more_reads_details_and_names_need_headphones(tmp_path):
    w = World(tmp_path, at(10, 5))
    w.sys.state = SysState(headphones=False)
    w.fh.task_rows = [
        {"id": 1, "title": "Email Sam Altman about the seed", "due_date": "2026-12-05", "kind": "follow_up"}
    ]
    await w.tick()
    assert len(w.said) == 1
    assert "Sam" not in w.said[0] and "1 overdue follow-up in business hub" in w.said[0]  # speakers: generic
    assert await w.svc.handle_intent(grammar.parse("more"), "c1") == "The details are on screen."
    w2 = World(tmp_path / "hp", at(10, 5))
    w2.sys.state = SysState(headphones=True)
    w2.fh.task_rows = w.fh.task_rows
    await w2.tick()
    assert "First: Email Sam Altman" in w2.said[0]
    assert "Sam Altman" in await w2.svc.handle_intent(grammar.parse("more"), "c1")


async def test_privacy_mode_makes_everything_generic(tmp_path):
    w = World(tmp_path, at(10, 0, 30))
    w.sys.state = SysState(headphones=True)
    assert await w.svc.handle_intent(grammar.parse("privacy mode"), "c1") == "Privacy mode is on."
    w.remind(1, "Secret merger call", at(10, 0))
    await w.tick()
    assert "merger" not in w.said[0] and w.said[0].startswith("You have a reminder.")
    off = await w.svc.handle_intent(grammar.parse("privacy mode off"), "c1")
    assert off == "Privacy mode can only be turned off in the app." and w.svc.settings().privacy_mode is True
    w.svc.update_settings({"privacy_mode": False})  # the app (API) can


async def test_application_deadline_thresholds_once_each(tmp_path):
    w = World(tmp_path, at(10, 0))
    w.sys.state = SysState(headphones=True)
    w.fh.apps = [
        {
            "id": 5,
            "program": "Fellowship",
            "cycle_label": "Summer",
            "deadline_date": "2026-12-24",
            "status": "draft",
        }
    ]
    await w.tick()
    assert len(w.said) == 1 and "Fellowship Summer application deadline in 14 days" in w.said[0]
    await w.tick(at(10, 1))
    await w.tick(at(10, 2))
    assert len(w.said) == 1
    w.fh.apps[0]["deadline_date"] = "2026-12-11"  # 1 day left: importance 3
    await w.tick(at(10, 3, day=10))
    assert len(w.said) == 2 and "tomorrow" in w.said[1]
    w.fh.apps[0]["deadline_date"] = "2026-12-17"  # 7 days: not before 14 but fine, new key
    await w.tick(at(10, 4))
    assert (
        len(w.said) == 2 and len(w.notifier.sent) == 1
    )  # 3 minutes after the last speech: over budget -> notification


async def test_health_canary_never_reaches_speech_notifications_logs_or_the_database(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    w = World(tmp_path, at(10, 0))
    w.vit.body = {
        "notifications": [{"title": f"Panic attack log {CANARY}", "kind": "mood"}],
        "due_reminders": [{"title": f"Sertraline {CANARY}"}],
        "proposals_pending": 2,
    }
    await w.tick()
    assert w.vit.calls == 0  # health kinds are OFF by default: vitalis is not even read
    assert w.said == [] and w.notifier.sent == []
    w.svc.update_settings({"kinds": {"health.nudge": True}})
    await w.tick(at(10, 1))
    await w.tick(at(10, 2))
    assert w.said == []  # never spoken, whatever the importance
    assert [b for _, b, _ in w.notifier.sent] == ["You have a reminder in Vitalis."]  # once, neutral
    blob = "\n".join(
        [*w.said, *(b for _, b, _ in w.notifier.sent), caplog.text]
        + [str(tuple(r)) for r in w.rt.conn.execute("SELECT * FROM announcements")]
        + [str(tuple(r)) for r in w.rt.conn.execute("SELECT * FROM audit_log")]
        + [str(tuple(r)) for r in w.rt.conn.execute("SELECT * FROM settings")]
    )
    assert CANARY not in blob and "sertraline" not in blob.lower() and "panic" not in blob.lower()


async def test_wellbeing_kind_is_never_announced_even_if_switched_on(tmp_path):
    w = World(tmp_path, at(10, 0))
    w.svc.update_settings({"kinds": {"wellbeing.nudge": True}})
    from personal_assistant.announce.models import Candidate

    w.svc.store.upsert(
        Candidate(
            key="wb:1",
            kind="wellbeing.nudge",
            importance=3,
            line="x",
            generic_line="x",
            due_utc=at(10, 0),
            privacy="mental_health",
        ),
        at(10, 0),
    )
    await w.tick()
    assert w.said == [] and w.notifier.sent == []


async def test_a_failing_source_does_not_stop_the_others(tmp_path):
    w = World(tmp_path, at(10, 0, 30))

    async def boom():
        raise RuntimeError("momentum down")

    w.mom.reminders = boom
    w.focus.status_body = {"targets": [], "distraction": {"over_limit": ["youtube"]}}
    rep = await w.tick()
    assert "momentum" in rep.failed_sources and len(w.said) == 1


async def test_plan_checkin_at_block_start(tmp_path):
    w = World(tmp_path, at(14, 0, 20))
    w.mom.blocks = [
        {"id": 4, "title": "Deep work", "start_local": "2026-12-10T14:00", "end_local": "2026-12-10T15:00"}
    ]
    await w.tick()
    assert len(w.said) == 1 and "Time block starting: Deep work" in w.said[0] and w.client.said[0][2] is True
    await w.tick(at(14, 5))
    assert len(w.said) == 1


async def test_briefing_and_approval_lines_are_fixed_templates(tmp_path):
    w = World(tmp_path, at(8, 0))
    w.rt.conn.execute(
        "INSERT INTO briefings(date,generated_utc,summary_json,summary_source,sections_json) VALUES('2026-12-10',?,?,?,?)",
        (int(at(7, 31)), '["Two things due today.", "Fellowship deadline in 21 days."]', "llm", "{}"),
    )
    await w.tick()
    assert w.said[0].startswith("Your daily briefing is ready.")
    assert "Two things due today" in await w.svc.handle_intent(grammar.parse("more"), "c1")


async def test_reminder_the_planner_service_never_scheduled_is_still_spoken(tmp_path):
    """A console-started Planner runs no reminder service, so a direct reminder has no instance (id None).
    The announcer still speaks it at its due time (keyed by the reminder id); snoozing it holds our own row instead."""
    w = World(tmp_path, at(10, 0, 30))
    w.mom.rows.append(
        {
            "id": None,
            "reminder_id": 9,
            "title": "Call the bank",
            "due_utc": int(at(10, 0)),
            "status": "not_delivered",
        }
    )
    await w.tick()
    assert len(w.said) == 1 and "Call the bank" in w.said[0]
    assert w.row(f"momentum.reminder:r9:{int(at(10, 0))}").state == "spoken"
    await w.svc.handle_intent(grammar.parse("snooze 10 minutes"), "c1")
    assert w.mom.snoozed == []  # nothing to snooze in the Planner: no instance id
