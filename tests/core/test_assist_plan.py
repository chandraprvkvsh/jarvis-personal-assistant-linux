# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
"""The pure planner. Fake worlds, fixed clock: the same input always gives the same plan."""

from __future__ import annotations

from datetime import date, datetime, timedelta

from personal_assistant.agent.assist import dayplan as dp
from personal_assistant.agent.assist.prefs import AssistPrefs, from_profile
from personal_assistant.agent.assist.world import Busy, Task, World, reminders_from, tasks_from
from personal_assistant.config import user_tz

TZ = user_tz()
NOW = datetime(2026, 12, 22, 8, 50, tzinfo=TZ)  # a Tuesday morning
TODAY = NOW.date()


def world(**kw):
    tasks = kw.pop(
        "tasks",
        [
            Task(1, "Investor update", TODAY, 1, 90),
            Task(2, "Pay rent", TODAY - timedelta(days=2), 2, 15),
            Task(3, "Call Rahul", TODAY + timedelta(days=1), 2, 20),
            Task(4, "Read pitch feedback", None, 3, 30),
            Task(5, "Fix landing page copy", TODAY + timedelta(days=5), 1, 60),
        ],
    )
    return World(now=kw.pop("now", NOW), tasks=tasks, **kw)


def test_ranking_overdue_then_today_then_priority():
    order = [t.id for t in dp.ranked(world())]
    assert order[:3] == [2, 1, 5]


def test_plan_is_ordered_inside_work_hours_and_starts_after_now():
    plan = dp.plan_day(world(), AssistPrefs())
    assert plan.blocks, plan
    starts = [b.start for b in plan.blocks]
    assert starts == sorted(starts)
    assert plan.blocks[0].start >= datetime(2026, 12, 22, 9, 0, tzinfo=TZ)
    assert all(b.end <= datetime(2026, 12, 22, 18, 0, tzinfo=TZ) for b in plan.blocks)
    titles = [b.label for b in plan.blocks]
    assert "Pay rent" in titles and "Investor update" in titles


def test_plan_respects_work_hours_from_prefs_and_lunch():
    plan = dp.plan_day(world(), AssistPrefs(work_start="10:00", work_end="16:00"))
    assert plan.blocks[0].start >= datetime(2026, 12, 22, 10, 0, tzinfo=TZ)
    lunch_s, lunch_e = datetime(2026, 12, 22, 13, 0, tzinfo=TZ), datetime(2026, 12, 22, 13, 45, tzinfo=TZ)
    assert not any(b.start < lunch_e and b.end > lunch_s for b in plan.blocks)


def test_plan_avoids_calendar_events_and_reminders():
    meet = Busy(
        datetime(2026, 12, 22, 9, 0, tzinfo=TZ), datetime(2026, 12, 22, 11, 0, tzinfo=TZ), "Board call"
    )
    rem = Busy(
        datetime(2026, 12, 22, 11, 30, tzinfo=TZ),
        datetime(2026, 12, 22, 11, 45, tzinfo=TZ),
        "pills",
        "reminder",
    )
    plan = dp.plan_day(world(busy=[meet, rem]), AssistPrefs())
    for b in plan.blocks:
        assert b.end <= meet.start or b.start >= meet.end
        assert b.end <= rem.start or b.start >= rem.end
    assert [f.title for f in plan.fixed] == ["Board call", "pills"]


def test_deep_work_block_first_when_target_not_met():
    plan = dp.plan_day(world(deep_work_left=2), AssistPrefs(focus_min=90))
    first = plan.blocks[0]
    assert first.deep and first.minutes >= 90


def test_full_day_drops_due_items_with_a_reason():
    many = [Task(i, f"Task {i}", TODAY, 2, 120) for i in range(1, 9)]
    plan = dp.plan_day(world(tasks=many), AssistPrefs())
    assert plan.dropped and all("did not fit" in why for _t, why in plan.dropped)
    assert {t.id for t in plan.defer} == {t.id for t, _ in plan.dropped}
    assert len(plan.blocks) <= dp.MAX_BLOCKS


def test_late_evening_plans_nothing_and_offers_to_move():
    late = datetime(2026, 12, 22, 17, 50, tzinfo=TZ)
    plan = dp.plan_day(world(now=late), AssistPrefs())
    assert plan.note == "late" and not plan.blocks
    assert {t.id for t in plan.defer} == {1, 2}


def test_tomorrow_plan_uses_full_workday():
    late = datetime(2026, 12, 22, 20, 0, tzinfo=TZ)
    plan = dp.plan_day(world(now=late), AssistPrefs(), TODAY + timedelta(days=1))
    assert plan.blocks and plan.blocks[0].start == datetime(2026, 12, 23, 9, 0, tzinfo=TZ)


def test_lighter_day_leaves_more_slack():
    many = [Task(i, f"Task {i}", TODAY + timedelta(days=1), 2, 60) for i in range(1, 9)]
    normal = dp.plan_day(world(tasks=many), AssistPrefs())
    light = dp.plan_day(world(tasks=many, energy_low=True), AssistPrefs())
    assert sum(b.minutes for b in light.blocks) <= sum(b.minutes for b in normal.blocks)
    assert light.lighter


def test_next_action_prefers_overdue_and_says_why():
    n = dp.next_action(world(), AssistPrefs())
    assert n.task is not None and n.task.id == 2 and "overdue" in n.reason


def test_next_action_fits_before_something_soon():
    soon = Busy(NOW + timedelta(minutes=25), NOW + timedelta(minutes=55), "Standup")
    n = dp.next_action(world(busy=[soon]), AssistPrefs())
    assert n.before is soon and n.task is not None and dp.duration(n.task) <= 25


def test_next_action_empty_world():
    n = dp.next_action(world(tasks=[]), AssistPrefs())
    assert n.task is None


def test_shrink_keeps_three_and_moves_pressing_rest_two_a_day():
    many = [Task(i, f"T{i}", TODAY, 2, 30) for i in range(1, 9)]
    s = dp.shrink(world(tasks=many))
    assert len(s.keep) == 3
    assert len(s.moves) == 5
    days = [d for _t, d in s.moves]
    assert all(d > TODAY and d.weekday() < 5 for d in days)
    assert max(days.count(d) for d in set(days)) <= 2


def test_week_plan_spreads_overdue_on_light_days():
    tasks = [Task(i, f"Old {i}", TODAY - timedelta(days=i), 2) for i in range(1, 4)]
    tasks.append(Task(9, "Due thursday", date(2026, 12, 24), 2))
    wp = dp.week_plan(world(tasks=tasks))
    assert [t.id for t in wp.overdue] == [3, 2, 1]
    assert len(wp.spread) == 3 and all(d > TODAY for _t, d in wp.spread)
    assert any(d == date(2026, 12, 24) for d, _ in wp.by_day)


def test_world_parsers_skip_bad_rows():
    rows = [
        {"id": 1, "title": " A  b ", "due_date": "2026-12-22", "priority": 9},
        {"id": "x"},
        "junk",
        {"id": 2, "title": ""},
    ]
    ts = tasks_from(rows)
    assert len(ts) == 1 and ts[0].title == "A b" and ts[0].priority == 3
    rs = reminders_from(
        [
            {"id": 4, "title": "pills", "due_local": "2026-12-22 21:00", "status": "pending"},
            {"due_local": "bad"},
        ],
        TZ,
    )
    assert len(rs) == 1 and rs[0].instance_id == 4 and rs[0].at.hour == 21


def test_profile_work_hours_and_name():
    got = from_profile(
        [("identity", "My name is Asha and I run a startup."), ("routines", "I work 10 to 7 most days.")]
    )
    assert got == {"first_name": "Asha", "work_start": "10:00", "work_end": "19:00"}
    assert from_profile([("identity", "I'm Building things")]) == {}
