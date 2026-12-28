# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""105 gym minutes were logged in the Work app (focus-shield life_logs, "log gym 45 minutes"), yet the
assistant said "Zero exercise sessions this week" (it read only the Planner's Balance quick log) while the weekly review
said "gym: 1/2". One rule now, used by Balance, the weekly review and the context pack:

- exercise sessions this week = the larger of the Planner's count and focus-shield's gym days (the same session logged
  in both apps is not counted twice; a session logged in only one app is never lost);
- minutes come from focus-shield's gym logs (the Planner's Balance has no exercise minutes);
- the target stays the Planner's (the user's Balance target); focus-shield's own gym target is shown only where
  Balance has none.
"""

from __future__ import annotations

import pytest

from personal_assistant.adapters.balance import BalanceAdapter, focus_gym, gym_words, merge_focus, normalise
from personal_assistant.agent import balance_brief, context_pack

from .balance_fakes import FakePlanner, row, week_json

pytestmark = pytest.mark.anyio

FG = {
    "schema_version": 1,
    "generated_utc": "2026-12-23T10:00:00Z",
    "date": "2026-12-23",
    "inbox_unread": 1,
    "targets": [
        {"key": "gym", "done": 1, "target": 2, "pace": "on_track", "needed": 1, "days_left": 4,
         "minutes_week": 105, "minutes_today": 105, "count_today": 3},
        {"key": "outreach", "done": 3, "target": 10, "pace": "behind", "needed": 7, "days_left": 4,
         "minutes_week": None, "minutes_today": None, "count_today": None},
    ],
}  # fmt: skip


class FakeFocus:
    def __init__(self, body=FG, fail=False):
        self.body, self.fail, self.calls = body, fail, 0

    async def status(self):
        self.calls += 1
        if self.fail:
            raise RuntimeError("down")
        return self.body


def _week(done=0, available=True):
    return normalise(week_json(rows=[row("exercise", "body", 3, done, available=available)]))


def test_focus_gym_reads_whole_numbers_only():
    g = focus_gym(FG)
    assert g == {"done": 1, "target": 2, "minutes_week": 105, "minutes_today": 105, "count_today": 3}
    assert focus_gym({"targets": [{"key": "gym", "done": "1"}]}) is None
    assert focus_gym(None) is None and focus_gym({"targets": "x"}) is None


def test_zero_planner_sessions_plus_focus_gym_is_not_zero():
    w = merge_focus(_week(0), FG)
    ex = next(r for r in w.rows if r.metric == "exercise")
    assert (ex.done, ex.target, ex.minutes) == (1, 3, 105)
    line = balance_brief.row_sentence(ex, w.days_left)
    assert line.startswith("Exercise sessions: 1 of 3") and "105 min" in line


def test_the_same_session_in_both_apps_is_not_counted_twice():
    ex = next(r for r in merge_focus(_week(1), FG).rows if r.metric == "exercise")
    assert ex.done == 1
    ex = next(r for r in merge_focus(_week(2), FG).rows if r.metric == "exercise")
    assert ex.done == 2


def test_unavailable_planner_row_uses_focus_shield():
    ex = next(r for r in merge_focus(_week(available=False), FG).rows if r.metric == "exercise")
    assert ex.available and ex.done == 1 and ex.minutes == 105


def test_no_exercise_target_adds_focus_shield_row_with_its_target():
    w = merge_focus(normalise(week_json(rows=[row("deep_work", "startup", 5, 2)])), FG)
    ex = next(r for r in w.rows if r.metric == "exercise")
    assert (ex.done, ex.target, ex.minutes, ex.category) == (1, 2, 105, "health")


def test_without_focus_shield_nothing_changes():
    w = _week(0)
    assert merge_focus(w, None) == w and merge_focus(w, {"targets": []}) == w


async def test_adapter_snapshot_merges_and_survives_a_down_focus_shield():
    p = FakePlanner(week_json(rows=[row("exercise", "body", 3, 0)]))
    a = BalanceAdapter(p.adapter().cfg, transport=p.transport(), focus=FakeFocus())
    rep = await a.snapshot()
    assert next(r for r in rep.week.rows if r.metric == "exercise").done == 1
    a = BalanceAdapter(p.adapter().cfg, transport=p.transport(), focus=FakeFocus(fail=True))
    rep = await a.snapshot()
    assert rep.available and next(r for r in rep.week.rows if r.metric == "exercise").done == 0


def test_weekly_review_and_context_pack_say_the_same_gym_words():
    words = gym_words(FG["targets"][0])
    assert words == "gym: 1 of 2 days this week, 105 min (today 105 min in 3 logs)"
    cands = context_pack._focus_shield(FG, 0)
    text = " ".join(c.text for c in cands)
    assert words in text
    assert "schema version" not in text and "inbox unread" not in text
    assert "outreach: 3 of 10" in text
    gym = [c for c in cands if words in c.text]
    assert (
        len(gym) == 1 and gym[0].category == "health"
    )  # gym is health data: its own consent gate, never the
    assert all("gym" not in c.text for c in cands if c.category != "health")  # focus-shield (business) item
