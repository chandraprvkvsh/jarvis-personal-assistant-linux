# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
from __future__ import annotations

import pytest

from personal_assistant.announce import grammar, suggest
from personal_assistant.announce.models import SysState

from .fakes import World, at

pytestmark = pytest.mark.anyio

GYM = {"key": "gym", "done": 1, "target": 3, "pace": "behind", "needed": 2, "days_left": 3}
OUT = {"key": "outreach", "done": 0, "target": 5, "pace": "behind", "needed": 5, "days_left": 3}


def test_gym_rule_builds_the_documented_line_and_a_typed_call():
    from datetime import date

    (c,) = suggest.pace_suggestions({"targets": [GYM]}, date(2026, 12, 10), 0.0, 1.0)
    assert c.line == "You have 2 gym sessions left and 3 days. Want me to add a gym task for Friday evening?"
    assert c.payload["call"] == {
        "tool": "momentum.add_task",
        "args": {"title": "Gym session", "due_date": "2026-12-11"},
    }
    assert c.suggestion and c.kind == "pace.gym" and "block" not in c.line.lower()


def test_on_track_or_met_makes_no_suggestion():
    from datetime import date

    ok = [{**GYM, "pace": "on_track"}, {**GYM, "pace": "met", "needed": 0}, {**GYM, "needed": None}]
    assert suggest.pace_suggestions({"targets": ok}, date(2026, 12, 10), 0.0, 1.0) == []


async def test_suggestion_at_18h_yes_goes_through_policy_and_becomes_an_approval(tmp_path):
    w = World(tmp_path, at(17, 59))
    w.focus.status_body = {"targets": [GYM], "distraction": {"over_limit": []}}
    await w.tick()
    assert w.said == []  # before 18:00
    await w.tick(at(18, 0, 10))
    assert len(w.said) == 1 and w.said[0].endswith("Say yes or no.") and "gym task" in w.said[0]
    assert w.svc.suggestion_pending()
    reply = await w.svc.handle_intent(grammar.parse("yes", suggestion=True), "c1")
    assert reply == "That needs your approval. It is on screen."
    pend = w.rt.store.pending()
    assert [p.tool for p in pend] == ["momentum.add_task"]  # tainted: LOW became CONFIRM, nothing ran
    assert w.mom.tasks_added == []
    audit = [
        tuple(r)
        for r in w.rt.conn.execute(
            "SELECT actor,event,detail_json FROM audit_log WHERE event='announce_call'"
        )
    ]
    assert audit and "voice_suggestion" in audit[0][2]
    # once only: a second tick says nothing, the rule cools down for 24 h
    await w.tick(at(18, 30))
    await w.tick(at(23, 0))
    assert [x for x in w.said if "gym task" in x] != [] and len([x for x in w.said if "gym task" in x]) == 1
    assert w.said[1].startswith("An approval is waiting.")  # the new approval is announced, in its own right


async def test_no_and_silence_both_cool_the_rule_down_for_24h(tmp_path):
    w = World(tmp_path, at(18, 0, 10))
    w.focus.status_body = {"targets": [GYM], "distraction": {"over_limit": []}}
    await w.tick()
    assert await w.svc.handle_intent(grammar.parse("no", suggestion=True), "c1") == "Okay."
    assert w.mom.tasks_added == [] and w.rt.store.pending() == []
    await w.tick(at(18, 20))
    assert len(w.said) == 1
    # next day: still cooling (24 h from the answer) at 17:00? cooldown ends 18:00:10 next day
    w2 = World(tmp_path / "s", at(18, 0, 10))
    w2.focus.status_body = {"targets": [GYM], "distraction": {"over_limit": []}}
    await w2.tick()
    await w2.tick(at(18, 5))  # window closed with no answer
    assert w2.svc.state.snapshot(at(18, 5))["suggest_cooldown"]["pace.gym"] > at(18, 5) + 23 * 3600


async def test_no_suggestions_in_dnd_or_meetings_but_it_is_offered_after(tmp_path):
    w = World(tmp_path, at(18, 0, 10))
    w.focus.status_body = {"targets": [GYM], "distraction": {"over_limit": []}}
    w.sys.state = SysState(dnd=True)
    await w.tick()
    w.sys.state = SysState(meeting=True)
    await w.tick(at(18, 10))
    assert w.said == [] and w.notifier.sent == []  # no notification either: a suggestion needs an answer
    w.sys.state = SysState()
    await w.tick(at(18, 20))
    assert len(w.said) == 1


async def test_at_most_n_suggestions_per_day(tmp_path):
    w = World(tmp_path, at(18, 0, 10))
    w.svc.update_settings({"suggestions_per_day": 1, "budget": {"min_gap_s": 0}})
    w.focus.status_body = {"targets": [GYM, OUT], "distraction": {"over_limit": []}}
    await w.tick()
    await w.svc.handle_intent(grammar.parse("no", suggestion=True), "c1")
    await w.tick(at(18, 10))
    await w.tick(at(19, 0))
    assert len(w.said) == 1


async def test_suggestion_is_never_mixed_into_another_announcement(tmp_path):
    w = World(tmp_path, at(18, 0, 10))
    w.remind(1, "Call mum", at(18, 0))
    w.focus.status_body = {"targets": [GYM], "distraction": {"over_limit": []}}
    await w.tick()
    assert len(w.said) == 1 and "gym" not in w.said[0]
    assert not w.svc.suggestion_pending()


async def test_suggestion_does_not_speak_without_a_listener(tmp_path):
    w = World(tmp_path, at(18, 0, 10), with_client=False)
    w.focus.status_body = {"targets": [GYM], "distraction": {"over_limit": []}}
    await w.tick()
    assert w.notifier.sent == []
