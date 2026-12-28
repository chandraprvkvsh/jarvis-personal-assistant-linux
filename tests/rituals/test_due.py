# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
import dataclasses

import pytest

import personal_assistant.rituals as rituals
from personal_assistant.rituals.models import RitualPrompt


def test_ritual_prompt_is_a_stable_frozen_dataclass():
    assert [f.name for f in dataclasses.fields(RitualPrompt)] == [
        "kind",
        "text",
        "priority",
        "category",
        "id",
    ]
    p = RitualPrompt("k", "t", 1, "general", "i")
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.kind = "x"


def test_module_level_due_today_uses_the_bound_service_and_is_empty_when_unbound(svc, clock):
    rituals.bind(None)
    assert rituals.due_today(clock()) == []
    rituals.bind(svc)
    try:
        svc.decisions.add_decision("d", ["a"], 60, "2026-12-22")
        out = rituals.due_today(clock())
        assert [p.kind for p in out] == ["decision.review"]
    finally:
        rituals.bind(None)


def test_weekly_review_prompt_from_review_weekday_until_answered(svc, clock):
    # Tuesday: before the default Friday review day
    assert svc.due_today(mark=False) == []
    clock.advance(days=3)  # Friday
    assert [p.kind for p in svc.due_today(mark=False)] == ["weekly_review"]
    svc.week.answer("commitment", "ship")
    assert svc.due_today(mark=False) == []
    svc.settings.update({"weekly_review_enabled": False})
    clock.advance(days=7)
    assert svc.due_today(mark=False) == []


def test_decision_checkback_surfaces_on_the_date_then_once_more_a_week_late_then_stops(svc, clock):
    svc.settings.update({"weekly_review_enabled": False})  # isolate the decision prompts
    d = svc.decisions.add_decision("Hire now", ["hire"], 60, "2026-12-24")
    assert svc.due_today() == []
    clock.advance(days=2)  # the check-back date
    (p,) = svc.due_today()
    assert p.kind == "decision.review" and p.id == f"decision:{d}" and "Hire now" in p.text
    assert svc.due_today() == []  # once
    clock.advance(days=7)
    assert [x.id for x in svc.due_today()] == [f"decision:{d}"]  # a gentle second time
    clock.advance(days=3)
    assert svc.due_today() == []  # then it stays on the user's screen only
    assert svc.decisions.overdue(clock().date())[0]["id"] == d


def test_reviewed_decisions_stop_surfacing(svc, clock):
    d = svc.decisions.add_decision("x", ["a"], 60, "2026-12-22")
    svc.decisions.review(d, "worked")
    assert svc.due_today(mark=False) == []


def test_premortem_checkback_surfaces_and_closes(svc, clock):
    pid = svc.decisions.add_premortem("Launch in Jan", ["too early"], "2026-12-22")
    (p,) = svc.due_today()
    assert p.kind == "premortem.checkback" and p.id == f"premortem:{pid}"
    svc.decisions.close_premortem(pid)
    assert svc.due_today(mark=False) == []


def test_private_decision_text_is_generic_in_prompts(svc, clock):
    svc.decisions.add_decision("PRIVATE move cities", ["a"], 60, "2026-12-22", category="relationship")
    (p,) = svc.due_today(mark=False)
    assert "PRIVATE" not in p.text and p.category == "relationship"
    svc.settings.update({"speak_private": True})
    (p,) = svc.due_today(mark=False)
    assert "PRIVATE" in p.text


def test_daily_cap_keeps_highest_priority_and_the_rest_wait_for_tomorrow(svc, clock):
    svc.settings.update({"daily_prompt_cap": 1})
    clock.advance(days=3)  # Friday: the weekly review is due too
    svc.decisions.add_decision("a", ["x"], 60, "2026-12-25")
    out = svc.due_today()
    assert [p.kind for p in out] == ["decision.review"]  # priority 3 beats the weekly review (2)
    assert svc.due_today() == []  # the cap for today is used up
    assert [p.kind for p in svc.due_today(mark=False)] == [
        "weekly_review"
    ]  # the user's screen still lists it
    clock.advance(days=1)
    assert [p.kind for p in svc.due_today()] == ["weekly_review"]


def test_cap_zero_silences_proactive_prompts(svc, clock):
    svc.settings.update({"daily_prompt_cap": 0})
    svc.decisions.add_decision("a", ["x"], 60, "2026-12-22")
    assert svc.due_today() == []
    assert len(svc.due_today(mark=False)) == 1


def test_quiet_hours_return_nothing_unless_the_owner_screen_asks(svc, clock):
    svc.decisions.add_decision("a", ["x"], 60, "2026-12-22")
    clock.at(23)
    assert svc.due_today() == []
    assert len(svc.due_today(respect_quiet=False, mark=False)) == 1


def test_model_visible_view_never_includes_private_categories(svc, clock):
    svc.decisions.add_decision("public", ["x"], 60, "2026-12-22")
    svc.decisions.add_decision("priv", ["x"], 60, "2026-12-22", category="health")
    svc.rel.add_ifthen("when home", "call Mum", name="Mum")
    out = svc.due_model_visible()
    assert {p.category for p in out} <= {"general", "startup"}
    assert len(out) == 1 and "public" in out[0].text
