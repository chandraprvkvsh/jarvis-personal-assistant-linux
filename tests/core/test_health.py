# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""HAB-03, FIT-05 and FIT-14 of the scenario catalogue."""

from __future__ import annotations

import pytest

from personal_assistant.agent import log_intent
from personal_assistant.agent.daybook import readback


@pytest.mark.parametrize(
    ("text", "activity"),
    [("did 30 pushups", "30 pushups"), ("I did 25 squats this morning", "25 squats")],
)
def test_reps_are_proposed_as_a_health_log_that_keeps_the_count(text, activity):
    prop = log_intent.propose_log(text)
    assert isinstance(prop, log_intent.LogProposal)
    assert prop.tool == "vitalis.quick_log"  # HEALTH: still a card, nothing is written here
    assert prop.args == {"kind": "activity", "fields": {"activity": activity}}


@pytest.mark.parametrize("text", ["did i do 30 pushups?", "should i do 30 pushups", "did not do 30 pushups"])
def test_a_question_or_a_negation_about_reps_is_not_a_log(text):
    assert not isinstance(log_intent.propose_log(text), log_intent.LogProposal)


def test_rest_is_said_to_have_no_log():
    prop = log_intent.propose_log("log 2 hours of rest")
    assert isinstance(prop, log_intent.LogProposal)
    assert prop.tool == "notes.quick_note"
    assert prop.readback.startswith("No app has a rest log.")


def test_no_water_in_the_life_log_points_to_the_notes():
    q = {"metric": "sum", "type": "drink.water"}
    assert readback.answer(q, {"value": 0}) == readback.NO_WATER_LOGGED
    assert (
        readback.answer({"metric": "sum", "type": "drink.caffeine"}, {"value": 0})
        == "Nothing logged for that period."
    )
