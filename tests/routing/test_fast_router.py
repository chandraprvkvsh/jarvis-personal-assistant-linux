# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""The fast router filed exercise minutes as a distraction and missed
"distracted on YouTube for 20 minutes", "my goals" and "slept 7 hours". Rule level; whole turns are in
tests/e2e_scenarios/test_routing_turns.py."""

from __future__ import annotations

from datetime import datetime

import pytest

from personal_assistant.agent import router

NOW = datetime(2026, 12, 22, 15, 0)


def route(text):
    return router.route(text, today=NOW.date(), now=NOW)


@pytest.mark.parametrize(
    "text",
    [
        "log 30 min yoga",
        "log 30 minutes of yoga",
        "Logged 35 minutes of badminton",
        "log 30 min of pilates",
        "log 40 minutes of swimming",
        "logged 20 mins of stretching",
        "log 45 min tennis",
    ],
)
def test_exercise_minutes_are_never_a_distraction(text):
    m = route(text)
    assert not (isinstance(m, router.Match) and m.tool == "focus_shield.log_distraction"), m


@pytest.mark.parametrize(
    ("text", "cat", "mins"),
    [
        ("distracted on YouTube for 20 minutes", "youtube", 20),
        ("I got distracted on YouTube for 20 minutes", "youtube", 20),
        ("got distracted by reels for an hour", "reels", 60),
        ("i was distracted by instagram for 45 min", "instagram", 45),
        ("got distracted for 30 minutes on twitter", "twitter", 30),
        ("youtube pe 20 minute distract ho gaya", "youtube", 20),
        ("log 45 minutes of reddit", "reddit", 45),
    ],
)
def test_distraction_reports_reach_focus_shield(text, cat, mins):
    m = route(text)
    assert isinstance(m, router.Match) and m.tool == "focus_shield.log_distraction", m
    assert m.args == {"category_name": cat, "minutes": mins}


@pytest.mark.parametrize(
    "text",
    ["my goals", "what are my goals", "show my goals", "show me my goals", "list my goals", "what are my goals?",
     "mere goals kya hain", "mere goals dikhao", "goals"],
)  # fmt: skip
def test_goals_are_read_from_momentum(text):
    m = route(text)
    assert isinstance(m, router.Match) and m.tool == "momentum.goals", m


@pytest.mark.parametrize(
    "text", ["my goals for the pitch are unclear", "what are my goals in life", "set my goals"]
)
def test_other_goal_sentences_are_not_the_goals_read(text):
    assert route(text) is None


@pytest.mark.parametrize(
    ("text", "hours"),
    [("slept 7 hours", "7"), ("I slept 7 hours", "7"), ("slept 6.5 hours last night", "6.5"), ("7 ghante soya", "7"),
     ("log that I slept 7 hours", "7")],
)  # fmt: skip
def test_slept_hours_is_a_vitalis_sleep_log(text, hours):
    m = route(text)
    assert isinstance(m, router.Match) and m.tool == "vitalis.quick_log", m
    assert m.args["kind"] == "sleep" and m.args["fields"]["night_of"] == "2026-12-21"
    assert hours in m.args["fields"]["notes"]


@pytest.mark.parametrize(
    "text", ["slept badly, what should I do", "I slept 4 hours and I have a pitch at 10"]
)
def test_sleep_talk_is_not_a_log_command(text):
    assert route(text) is None
