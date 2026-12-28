"""Everyday phrases that the fast path saved in the wrong place, cut wrongly or missed."""

from __future__ import annotations

from datetime import date, datetime

import pytest

from personal_assistant.agent import router
from personal_assistant.config import user_tz

NOW = datetime(2026, 12, 23, 10, 0, tzinfo=user_tz())  # a Wednesday


def go(text: str) -> router.Match | router.Reply | None:
    return router.route(text, today=date(2026, 12, 23), now=NOW)


@pytest.mark.parametrize(
    ("said", "tool", "args"),
    [
        ("remember to call the bank at 4 pm", "momentum.add_reminder", {"title": "call the bank", "when": "2026-12-23T16:00"}),
        ("note to self: to call Ravi tomorrow at 9 am", "momentum.add_reminder", {"title": "call Ravi", "when": "2026-12-24T09:00"}),
        ("don't forget to pay rent on Friday", "momentum.add_task", {"title": "pay rent", "due_date": "2026-12-25"}),
    ],
)  # fmt: skip
def test_remember_to_do_something_at_a_time_is_a_reminder(said, tool, args):
    got = go(said)
    assert isinstance(got, router.Match) and (got.tool, got.args) == (tool, args)


def test_a_time_that_has_passed_is_asked_about_not_saved_as_a_memory():
    assert isinstance(go("remember to call the bank at 8 am"), router.Reply)


def test_a_repeating_one_reads_like_remind_me():
    assert go("remember to water the plants every Monday at 9 am") == go(
        "remind me to water the plants every Monday at 9 am"
    )


@pytest.mark.parametrize(
    "said",
    [
        "remember to buy milk",
        "remember that my flight is at 4 pm on Friday",
        "don't forget the board meeting is Tuesday",
        "remember I don't take calls before 11",
        "remember to never book calls before 11 am",
        "remember to always send the report on Friday",
        "remember Tomorrow Capital passed on us",
    ],
)
def test_facts_and_standing_wishes_stay_memories(said):
    got = go(said)
    assert isinstance(got, router.Match) and got.tool == "memory.remember"


@pytest.mark.parametrize(
    ("said", "text"),
    [
        ("jot that down: buy printer ink", "buy printer ink"),
        ("jot that down buy printer ink", "buy printer ink"),
        ("jot this down, buy printer ink", "buy printer ink"),
        ("note that down: buy printer ink", "buy printer ink"),
        ("jot down buy printer ink", "buy printer ink"),
        ("jot down: buy printer ink", "buy printer ink"),
        ("note that down payments are due", "down payments are due"),
        ("note that Meera prefers email", "Meera prefers email"),
        ("quick note: down 3 percent", "down 3 percent"),
    ],
)
def test_the_note_keeps_only_its_own_words(said, text):
    got = go(said)
    assert isinstance(got, router.Match) and (got.tool, got.args) == ("notes.quick_note", {"text": text})


@pytest.mark.parametrize("said", ["jot that down", "note that down", "jot this down.", "jot it down:"])
def test_jot_that_down_alone_is_not_a_note_called_down(said):
    assert go(said) is None


@pytest.mark.parametrize(
    "said",
    ["I'm done with the deck", "I am done with the deck", "I've finished the deck", "I have just completed the deck",
     "I'm finished with the deck", "just finished the deck", "done with the deck", "I finished the deck"],
)  # fmt: skip
def test_done_with_a_task(said):
    got = go(said)
    assert isinstance(got, router.Match)
    assert (got.kind, got.query, got.extra) == ("mark_done", "deck", {"soft": True})


@pytest.mark.parametrize("said", ["I'm done with everything", "I'm done with it", "I have a deck to finish"])
def test_not_a_task(said):
    assert go(said) is None


@pytest.mark.parametrize(
    "said",
    [
        "I did deep work for two hours",
        "had deep work for 2 hours",
        "did deep work for 2 hours on the pricing model",
    ],
)
def test_deep_work_said_with_did(said):
    got = go(said)
    assert isinstance(got, router.Match) and got.args == {"kind": "deep_work", "minutes": 120}


@pytest.mark.parametrize(
    "said", ["what's today's date?", "what is today's date", "what day is today", "what date is it today"]
)
def test_the_date(said):
    got = go(said)
    assert isinstance(got, router.Match) and got.tool == "time.now"


@pytest.mark.parametrize("said", ["what are my top goals this quarter", "show me my main goals"])
def test_top_goals(said):
    got = go(said)
    assert isinstance(got, router.Match) and got.tool == "momentum.goals"
