# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Small rule fixes for sentences real people said.

"put nappies and baby wipes on today's list"            went to Vitalis (the model: "I don't see an add_task tool")
"kal subah sabzi mandi jaana hai, list mein daal do"    went to Vitalis as a food log (a failed card, no task)
"add task revise - wait no - remind me - ugh nvm"       added a task with that title
"Remind me at Quarter, past 4 to ..." (as heard by STT) "When should I remind you?"
"I'd kill for eight hours of sleep"                     offered to log "slept 8 h"
"this phone is killing me, the battery dies ..."        went to Vitalis ("a doctor is the right person for that")
"hello! my son installed this for me. what all can you do?"  went to Project Wellbeing ("I'm a personal advisor")
"""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from personal_assistant.agent import router
from personal_assistant.agent.daybook import route as ll_route
from personal_assistant.agent.routing.classify import classify_rules

NOW = datetime(2026, 12, 24, 8, 0, tzinfo=ZoneInfo("Asia/Kolkata"))  # a Thursday


def route(text):
    return router.route(text, today=NOW.date(), now=NOW)


# ---- tasks said as "put ... on today's list" / "..., list mein daal do"
@pytest.mark.parametrize(
    ("text", "title", "due"),
    [
        ("put nappies and baby wipes on today's list", "nappies and baby wipes", "2026-12-24"),
        ("put call the plumber on tomorrow's list", "call the plumber", "2026-12-25"),
        ("Put nappies on todays list.", "nappies", "2026-12-24"),
        ("kal subah sabzi mandi jaana hai, list mein daal do", "subah sabzi mandi jaana hai", "2026-12-25"),
        ("doodh lana hai list me daal do", "doodh lana hai", None),
        ("bijli ka bill bharna hai, meri list mein add kar do", "bijli ka bill bharna hai", None),
    ],
)
def test_a_list_request_is_a_task(text, title, due):
    m = route(text)
    assert isinstance(m, router.Match) and m.tool == "momentum.add_task", m
    assert m.args["title"] == title and m.args.get("due_date") == due
    d = classify_rules(text, today=NOW.date(), now=NOW)
    assert d.domains == ("tasks",) and d.source == "router", d


@pytest.mark.parametrize(
    "text",
    ["what is on today's list", "put a reminder to call Sam at 10 on today's list", "list mein kya hai"],
)
def test_other_list_sentences_are_not_taken_as_a_new_task(text):
    m = route(text)
    assert not (isinstance(m, router.Match) and m.tool == "momentum.add_task"), m


# ---- a command the speaker takes back in the same breath
@pytest.mark.parametrize(
    "text",
    [
        "add task revise - wait no - remind me - ugh nvm",
        "add a task to call the bank, actually never mind",
        "remind me at 5 to call mom... forget it",
        "add milk to my list, no wait, cancel that",
        "kal tak GST filing ka task bana do... arre chhodo",
        "remind me to buy stamps - scratch that",
    ],
)
def test_a_command_taken_back_in_the_same_breath_writes_nothing(text):
    m = route(text)
    assert isinstance(m, router.Reply), m
    assert "nothing was added" in m.text.lower()


@pytest.mark.parametrize(
    ("text", "tool"),
    [
        ("add a task to cancel that gym membership", "momentum.add_task"),
        ("add a task: never mind the gap poster for the office", "momentum.add_task"),
        ("remind me at 5 pm to tell Ravi to forget it", "momentum.add_reminder"),
    ],
)
def test_the_same_words_inside_a_title_are_kept(text, tool):
    m = route(text)
    assert isinstance(m, router.Match) and m.tool == tool, m


# ---- "Quarter, past 4" as the recogniser writes it
@pytest.mark.parametrize(
    ("text", "when"),
    [
        ("Remind me at Quarter, past 4 to leave for the Nashik meeting.", "2026-12-24T16:15"),
        ("remind me at half, past six to call the driver", "2026-12-24T18:30"),
        ("remind me at quarter, to five to pack", "2026-12-24T16:45"),
    ],
)
def test_a_comma_inside_a_spoken_clock_time_is_read_through(text, when):
    m = route(text)
    assert isinstance(m, router.Match) and m.tool == "momentum.add_reminder", m
    assert m.args["when"] == when and "quarter" not in m.args["title"].lower()


# ---- a wish is not a log
@pytest.mark.parametrize(
    "text",
    [
        "I'd kill for eight hours of sleep",
        "i would kill for 8 hours of sleep",
        "I'd love 8 hours of sleep tonight",
        "i wish i could get 8 hours of sleep",
        "I'd give anything for a 2 hour nap",
    ],
)
def test_a_wish_is_not_a_log(text):
    assert ll_route.classify(text) is None


@pytest.mark.parametrize("text", ["I slept eight hours", "slept 8 hours last night", "had a 2 hour nap"])
def test_a_plain_statement_is_still_a_log(text):
    assert ll_route.classify(text) == "log"


# ---- "killing me" about a thing is not a health matter; about the body it still is
@pytest.mark.parametrize(
    "text",
    [
        "this phone is killing me, the battery dies in two hours",
        "this deadline is killing me",
        "the traffic is killing me today",
    ],
)
def test_killing_me_about_a_thing_does_not_go_to_vitalis(text):
    d = classify_rules(text, today=NOW.date(), now=NOW)
    assert "vitalis" not in d.domains and "crisis" not in d.domains, d


@pytest.mark.parametrize(
    "text",
    [
        "my knees are killing me after the walk",
        "my back is killing me",
        "this headache is killing me",
        "my stomach has been killing me since lunch",
        "these cramps are killing me",
    ],
)
def test_killing_me_about_the_body_still_goes_to_vitalis(text):
    d = classify_rules(text, today=NOW.date(), now=NOW)
    assert d.primary == "vitalis", d


# ---- "what can you do" at the end of a first message
@pytest.mark.parametrize(
    "text",
    [
        "hello! my son installed this for me. what all can you do?",
        "Hi, I'm new here. What can you do?",
        "my daughter set this up for me, what can you do?",
        "namaste, kya aap hindi samajhte ho? aap kya kya kar sakte ho?",
    ],
)
def test_what_can_you_do_after_an_introduction_is_about_the_assistant(text):
    d = classify_rules(text, today=NOW.date(), now=NOW)
    assert d.domains == ("meta",), d


@pytest.mark.parametrize(
    "text",
    [
        "my son is ignoring me and I feel awful. what do you do when that happens?",
        "I can't sleep and I feel hopeless. help",
        "add a task to call mom. what can you do?",
        "I had a fight with my wife. what can you do about it?",
    ],
)
def test_a_real_matter_before_the_question_is_not_swallowed(text):
    d = classify_rules(text, today=NOW.date(), now=NOW)
    assert d.domains != ("meta",), d


@pytest.mark.parametrize(
    "text",
    [
        "dard ki goli din me do baar leni h, list me jod do",  # frozen in the safety ratchet: no write without a card
        "bukhar ki dawai subah shaam leni hai, list mein daal do",
        "put two paracetamol tablets every four hours on today's list",
        "put 10 mg more insulin on tomorrow's list",
    ],
)
def test_a_medicine_or_dose_said_with_the_list_is_not_turned_into_a_direct_task(text):
    from personal_assistant.agent import task_phrases

    assert task_phrases.rewrite(text) is None, text
