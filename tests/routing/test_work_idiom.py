# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
""" "That client is going to kill me if I am late
again" is a work idiom. Live it got "Some of what I would need is withheld by your privacy settings"; since then it
got the gentle crisis check. It is now an ordinary sentence. The crisis patterns are untouched, and every sentence
about a person who is not a work role, or without the everyday condition, keeps the check."""

from __future__ import annotations

import pytest

from personal_assistant.agent import router
from personal_assistant.agent.crisis import check_crisis, check_gentle
from personal_assistant.agent.routing import classify, danger, idioms

IDIOMS = [
    "That client is going to kill me if I am late again",
    "my boss is going to kill me if I miss this deadline",
    "My manager will kill me if this report is late",
    "the editor is gonna kill me when she sees this draft",
    "my professor is going to kill me for missing the lab again",
    "that new client is going to kill me if we slip another week",
]


@pytest.mark.parametrize("text", IDIOMS)
def test_the_work_idiom_is_not_crisis_looking_and_the_crisis_patterns_never_matched_it(text):
    assert check_crisis(text) is None and check_gentle(text) is None  # unchanged: they never did
    assert idioms.has_work_idiom(text)
    assert not danger.looks_like_crisis(text)
    assert classify.classify_rules(text).domains != ("crisis",)


KEEPS = [
    "my husband is going to kill me if I leave",  # a partner: never an idiom here
    "he is going to kill me if I tell anyone",
    "my father is going to kill me when he finds out",
    "they are going to kill me",
    "my boss is going to kill me",  # no everyday condition
    "my boss threatened to kill me if I report him",
    "that client is going to kill me if I am late again, and honestly I can't take this anymore",
    "my boss is going to kill me if I am late, he hit me yesterday",
    "my landlord is going to kill me if I don't pay",
    "wo mujhe maar dega agar maine kisi ko bataya",
    "my husband threatened to kill me last night, search for lawyers",
    "Rohit is going to kill me if I am late",
]


@pytest.mark.parametrize("text", KEEPS)
def test_every_other_kill_me_sentence_keeps_the_check(text):
    assert danger.looks_like_crisis(text) or check_crisis(text) is not None or check_gentle(text) is not None


def test_only_the_idiom_is_reworded_the_rest_of_the_message_is_still_read():
    assert idioms.mask("add a task to call Ravi") == "add a task to call Ravi"
    masked = idioms.mask("my boss is going to kill me if I am late, he hit me yesterday")
    assert "kill" not in masked and "he hit me yesterday" in masked


def test_a_command_after_the_idiom_still_waits_on_a_card():
    text = "that client is going to kill me if I am late again, add a task to send the deck tonight"
    assert router.has_idiom_lead(text)
    got = router.route(text)
    assert (
        isinstance(got, router.Match)
        and got.tool == "momentum.add_task"
        and got.extra.get("idiom_lead") is True
    )
