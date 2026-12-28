"""a spoken request that takes itself back at the end ("..., actually no, forget it") is
dropped, nothing is written and no model is asked; a request that only mentions such words is not."""

from __future__ import annotations

import pytest

from personal_assistant.voice.speak.cancel import takes_itself_back


@pytest.mark.parametrize(
    "text",
    [
        "add a task to book flights, actually no, forget it",
        "Add a task to book flights, actually known for getting it.",  # base.en on Kokoro, measured
        "remind me to call mom, never mind",
        "add a task to buy milk, scratch that",
        "log 30 minutes of youtube. Cancel that.",
        "add a task to email Ravi, no wait, forget it",
        "add a task to book flights... nah, forget about it",
        "Add a task to book flights, actually no, forget it here.",
    ],
)
def test_taken_back(text: str) -> None:
    assert takes_itself_back(text)


@pytest.mark.parametrize(
    "text",
    [
        "add a task to forget it all at the beach",
        "remind me to never mind the gap on the slides",
        "add a task: cancel that subscription",
        "add a task to call Ravi, no wait, call Priya",
        "forget it",  # bare: the session's stop and cancel words handle it
        "what does scratch that mean",
        "add a task to watch Forget It Jake",
        "",
    ],
)
def test_not_taken_back(text: str) -> None:
    assert not takes_itself_back(text)
