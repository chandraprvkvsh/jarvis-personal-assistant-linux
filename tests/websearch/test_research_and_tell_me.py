"""Found : "research X or Y and tell me which one fits" was not researched."""

import pytest

from personal_assistant.agent import websearch


@pytest.mark.parametrize(
    "text",
    [
        "Research whether a flat owner should fit a heat pump or a gas boiler, and tell me which one fits my home.",
        "Research standing desks and tell me what to look for",
    ],
)
def test_tell_me_which_one_is_part_of_the_research(text: str) -> None:
    it = websearch.detect(text)
    assert it is not None and it.research


@pytest.mark.parametrize(
    "text",
    [
        "Research standing desks and tell me what my tasks are",
        "Research standing desks and tell Meera which one is best",
        "Research standing desks and add a task to buy one",
    ],
)
def test_a_second_command_is_still_not_swallowed(text: str) -> None:
    assert websearch.detect(text) is None
