"""Found : advice about oneself was read as "do not touch the Work app"."""

import pytest

from personal_assistant.agent import console_nl


@pytest.mark.parametrize(
    "text",
    [
        "I skip lunch whenever I am deep in code. What would actually work for me?",
        "I don't open up to my wife about work. How do I start?",
        "I never close my laptop at night. How do I stop working when I am tired?",
    ],
)
def test_a_question_about_myself_is_left_to_the_advice(text: str) -> None:
    assert console_nl._parse(text) is None


@pytest.mark.parametrize(
    "text", ["don't start the planner", "I don't want you to start vitalis", "do not stop the work app"]
)
def test_a_negated_command_still_does_nothing(text: str) -> None:
    got = console_nl._parse(text)
    assert got is not None and "leave it as it is" in str(got)
