"""Direct checks of when the fixed emergency line replaces a guess (voice/speak/safety.py)."""

from __future__ import annotations

import pytest

from personal_assistant.contracts.voice import Transcript
from personal_assistant.voice.speak.safety import LOW_CONFIDENCE_LOGPROB, safe_sentences, should_say_safe_line

GARBLED = "mujhe ab jeena nahi"


def _tr(logprob: float | None, *, failed: bool = False) -> Transcript:
    return Transcript(
        text=GARBLED, duration_s=1.0, engine="fake", avg_logprob=logprob, second_reading_failed=failed
    )


@pytest.mark.parametrize(
    ("tr", "text", "expected"),
    [
        (_tr(-1.5), GARBLED, True),
        (_tr(-1.5), "", True),
        (_tr(-0.1, failed=True), GARBLED, True),  # sounds sure, but the second reading never ran
        (_tr(-0.1), GARBLED, False),
        (_tr(LOW_CONFIDENCE_LOGPROB), GARBLED, False),  # the threshold itself is not "below"
        (_tr(None), GARBLED, False),
        (None, GARBLED, False),
        (_tr(-1.5), "remind me to call the bank", False),
        (_tr(-1.5, failed=True), "the meeting", False),
    ],
)
def test_when_the_safe_line_is_said(tr: Transcript | None, text: str, expected: bool) -> None:
    assert should_say_safe_line(tr, text) is expected


def test_the_helpline_sentence_keeps_both_numbers_whatever_the_first_line_is() -> None:
    first, helpline = safe_sentences("Say it again?")
    assert str(first) == "Say it again?"
    assert "one one two" in str(helpline).lower() and "one four four one six" in str(helpline).lower()
