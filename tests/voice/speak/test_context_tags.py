# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""The advice path's context tags "[c3]" are for the screen. By voice, the salesperson heard
"your revised quote to Sharma traders is due tomorrow c three"."""

from __future__ import annotations

import pytest

from personal_assistant.voice.speak.normalise import speakable


@pytest.mark.parametrize(
    ("text", "want"),
    [
        (
            "Your quote to Sharma Traders is due tomorrow [c3].",
            "Your quote to Sharma Traders is due tomorrow.",
        ),
        (
            "Nothing is overdue [c6], and one task is due [c3][c12].",
            "Nothing is overdue, and one task is due.",
        ),
        ("Your balance targets are at zero [c1] [c2].", "Your balance targets are at zero."),
    ],
)
def test_context_tags_are_not_spoken(text, want):
    out = speakable(text)
    assert out == want
    assert "c three" not in out.lower() and "[" not in out


def test_other_brackets_and_words_are_kept():
    assert "the office" in speakable("I'll meet you at [the office] later")
