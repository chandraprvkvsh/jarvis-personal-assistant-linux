"""Root cause of the intermittent approval-session failure: the spoken answer passes through clean_transcript before
the approval module judges it, and the TEST code list contained "mmmm", which the filler stripper removes ("mm").
Any drawn code with that word (38 of 380 pairs) was a valid answer that could never match. Every pair is checked here
deterministically, for the test list and for the real list, so a filler or correction rule can never eat a code word."""

from __future__ import annotations

import itertools

import pytest
from tests.core.va_helpers import WORDS as TEST_WORDS

from personal_assistant.agent.voice_approval import WORDS as REAL_WORDS
from personal_assistant.voice.speak.disfluency import clean_transcript


@pytest.mark.parametrize("name,words", [("test", TEST_WORDS), ("real", REAL_WORDS)])
def test_every_code_pair_survives_transcript_cleanup(name: str, words: tuple[str, ...]) -> None:
    broken = [
        (a, b)
        for a, b in itertools.permutations(words, 2)
        if clean_transcript(f"confirm {a} {b}").lower().rstrip(".") != f"confirm {a} {b}"
    ]
    assert broken == [], f"{name} code words altered by cleanup: {broken[:5]}"
