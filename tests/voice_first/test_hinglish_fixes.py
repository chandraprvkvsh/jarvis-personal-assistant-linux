"""Item 9: the cheapest Hinglish improvement with no added latency: a table of how the English-only Whisper writes
common Hinglish command words (measured on synthetic Kokoro Hindi voices; rules derived from hf_alpha, hm_omega
and af_heart only, so hf_beta, hm_psi and am_adam stay held out). English sentences must not change."""

from __future__ import annotations

import pytest

from personal_assistant.voice.speak.disfluency import clean_transcript
from personal_assistant.voice.speak.hinglish import fix_hinglish


@pytest.mark.parametrize(
    "heard,want",
    [
        ("Planar Start Caroe", "planner start karo"),
        ("Planner Start Caro", "planner start karo"),
        ("Vitalis Bandkaro", "Vitalis band karo"),
        ("Why Talis Bandh Karo?", "Vitalis band karo"),
        ("Vitalis Band Caro", "Vitalis band karo"),
        ("Planar Chalu Karu", "planner chalu karo"),
        ("Planner Chalo Caro", "planner chalu karo"),
        ("Marmar colloe", "voicelog kholo"),
        ("Mermer Colo.", "voicelog kholo"),
        ("Work Ab Band Careau", "work app band karo"),
        ("Subchal rahahekya", "sab chal raha hai kya"),
        ("Sabchal Roha Haikaya", "sab chal raha hai kya"),
    ],
)
def test_measured_mishearings_are_fixed(heard: str, want: str) -> None:
    assert fix_hinglish(heard).lower().rstrip("?.") == want.lower()


@pytest.mark.parametrize(
    "english",
    [
        "Call Carol tomorrow",
        "Caro said hi",
        "the planar graph is done",
        "I can't do it without you",
        "book the colo facility",
        "start the planner",
        "add a task to buy milk",
        "is everything running",
        "Subscribe to the channel",
        "band practice at five",
    ],
)
def test_english_is_unchanged(english: str) -> None:
    assert fix_hinglish(english) == english


def test_wired_into_the_transcript_cleanup() -> None:
    assert clean_transcript("Planar Start Caroe").lower() == "planner start karo"
