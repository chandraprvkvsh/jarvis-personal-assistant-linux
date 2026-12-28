# mypy: allow-untyped-defs, allow-incomplete-defs
"""The words that pause and resume Jarvis. Whole utterances only."""

from __future__ import annotations

import pytest

from personal_assistant.voice.pause_words import addressed, is_pause, is_resume


@pytest.mark.parametrize("t", [
    "pause Jarvis", "Pause Jarvis.", "hey jarvis, pause jarvis", "Jarvis, stop listening", "stop listening",
    "please stop listening", "okay jarvis stop listening now", "turn off hands-free", "turn hands free off",
    "hands-free off", "pause listening", "mute yourself", "paws jarvis", "pause Jervis", "Jarvis sunna band karo",
])  # fmt: skip
def test_pause(t):
    assert is_pause(t)


@pytest.mark.parametrize("t", [
    "", "pause", "Jarvis, pause", "stop", "stop the music", "pause the timer", "remind me to stop listening to him",
    "why did you stop listening", "should I pause Jarvis", "pause jarvis?", "don't stop listening",
    "pause jarvis at five", "he said pause jarvis",
])  # fmt: skip
def test_not_pause(t):
    assert not is_pause(t)


def test_addressed_by_name():
    assert addressed("pause Jarvis") and addressed("paws jervis")
    assert not addressed("stop listening")


@pytest.mark.parametrize(
    "t", ["resume Jarvis", "unpause jarvis", "start listening", "turn on hands-free", "Jarvis resume"]
)
def test_resume(t):
    assert is_resume(t) and not is_pause(t)


def test_long_input_is_cheap():
    assert not is_pause("jarvis " * 20000)
    assert not is_resume("please " * 20000)
