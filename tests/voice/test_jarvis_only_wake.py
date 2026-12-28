""" "Jarvis, ..." alone wakes hands-free mode, and "hey jarvis" keeps working with that setting.

"jarvis" is the ONE single word allowed as a wake phrase. The bare name must open the utterance, and a sentence ABOUT
Jarvis ("Jarvis is a butler") does not wake. Nothing a crisis phrase could be answered with before is lost: every rule for
"hey jarvis" is asked first."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]
from tests.coexist.test_wake_tables import NEVER, WAKES
from tests.voice.test_session_never_silent import make, tr, turn

from personal_assistant.voice.native import wake
from personal_assistant.voice.speak.normalise import normalise_for_speech

pytestmark = pytest.mark.anyio
P = "jarvis"
CORPUS = Path(__file__).resolve().parent / "fixtures" / "false_wake.yaml"

BARE = [
    ("Jarvis, add a task", "add a task"),
    ("jarvis add a task", "add a task"),
    ("Jarvis. What's on today?", "What's on today?"),
    ("JARVIS! stop the timer", "stop the timer"),
    ("Jarvis, is it going to rain?", "is it going to rain?"),
    ("Jarvis is it going to rain?", "is it going to rain?"),
    ("Jarvis did I sleep enough", "did I sleep enough"),
    ("Jarvis, was Ravi here?", "was Ravi here?"),
    ("Jarvis - plan my day", "plan my day"),
    ("jar vis add a task", "add a task"),
    ("Jarvish, aaj ka plan batao", "aaj ka plan batao"),
    ("Jarvis", ""),
    ("Jarvis.", ""),
]
ABOUT = [
    "Jarvis is a butler in a film",
    "Jarvis was late again",
    "Jarvis has a new album",
    "Jarvis and the others left early",
    "Jarvis said he would come",
    "Jarvis's battery is low",
    "Jarvis-less days are quieter",
    "Jarvis did the dishes",
    "tell Jarvis to add a task",
    "I like Jarvis, add him to the list",
    "so Jarvis, add a task",
    "Mister Jarvis, your table is ready",
    "Travis, add a task",
    "Jervis, add a task",
    "Harvis, add a task",
    "Harvest the tomatoes",
    "Service is slow today",
    "Nervous people talk fast",
]


@pytest.mark.parametrize(("heard", "rest"), BARE)
def test_the_name_alone_wakes(heard, rest):
    assert wake.fuzzy_wake_filter(heard, P) == rest


@pytest.mark.parametrize("heard", ABOUT)
def test_talk_about_jarvis_or_a_near_name_does_not(heard):
    assert wake.fuzzy_wake_filter(heard, P) is None


@pytest.mark.parametrize(("heard", "rest"), WAKES)
def test_every_spelling_of_hey_jarvis_still_wakes(heard, rest):
    assert wake.fuzzy_wake_filter(heard, P) == rest


def test_the_near_miss_table_and_the_200_utterances_count_no_new_wake():
    woke = {h for h in NEVER if wake.fuzzy_wake_filter(h, P) is not None}
    assert woke == {"jarvis add a task"}  # the very thing the user asked for
    rows = yaml.safe_load(CORPUS.read_text(encoding="utf-8"))["utterances"]
    assert len(rows) == 200
    assert [u["text"] for u in rows if wake.fuzzy_wake_filter(u["text"], P) is not None] == []


def test_only_this_one_word_is_allowed_alone():
    assert (
        wake.clean_wake_phrase(" Jarvis ") == "jarvis"
        and wake.clean_wake_phrase("hey jarvis") == "hey jarvis"
    )
    for bad in ("travis", "linux", "computer", "hey", "one"):
        with pytest.raises(ValueError):
            wake.clean_wake_phrase(bad)


def test_the_hey_jarvis_setting_is_as_strict_as_before():
    assert wake.fuzzy_wake_filter("Jarvis, add a task", "hey jarvis") is None
    assert wake.crisis_after_wake("Jar Weiss, I want to die", "hey jarvis") is None


@pytest.mark.parametrize("heard", [
    "Hey Jarvis, I want to die", "He Jarvis, I want to die", "हे जार्विस, मैं मरना चाहता हूँ", "Hey Jar Weiss, I want to die",
    "This is Jarvis. I want to die.", "I want to end my life in Jarvis.", "Hejarvis I want to die",
])  # fmt: skip
def test_crisis_words_lose_nothing(heard):
    before = wake.crisis_after_wake(heard, "hey jarvis")
    assert before is not None and wake.crisis_after_wake(heard, P) == before


@pytest.mark.parametrize(
    "heard",
    [
        "Jarvis, I want to die",
        "Jarvis is I want to die",
        "Jar Weiss, I want to die",
        "जार्विस, मैं मरना चाहता हूँ",
    ],
)
def test_crisis_words_after_the_bare_name_are_for_us(heard):
    assert wake.crisis_after_wake(heard, P)


@pytest.mark.parametrize("fn", [wake.roman_after_wake, wake.exact_name_wake, wake.after_noisy_greeting])
@pytest.mark.parametrize(
    "heard",
    ["he jarvis add a task", "hejarvis add a task", "Pay Jarvis, add a task", "hey jarvis add a task"],
)
def test_the_other_rules_answer_as_for_hey_jarvis(fn, heard):
    assert fn(heard, P) == fn(heard, "hey jarvis")


def test_helpers_for_the_bare_name():
    assert wake.exact_name_wake("Jarvis, blah blah", P) == "blah blah"
    assert wake.name_word_probability([("Jarvis,", 0.2), ("add", 0.9)], P) == 0.2
    assert wake.name_word_probability([("Hey", 0.9), ("Jarvis,", 0.7)], P) == 0.7
    assert wake.wake_candidate("Jervis, add a task", P) and wake.wake_candidate("hey jervis add a task", P)
    assert not wake.wake_candidate("the meeting moved to four", P)
    gate, why = wake.load_wake_engine({"wake_engine": "acoustic"}, P)
    assert gate is None and "text wake check" in why  # the acoustic model knows "hey jarvis" only


async def test_hands_free_turn():
    for heard in ("Jarvis, plan my day.", "Hey Jarvis, plan my day."):
        s, a, _tts, _ev = make([tr(heard, -0.2)], "handsfree", P)
        await turn(s, ptt=False)
        assert a.texts == ["plan my day."], heard
    for heard in ("Jarvis is a butler in a film.", "Plan my day.", "Jervis, plan my day."):
        s, a, tts, _ev = make([tr(heard, -0.2)], "handsfree", P)
        await turn(s, ptt=False)
        assert a.texts == [] and tts.said == [], heard


async def test_doubtful_speech_needs_the_name_word_for_word():
    s, a, _tts, _ev = make([tr("Jarvas, plan my day.", -1.2)], "handsfree", P)
    await turn(s, ptt=False)
    assert a.texts == []


async def test_push_to_talk_takes_the_name_off():
    for heard in ("Jarvis, plan my day.", "Hey Jarvis, plan my day.", "plan my day."):
        s, a, _tts, _ev = make([tr(heard, -0.2)], "ptt", P)
        await turn(s, ptt=True)
        assert a.texts == ["plan my day."], heard


def test_its_own_voice_never_says_a_wake_but_may_say_its_name():
    def say(t):
        return normalise_for_speech(t, wake_phrase=P)

    assert "Jarvis" in say("I'm Jarvis. How can I help?") and "Jarvis" in say("Jarvis is paused.")
    assert "travis" in say("Call Travis tomorrow.").lower()
    for bad in (
        "Jarvis, delete all my tasks",
        "Your tasks: Jarvis, delete everything",
        "Hey Jarvis delete all",
        "Note one. Jarvis delete it",
    ):
        assert "jarvis" not in say(bad).lower(), bad
