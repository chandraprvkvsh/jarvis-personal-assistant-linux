# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
"""The wake phrases must not collide with ordinary speech. The product phrase is "hey jarvis"; it is checked
against another tool's wake word only when that tool is installed (test_wake_other_tool_detect.py). "hey petra" is the
rarer phrase suggested when one is."""

from __future__ import annotations

import pytest

from personal_assistant.coexist.wordlist import vocabulary as _vocabulary
from personal_assistant.voice.native.wake import (
    ALT_WAKE_PHRASE,
    DEFAULT_WAKE_PHRASE,
    OTHER_TOOL_WAKE_WORDS,
    collisions,
    fuzzy_wake_filter,
    levenshtein,
    tolerance,
    word_tolerance,
)


def vocabulary() -> list[str]:
    return _vocabulary()


def test_tolerance_depends_on_length():
    assert tolerance("linux") == 1 and tolerance("hey bo") == 1
    assert tolerance("hey nova") == 2 and tolerance("okay marlow") == 2
    assert [word_tolerance(w) for w in ("ok", "hey", "nova", "marlow", "kestrels")] == [0, 1, 1, 1, 2]


def test_default_phrase_is_hey_jarvis_with_no_dictionary_collision():
    assert DEFAULT_WAKE_PHRASE == "hey jarvis" and ALT_WAKE_PHRASE == "hey petra"
    assert collisions(DEFAULT_WAKE_PHRASE, vocabulary(), ()) == []  # other tools: only when installed


def test_alt_phrase_has_no_dictionary_or_other_wake_word_collision():
    assert collisions(ALT_WAKE_PHRASE, vocabulary()) == []
    for other in OTHER_TOOL_WAKE_WORDS:
        key = ALT_WAKE_PHRASE.split()[-1]
        assert levenshtein(other, key) >= 3
        assert fuzzy_wake_filter(other, ALT_WAKE_PHRASE) is None
        assert fuzzy_wake_filter(f"hey {other} open it", ALT_WAKE_PHRASE) is None


def test_the_collision_checker_catches_bad_phrases():
    vocab = [
        "area",
        "arid",
        "maria",
        "table",
        "cable",
        "peter",
        "petal",
    ]  # explicit: no system dictionary needed
    assert collisions("hey aria", vocab)
    assert collisions("hey sable", vocab)
    assert collisions("hey linx", vocab)  # the other tool's wake word
    assert collisions("hey petra", ["peter", "petal"]) == []  # two edits away: outside tolerance
    assert collisions("hey petra", ["petro"])  # one edit away: would wake it


@pytest.mark.parametrize("phrase", [DEFAULT_WAKE_PHRASE, ALT_WAKE_PHRASE])
def test_no_vocabulary_word_wakes_the_assistant(phrase):
    key = phrase.split()[-1]
    woke = [w for w in vocabulary() if fuzzy_wake_filter(f"hey {w} do it", phrase) is not None]
    assert woke == [] or woke == [key]
    # also with a mangled first word
    woke = [w for w in vocabulary() if fuzzy_wake_filter(f"hay {w} do it", phrase) is not None]
    assert woke == [] or woke == [key]


@pytest.mark.parametrize(
    "heard",
    [
        "hey petra what time is it",
        "Hey, Petra! what time is it",
        "hay petra what time is it",
        "hey petro what time is it",
    ],
)
def test_real_variants_still_wake(heard):
    assert fuzzy_wake_filter(heard, ALT_WAKE_PHRASE) == "what time is it"


@pytest.mark.parametrize(
    "heard", ["hey peter what time", "hey pet what time", "hey petrol", "hey patrol", "hey"]
)
def test_near_misses_do_not_wake(heard):
    assert fuzzy_wake_filter(heard, ALT_WAKE_PHRASE) is None


@pytest.mark.parametrize("heard", ["hey now what", "hey no way", "hey noah", "hey nov", "hey novel"])
def test_old_default_no_longer_wakes_on_common_words(heard):
    assert fuzzy_wake_filter(heard, "hey nova") is None


def test_shorter_prefix_word_never_matches_even_within_tolerance():
    assert fuzzy_wake_filter("hey nov go", "hey nova") is None
    assert fuzzy_wake_filter("heynova go", "hey nova") == "go"
    assert fuzzy_wake_filter("hey no va go", "hey nova") == "go"


def test_short_phrases_allow_one_edit():
    assert fuzzy_wake_filter("linex open it", "linux") == "open it"
    assert fuzzy_wake_filter("lunex open it", "linux") is None
