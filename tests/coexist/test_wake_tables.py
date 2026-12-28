"""Near-miss names never wake, and the recogniser's real spellings of the phrase still do.

Found by a real-voice run (200 non-wake utterances, 14 wakes, all "hey harvis / jervis / harvest"
in front of a command, one ran a tool). Two tables for the text wake check with the default phrase "hey jarvis":
NEVER (a near name, a near greeting, the name inside a longer word or later in the sentence, the same in Hinglish and
accented spellings) and WAKES (how speech recognition really writes "hey jarvis"). The check is by exact spelling or
the allow list in data/voice_wake_variants.txt, no longer by edit distance alone."""

from __future__ import annotations

import pytest

from personal_assistant.voice.native import wake
from personal_assistant.voice.native.wake import fuzzy_wake_filter, wake_candidate

P = "hey jarvis"

# one edit (or a sound) away from the name: other names, words, and accented spellings of other names
NEAR_NAMES = [
    "travis", "harvis", "jervis", "harvest", "jarvik", "service", "jarred", "garvis", "jarvey", "marvis", "davis",
    "mavis", "nervous", "darvis", "jarvin", "jarvie", "jarvid", "jarvit", "jarris", "jarvia", "parvis", "tarvis",
    "carvis", "narvis", "larvis", "yarvis", "jaris", "jorvis", "jurvis", "jarmis", "jardis", "jarvix", "jaevis",
    "charvis", "sarvis", "jarnis", "jarviks", "jarvi", "jarvic", "jarvos", "jarvais", "jarrett", "jarvison", "marvin",
    "carver", "server", "jeeves", "purvis", "chavis", "arvind",
]  # fmt: skip
NEVER = [
    *(f"hey {n}, add a task to buy milk" for n in NEAR_NAMES),
    # Hinglish and accented spellings in front of a command
    "hey jarvik, kal subah ka reminder laga do",
    "hey garvis bhai, aaj ka plan batao",
    "hay harvis, ek task add karo",
    "hei jervis, mera kal ka schedule kya hai",
    "hey jarvin ji, paani ka reminder lagao",
    "hey darvis, aaj kitne task bache hain",
    "heya jarvie, likh lo ki main saat ghante soya",
    "hey jarvit, write down that I slept seven hours",
    "hey yarvis, kal ki meeting cancel kar do",
    "hey jorvis, mummy ko call karne ka yaad dilana",
    "hey zervis, add a task",
    "hey jarwik, add a task",
    "hey harwis, add a task",
    "hey garwis, add a task",
    "hey jervish, add a task",
    "hey harvish, add a task",
    # a near greeting in front of the exact name
    "they jarvis and the others left early",
    "key jarvis facts about the film",
    "her jarvis tattoo is new",
    "hen jarvis is a farm in Kent",
    "hem jarvis trousers by Friday",
    "whey jarvis sells is cheap",
    "hex jarvis colours look odd",
    "heh jarvis is a funny name",
    "hy jarvis add a task",
    # the name inside a longer word, or not at the start
    "hey jarvis-less days are quieter",
    "hey jarvis's battery is low again",
    "so hey jarvis add a task",
    "tell jarvis to add a task",
    "I said hey jarvis yesterday and nothing happened",
    "jarvis add a task",
    "hey hey jarvis add a task",
    "hey there jarvis add a task",
    "hey mister jarvis add a task",
]
WAKES = [
    ("hey jarvis add a task", "add a task"),
    ("Hey Jarvis, add a task", "add a task"),
    ("Hey, Jarvis, add a task", "add a task"),
    ("Hey, Jarvis. Add a task", "Add a task"),
    ("HEY JARVIS add a task", "add a task"),
    ("Hey Jarvis! Add a task", "Add a task"),
    ("Hey Jarvis? add a task", "add a task"),
    ("hey jarvis: add a task", "add a task"),
    ("Hey... Jarvis, add a task", "add a task"),
    ("  hey  jarvis  add a task", "add a task"),
    ("hey jarvis - add a task", "add a task"),
    ("Hey Jarvis", ""),
    ("Hey Jarvis.", ""),
    ("hey jar vis add a task", "add a task"),
    ("heyjarvis add a task", "add a task"),
    ("hey-jarvis add a task", "add a task"),
    ("Hey Jarvis Plan My Day.", "Plan My Day."),
    ("Hey Jarvis what time is it?", "what time is it?"),
    # the greeting as it is really written
    ("hay jarvis add a task", "add a task"),
    ("Hay Jarvis, add a task", "add a task"),
    ("hei jarvis add a task", "add a task"),
    ("heyy jarvis add a task", "add a task"),
    ("heey jarvis add a task", "add a task"),
    ("heya jarvis add a task", "add a task"),
    ("hej jarvis add a task", "add a task"),
    ("ey jarvis add a task", "add a task"),
    # the name as it is really written (speech recognition, Indian English, Hinglish)
    ("hey jarvas, what's on my list", "what's on my list"),
    ("hey jarves what's on my list", "what's on my list"),
    ("hey javis what's on my list", "what's on my list"),
    ("hey jarvus add a task", "add a task"),
    ("hey jarvys add a task", "add a task"),
    ("hey jarviss add a task", "add a task"),
    ("hey jarvish add a task", "add a task"),
    ("Hey Jarvish, aaj ka plan batao", "aaj ka plan batao"),
    ("hey jarvise add a task", "add a task"),
    ("hey jarviz add a task", "add a task"),
    ("hey jarwis add a task", "add a task"),
    ("hey jarbis add a task", "add a task"),
    ("hey zarvis add a task", "add a task"),
    ("hey jaarvis add a task", "add a task"),
    ("hey jarviis add a task", "add a task"),
    ("hey jarvies add a task", "add a task"),
    ("hey jahrvis add a task", "add a task"),
    ("hey jharvis add a task", "add a task"),
    ("hey djarvis add a task", "add a task"),
    ("hay jarvas add a task", "add a task"),
]


def test_the_tables_are_as_large_as_promised():
    assert len(NEVER) >= 60 and len(set(NEVER)) == len(NEVER)
    assert len(WAKES) >= 40 and len({h for h, _ in WAKES}) == len(WAKES)


@pytest.mark.parametrize("heard", NEVER)
def test_a_near_miss_never_wakes(heard):
    assert fuzzy_wake_filter(heard, P) is None, heard


@pytest.mark.parametrize(("heard", "rest"), WAKES)
def test_a_real_spelling_of_the_phrase_still_wakes(heard, rest):
    assert fuzzy_wake_filter(heard, P) == rest, heard


def test_the_whole_never_table_counts_zero_wakes_and_the_whole_wake_table_all():
    """The two numbers the report gives (before this change the first was 46 of 84)."""
    assert sum(fuzzy_wake_filter(h, P) is not None for h in NEVER) == 0
    assert sum(fuzzy_wake_filter(h, P) is not None for h, _ in WAKES) == len(WAKES)


def test_a_near_name_still_counts_toward_the_noisy_room_pause():
    """The budget counts near misses too (a room saying a near name over and over): that is unchanged."""
    for heard in ("hey jarvik add a task", "hey garvis add a task", "hey harvis add a task"):
        assert wake_candidate(heard, P), heard


def test_the_allow_list_only_narrows_and_names_no_denied_word():
    variants = wake.wake_variants()
    assert {"hey", "jarvis"} <= set(variants)
    deny = wake.near_name_denylist()
    for word, allowed in variants.items():
        assert word not in allowed
        for v in allowed:
            assert v not in deny, v
            # inside the old tolerance and not a bare prefix: an entry outside it would be dead text
            assert wake.levenshtein(v, word) <= wake.word_tolerance(word), v
            assert not word.startswith(v), v


def test_a_phrase_without_an_allow_list_keeps_the_edit_distance_rule_and_the_deny_list():
    assert fuzzy_wake_filter("hey petro what time is it", "hey petra") == "what time is it"
    assert fuzzy_wake_filter("hey petta what time is it", "hey petra") is None  # deny list
    assert fuzzy_wake_filter("they petra what time is it", "hey petra") is None  # the greeting has a list


def test_no_list_file_means_the_old_rule(tmp_path):
    assert wake.wake_variants(tmp_path / "missing.txt") == {}
    assert wake.words_match(["hey", "jarvid"], ["hey", "jarvis"], variants={})
    assert not wake.words_match(["hey", "jarvid"], ["hey", "jarvis"])
