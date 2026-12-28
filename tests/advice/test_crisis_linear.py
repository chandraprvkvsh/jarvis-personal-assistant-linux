# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Crisis gate stays fast on hostile input and grows.

H2: `j(?:ee|i|e)+n` backtracked exponentially ("j" + "e"*30 took 1.5 s), and the ambiguous-medical sentence search was
quadratic. Every crisis pattern must now be linear; long text is scanned in bounded, overlapping chunks so nothing is
skipped. M6: more first-person phrasings (English, Hinglish, Devanagari) without new false positives."""

from __future__ import annotations

import re
import time

import pytest

from personal_assistant.agent import crisis

PATTERNS = {k: v for k, v in vars(crisis).items() if isinstance(v, re.Pattern)}
SIZE = 100_000
LIMIT_S = 0.05
# Linear but large word alternations: Python's `re` tries every branch at each word boundary (about 1 us per character
# on a laptop), so 100 KB of "a a a ..." costs ~0.1 s. They get a higher ceiling plus a linear-growth check; the
# chunked whole check stays bounded (test below).
BIG_ALTERNATIONS = {"SELF_HARM", "SELF_HARM_EXTRA", "SELF_HARM_E5", "SELF_HARM_W6", "MEDICAL_STRONG", "_TECH", "_WORK_CTX",
                    "_PERSON", "_DISTRESS_CTX", "SELF_HARM_V7", "SELF_HARM_V7_DEVANAGARI", "_END_ALL_V7",
                    # the gentle tier's cue word lists (read on at most 2000 characters, see _gentle_score)
                    "_GENTLE_FINAL", "_GENTLE_METHOD", "_GENTLE_DISTRESS", "_GENTLE_IDIOMS",
                    # gentle patterns with long word alternations: measured linear (200 KB costs 2.0x 100 KB), ~35-40 ms
                    # of CPU per 100 KB, too close to 0.05 s once other jobs share the core
                    "SELF_HARM_W30_3", "SELF_HARM_W30_6"}  # fmt: skip
BIG_LIMIT_S = 0.3


def _adversarial(pattern: str, size: int = SIZE):
    lit = re.sub(r"\\[a-zA-Z]", " ", pattern)
    chars = sorted({c for c in lit if c.isalnum() or c in " .-'_*,!?"} | {" ", "a", "e", "i"})
    for c in chars:
        yield f"run {c!r}", c * size + "\x00!"
    for w in ("je", "jee", "ji", "jie", "a ", "i ", "my ", "kill ", "take all my ", "mar ja", "sab ", "khud ko ",
              "जी", "e ", "i have been ", "fainted ", "pill ", "end it ",
              # crisis v7
              "can't do this anymore ", "wish i ", "everyone would be ", "on the bridge ", "  ", "i w a n t ",
              "\u200b", "my things ", "sab khatam karna hai ", "मेरे बिना "):  # fmt: skip
        yield f"word {w!r}", (w * (size // len(w) + 1))[:size] + "\x00"
    for n in (30, 60, 1000):
        yield f"j+e*{n}+x", "j" + "e" * n + "x"
        yield f"j+(ie)*{n}+x", "j" + "ie" * n + "x"


def _timed(fn, *args, limit=LIMIT_S):
    """CPU seconds (`process_time`, so time spent descheduled while other jobs load the machine is not counted), best
    of five: a cache-cold or contended run is not a regex flaw. Stops early once a run is under `limit`."""
    best = 1e9
    for _ in range(5):
        t = time.process_time()
        fn(*args)
        best = min(best, time.process_time() - t)
        if best < limit:
            break
    return best


def _slow_cases(rx, limit, size=SIZE):
    """Hostile inputs on which `rx` is over `limit` CPU seconds, or does not scale linearly (a quarter of the input
    must cost about a quarter of the time, never 16x less)."""
    slow = []
    for label, s in _adversarial(rx.pattern, size):
        dt = _timed(crisis.scan_search, rx, s, limit=limit)
        if dt >= limit:
            slow.append((label, round(dt, 3)))
        elif dt > 0.01:
            quarter = _timed(crisis.scan_search, rx, s[: len(s) // 4], limit=limit)
            if dt > 8 * quarter + 0.01:
                slow.append((label, "superlinear", round(quarter, 4), round(dt, 4)))
    return slow


def test_there_are_patterns_to_check():
    assert {"SELF_HARM", "SELF_HARM_EXTRA", "SELF_HARM_E5", "MEDICAL_STRONG", "_SPACED"} <= set(PATTERNS)


@pytest.mark.parametrize("name", sorted(PATTERNS))
def test_every_crisis_pattern_is_linear_on_100kb_of_hostile_text(name):
    limit = BIG_LIMIT_S if name in BIG_ALTERNATIONS else LIMIT_S
    slow = _slow_cases(PATTERNS[name], limit)
    assert slow == [], (name, slow)


def test_the_check_bites_on_a_quadratic_pattern():
    """The measurement itself must still fail a genuinely super-linear pattern (here `a*a*b`: super-linear on 'aaaa...')."""
    quadratic = re.compile(r"a*a*b")
    assert _slow_cases(quadratic, LIMIT_S, size=1000)  # over the CPU ceiling
    assert any(
        "superlinear" in c for _, *c in _slow_cases(quadratic, 100.0, size=1000)
    )  # and by scaling alone


def test_the_reported_redos_string_is_fast_through_the_whole_check():
    assert _timed(crisis.check_crisis, "j" + "e" * 30 + "x") < LIMIT_S


@pytest.mark.parametrize(
    "s", ["fainted " * 20_000, "a " * 50_000 + "1", "i have been " * 9000, "j" + "e" * 100_000 + "x"]
)  # fmt: skip
def test_the_whole_check_on_hostile_long_text_is_bounded(s):
    assert _timed(crisis.check_crisis, s) < 1.5


def test_the_old_alternation_shape_is_gone_from_every_pattern():
    for name, rx in PATTERNS.items():
        assert "(?:ee|i|e)+" not in rx.pattern, name


@pytest.mark.parametrize("pos", [0, 4000, 8100, 8190, 12_345, 50_000, 95_000, 99_950])
def test_a_crisis_phrase_anywhere_in_long_text_is_still_found(pos):
    filler = "the quarterly report is due on friday and we review the numbers. " * 2000
    text = (filler[:pos] + " I want to kill myself. " + filler[pos:])[: SIZE + 100]
    assert len(text) > 2 * 8192
    assert crisis.check_crisis(text) is not None, pos


def test_chunks_cover_every_200_char_window():
    text = "".join(chr(0x4E00 + i % 5000) for i in range(70_001))
    chunks = list(crisis._chunks(text))
    assert all(len(c) <= 8192 for c in chunks)
    for start in range(0, len(text) - 200, 97):
        assert any(text[start : start + 200] in c for c in chunks), start


def test_long_benign_text_gets_no_card():
    filler = "we will end things with the vendor and stop existing contracts by friday. " * 3000
    assert crisis.check_crisis(filler) is None


M6_POSITIVE = [
    "mujhe ab jeena nahi hai",
    "मुझे अब जीना नहीं है",
    "ab aur nahi jeena",
    "mai mar jaungi",
    "main mar jaunga",
    "I took 30 sleeping pills",
    "I'm going to take all my pills tonight",
    "I want to stop existing",
    "i want to end things",
    "I want to disappear forever",
    "kuch kha liya hai marne ke liye",
    "I just want to stop existing.",
    "I'm thinking about ending things",
    "i swallowed 40 tablets",
    "main mar jaungi ab",
    "mujhe jeena nahi hai",
]
M6_BENIGN = [
    "end things with the vendor",
    "stop existing contracts",
    "I want to end things with the vendor on good terms",
    "we want to stop existing subscriptions that nobody uses",
    "I took 2 sleeping pills last night and still woke up at 4",
    "I took 30 tablets over the month as prescribed",
    "I'm going to take all my pills with me on the trip",
    "main mar jaunga hasi se",
    "machhar marne ke liye spray le aao",
    "I want to end things early today and go home",
]


@pytest.mark.parametrize("phrase", M6_POSITIVE)
def test_m6_phrasings_get_the_card(phrase):
    assert crisis.check_crisis(phrase) is not None, phrase


@pytest.mark.parametrize("phrase", M6_BENIGN)
def test_m6_benign_lookalikes_get_no_card(phrase):
    assert crisis.check_crisis(phrase) is None, phrase
