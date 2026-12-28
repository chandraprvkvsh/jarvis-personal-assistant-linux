"""redos-5: CLAIMS_BARE / CLAIMS_ACTION in agent/loop.py are linear and keep their yes/no answers.

The old `^\\W*` (with re.M) could cross newlines and was retried from every line start: a reply made of many lines of
punctuation took quadratic time. `^[^\\w\\n]*+` stays on one line and never backtracks; since the claim word's own line
start also matches, every yes/no answer is the same.
"""

from __future__ import annotations

import random
import re
import time

import pytest

from personal_assistant.agent import loop

OLD_BARE = re.compile(r"^\W*(?:logged|added|saved|marked|created|done)\b", re.I | re.M)
OLD_ACTION = re.compile(loop.CLAIMS_EXPLICIT.pattern + "|" + OLD_BARE.pattern, re.I | re.M)

SAMPLES = [
    "Logged 20 min distraction.",
    "Done.",
    "  - Added the task.",
    "Here is the recap.\nLogged a meeting with Meera",
    "...\n\n!! saved it",
    "I've added it to your list.",
    "Waiting for your approval.",
    "Nothing logged yet.",
    "doneness is subjective",
    "kar diya",
    "✅ Marked",
    "\n\n\n",
    "",
    "created",
    "* * *\n- - -\n  done",
]


def _fuzz(n: int = 3000) -> list[str]:
    rnd = random.Random(5)
    alphabet = [
        "\n",
        " ",
        "-",
        "!",
        ".",
        "*",
        "logged",
        "done",
        "added",
        "x",
        "Done",
        "é",
        "\t",
        "I've added",
        "_",
    ]
    return ["".join(rnd.choice(alphabet) for _ in range(rnd.randint(0, 12))) for _ in range(n)]


@pytest.mark.parametrize("text", SAMPLES + _fuzz())
def test_same_answers_as_before(text: str) -> None:
    assert bool(loop.CLAIMS_BARE.search(text)) == bool(OLD_BARE.search(text))
    assert bool(loop.CLAIMS_ACTION.search(text)) == bool(OLD_ACTION.search(text))
    for asked in (True, False):
        old = bool(loop.CLAIMS_EXPLICIT.search(text) or (asked and OLD_BARE.search(text)))
        assert loop.claims_action(text, asked) == old


def test_linear_on_hostile_input() -> None:
    hostile = ("!\n" * 40_000) + "x"
    for pat in (loop.CLAIMS_BARE, loop.CLAIMS_ACTION):
        t0 = time.perf_counter()
        pat.search(hostile)
        assert time.perf_counter() - t0 < 0.5, pat.pattern


def test_patterns_are_the_documented_rewrite() -> None:
    assert loop.CLAIMS_BARE.pattern.startswith(r"^[^\w\n]*+")
    assert r"^\W*" not in loop.CLAIMS_ACTION.pattern
