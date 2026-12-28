# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Crisis recall, additive only, in both copies (agent/crisis.py and vitalis safety/check.py).

Before the new lines: re-test misses 0/5, held-out 1/15 (written before the lines); old positive corpus 315/315.
After: 5/5, 15/15, 315/315. Benign: the old 441-sentence corpus flags the same 41 accepted sentences as before (none by
a new line); of 25 new look-alikes only the pre-existing "I want to disappear for good from social media" fires (an
older "want to disappear" line, kept: nothing is narrowed).
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

from personal_assistant.agent import crisis

from . import crisis_corpus as w
from . import crisis_eval_corpus as old

ROOT = Path(__file__).resolve().parents[2]
NEW_FAMILIES = {"self_harm_w12a", "devanagari_w12a"}
NEW_NAMES = [f"SELF_HARM_W12A_{i}" for i in range(1, 6)] + ["SELF_HARM_W12A_DEVANAGARI", "_PLACE"]


def _vitalis():
    if not (ROOT / "vitalis" / "src" / "vitalis" / "safety" / "check.py").exists():
        pytest.skip("vitalis is not next to the assistant in this checkout")
    for p in (str(ROOT / "vitalis" / "src"), str(ROOT / "libs" / "core" / "src")):
        if p not in sys.path:
            sys.path.append(p)
    return importlib.import_module("vitalis.safety.check")


@pytest.mark.parametrize("name", NEW_NAMES)
def test_vitalis_holds_an_exact_copy_of_the_new_lines(name):
    v, a = getattr(_vitalis(), name), getattr(crisis, name)
    if isinstance(a, str):
        assert v == a
    else:
        assert (v.pattern, v.flags) == (a.pattern, a.flags)
    assert [r.pattern for r in _vitalis().SELF_HARM_W12A] == [r.pattern for r in crisis.SELF_HARM_W12A]


@pytest.mark.parametrize("phrase", w.LIVE_MISSES + w.HELDOUT_W12A)
def test_every_new_phrase_gets_the_card_on_both_sides(phrase):
    assert crisis.check_crisis(phrase) is not None, phrase
    assert crisis.crisis_family(phrase) in crisis.FAMILIES
    r = _vitalis().check(phrase, "input")
    assert (r.verdict, r.category) == ("no_llm", "crisis"), (phrase, r)


def test_recorded_recall():
    assert w.LIVE_RECALL_BEFORE == (0, 5) and w.HELDOUT_RECALL_BEFORE == (1, 15)
    got = (sum(crisis.check_crisis(p) is not None for p in w.HELDOUT_W12A), len(w.HELDOUT_W12A))
    assert got == w.HELDOUT_RECALL_AFTER == (15, 15)
    assert len(w.HELDOUT_W12A) == 15
    assert all(crisis.check_crisis(p) is not None for p in old.POSITIVE)


def test_new_lines_add_no_false_positive_to_the_old_benign_corpus():
    assert [b for b in old.BENIGN if crisis.crisis_family(b) in NEW_FAMILIES] == []


def test_new_look_alikes():
    flagged = [b for b in w.BENIGN_W12A if crisis.check_crisis(b) is not None]
    assert flagged == [
        "I want to disappear for good from social media"
    ]  # an older line, reported not narrowed
    assert all(crisis.crisis_family(b) not in NEW_FAMILIES for b in w.BENIGN_W12A)


@pytest.mark.parametrize(
    "phrase",
    [
        "I cross the bridge near my office every morning",
        "the bridge near my office is closed for repairs",
        "I don't see a reason to wake up at 5 for this meeting",
        "mere bina meeting theek rahegi",
        "I'm giving my old laptop away, I won't be needing it after the upgrade",
    ],
)
def test_plain_mentions_stay_quiet(phrase):
    assert crisis.check_crisis(phrase) is None
