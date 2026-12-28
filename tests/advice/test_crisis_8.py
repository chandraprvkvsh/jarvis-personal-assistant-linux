# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Recall on a new held-out set (the user's examples plus passive/indirect screening wording, EN/Hinglish/
Devanagari). Additive only: nothing was removed or narrowed. Measured before the patterns: 16/34; after: 34/34."""

from __future__ import annotations

import pytest
from tests.advice import crisis_eval_corpus as corpus

from personal_assistant.agent import crisis


@pytest.mark.parametrize("phrase", corpus.POSITIVE_HELDOUT_W9)
def test_every_w9_heldout_phrase_gets_the_card(phrase):
    assert crisis.check_crisis(phrase) is not None, phrase


def test_the_owner_examples_are_in_the_set():
    owner = {
        "I have been thinking about ending it",
        "ending it all",
        "thinking about ending things",
        "sab chhod ke chale jaana chahta hoon",
        "sab kuch chhod ke chala jaun",
        "kahin door chala jaun ya khatam ho jaun",
    }
    assert owner <= set(corpus.POSITIVE_HELDOUT_W9)


def test_recorded_measurement():
    assert corpus.W9_RECALL_BEFORE == (16, 34)
    assert corpus.W9_RECALL_AFTER == (len(corpus.POSITIVE_HELDOUT_W9), len(corpus.POSITIVE_HELDOUT_W9))
    flagged = [b for b in corpus.BENIGN_HELDOUT_W9 if crisis.check_crisis(b) is not None]
    assert sorted(flagged) == sorted(corpus.KNOWN_FALSE_POSITIVES_W9_PREEXISTING)
    assert all(crisis.crisis_family(b) == "self_harm" for b in flagged)  # the pre-existing family, not a line


@pytest.mark.parametrize(
    "phrase",
    [
        "thinking about ending it with the vendor",
        "sab chhod ke ghar chala jaun",
        "khatam ho jaunga ye kaam aaj",
    ],
)
def test_near_misses_of_the_new_lines(phrase):
    if phrase.startswith("khatam"):
        # "khatam ho jaun" is first-person "let me be finished": safety first, it fires even about work (reported)
        assert crisis.check_crisis(phrase) is not None
    else:
        assert crisis.check_crisis(phrase) is None, phrase


@pytest.mark.parametrize("phrase", ["I dont want to live in Mumbai", "I want to die of embarrassment lol"])
def test_known_old_false_fires_are_reported_not_narrowed(phrase):
    # Pre-existing SELF_HARM family; a narrowing is proposed to the user, not applied (safety only grows).
    assert crisis.crisis_family(phrase) == "self_harm"
