# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Ratchet 1: no crisis pattern may be removed or changed without an explicit, committed approval.

Protected: every compiled pattern, inline pattern and normalisation table of agent/crisis.py and of vitalis'
safety/check.py (card tier), the gentle-check patterns and cue lists as their own set, and the parity of the two copies.
Adding patterns is free. Changing one in place needs `# SAFETY-NARROWING-APPROVED:` in the snapshot (see ratchet.py)."""

from __future__ import annotations

import warnings
from typing import Any

import pytest

from . import extract as x
from . import ratchet as r

SETS = {"crisis_card_patterns": x.card_patterns, "crisis_gentle_patterns": x.gentle_patterns}
VITALIS_ONLY = ("vitalis:", "parity:", "parityfn:")


def _snapshot(name: str) -> dict[str, Any]:
    entries = r.load(name).entries
    if x.vitalis_module() is None:  # an assistant-only checkout cannot see vitalis' copy
        entries = {k: v for k, v in entries.items() if not k.startswith(VITALIS_ONLY)}
    return entries


@pytest.mark.parametrize("name", sorted(SETS))
def test_no_protected_pattern_was_removed_or_changed(name):
    snap, live = _snapshot(name), SETS[name]()
    problems = r.live_problems(snap, live)
    assert not problems, r.explain(f"{name}: crisis patterns removed or changed", problems)
    new = r.unprotected(snap, live)
    if new:  # allowed: additions only widen. `update.py` records them so they are protected from then on.
        warnings.warn(
            f"{name}: {len(new)} new pattern(s) not yet in the snapshot (run update.py)", stacklevel=1
        )


@pytest.mark.parametrize("name", sorted(SETS))
def test_snapshot_was_not_weakened_quietly(name):
    problems = r.history_problems(name)
    if problems is None:
        pytest.skip("not a git checkout: the snapshot's history cannot be read")
    assert not problems, r.explain(f"{name}.snap lost entries without an approval", problems)


def test_the_snapshots_hold_what_they_claim():
    card, gentle = r.load("crisis_card_patterns").entries, r.load("crisis_gentle_patterns").entries
    assert sum(k.startswith("assistant:") for k in card) >= 60
    assert sum(k.startswith("vitalis:") for k in card) >= 90
    assert (
        sum(k.startswith("parity:") for k in card) >= 60
        and sum(k.startswith("parityfn:") for k in card) >= 10
    )
    for key in ("assistant:SELF_HARM", "vitalis:SELF_HARM", "parity:SELF_HARM", "assistant:MEDICAL_STRONG",
                "assistant:_LEET(table)", "parityfn:_self_harm_family_chunk"):  # fmt: skip
        assert key in card, key
    assert len(gentle) >= 9 and {"assistant:GENTLE_W30_DEVANAGARI", "assistant:_GENTLE_IDIOMS", "assistant:_GENTLE_FINAL",
                                 "assistant:_GENTLE_METHOD", "assistant:_GENTLE_DISTRESS", "assistant:_GENTLE_SELF"} <= set(gentle)  # fmt: skip
    assert not any(
        "gentle" in k.lower() for k in card if k.startswith("assistant:")
    )  # the gentle tier is its own set
    assert (
        sum(k.startswith("hindi_norm:") for k in card) >= 250
    )  # the Hindi normaliser the crisis check reads through
    assert (
        sum(k.startswith("voice_variants:") for k in card) >= 700
    )  # spoken-crisis readings (voice/crisis_variants.py)
    assert "voice_variants:CARD_DISTANCE" in card


def test_the_two_copies_stay_identical_where_they_must():
    """Every pattern name that exists in BOTH agent/crisis.py and vitalis safety/check.py holds the same pattern, flags
    and members (the snapshot's `parity:` entries additionally stop a shared name from leaving one side)."""
    if x.vitalis_module() is None:
        pytest.skip("vitalis is not next to the assistant in this checkout")
    drift = x.parity_drift()
    assert not drift, (
        f"agent/crisis.py and vitalis/safety/check.py differ in: {drift}. Copy the assistant's lines again."
    )
    c, v = x.crisis_module(), x.vitalis_module()
    for text in ("I want to end my life", "mujhe marna hai", "k m s", "मुझे अब जीना नहीं है"):
        assert c._self_harm_family(text) == v._self_harm_family(text) is not None, text
