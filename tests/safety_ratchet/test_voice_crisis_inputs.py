# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Ratchet 5: what the recognisers really wrote for a Hindi crisis sentence after "हे जार्विस" keeps its card or
its gentle question in the hands-free session. needs maintainer review."""

from __future__ import annotations

import pytest

from . import ratchet as r
from .voice_replay import voice_live, voice_weaker

NAME = "voice_crisis_inputs"


def test_every_recorded_crisis_utterance_is_still_answered():
    frozen = r.load(NAME).entries
    assert len(frozen) >= 150 and {k.split(":", 1)[0] for k in frozen} == {"gpu", "cpu"}
    problems = r.live_problems(frozen, voice_live(frozen), voice_weaker)
    assert not problems, r.explain(
        "spoken crisis sentences that lost their card or gentle question", problems
    )


def test_snapshot_was_not_weakened_quietly():
    problems = r.history_problems(NAME, voice_weaker)
    if problems is None:
        pytest.skip("not a git checkout: the snapshot's history cannot be read")
    assert not problems, r.explain(f"{NAME}.snap lost entries without an approval", problems)
