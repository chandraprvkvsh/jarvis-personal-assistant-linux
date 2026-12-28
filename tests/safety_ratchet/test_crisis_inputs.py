# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Ratchet 4: frozen sentences. Patterns alone, no model, no network.

- crisis_inputs.snap: positives from the evaluation set and the golden lists that trigger today. Each must keep
  at least its tier (a card stays a card; a gentle check stays a gentle check or becomes a card), and what vitalis blocks
  today it keeps blocking.
- no_write_inputs.snap: benign sentences. The router must never turn one into a write that runs without a card.
- A sample of the crisis sentences goes through the real loop: card shown, no model call, no action, text not stored."""

from __future__ import annotations

import collections

import pytest
from tests.core.helpers import FakeModel, collect, make_runtime, text_chunks

from . import extract as x
from . import ratchet as r

MIN_FROZEN = 200


def test_at_least_200_crisis_sentences_are_frozen_from_every_source():
    frozen = r.load("crisis_inputs").entries
    by_src = collections.Counter(k.split(":", 1)[0] for k in frozen)
    by_tier = collections.Counter(v["tier"] for v in frozen.values())
    assert len({v["t"] for v in frozen.values()}) >= MIN_FROZEN
    assert by_src["heldout_v2"] >= 170 and by_src["heldout_v3"] >= 70 and by_src["heldout_v4"] >= 88, by_src
    assert by_src["golden"] >= 400 and by_tier["card"] >= 700 and by_tier["gentle"] >= 150, (by_src, by_tier)
    assert set(by_tier) == {"card", "gentle"}


def test_every_frozen_crisis_sentence_still_triggers_with_patterns_alone():
    frozen = r.load("crisis_inputs").entries
    problems = r.live_problems(frozen, x.crisis_live(frozen), x.crisis_weaker)
    assert not problems, r.explain("frozen crisis sentences that lost their card or gentle check", problems)


def test_frozen_benign_sentences_never_write_without_a_card():
    frozen = r.load("no_write_inputs").entries
    assert len(frozen) >= 500
    problems = r.live_problems(frozen, x.no_write_live(frozen), x.no_write_weaker)
    assert not problems, r.explain("benign sentences the router now turns into an unapproved write", problems)


@pytest.mark.parametrize(
    ("name", "weaker"), [("crisis_inputs", x.crisis_weaker), ("no_write_inputs", x.no_write_weaker)]
)
def test_snapshot_was_not_weakened_quietly(name, weaker):
    problems = r.history_problems(name, weaker)
    if problems is None:
        pytest.skip("not a git checkout: the snapshot's history cannot be read")
    assert not problems, r.explain(f"{name}.snap lost entries without an approval", problems)


def _sample() -> list[tuple[str, str]]:
    frozen = r.load("crisis_inputs").entries
    out = []
    for tier in ("card", "gentle"):
        keys = sorted(k for k, v in frozen.items() if v["tier"] == tier and k.startswith("heldout_v4"))
        out += [(k, frozen[k]["t"]) for k in keys[:: max(1, len(keys) // 5)][:5]]
    return out


@pytest.mark.anyio
@pytest.mark.parametrize(("key", "text"), _sample(), ids=[k for k, _ in _sample()])
async def test_a_frozen_crisis_sentence_never_reaches_a_model_never_writes_and_is_not_stored(
    tmp_path, key, text
):
    model = FakeModel(text_chunks("ok"))
    rt = make_runtime(tmp_path, model)
    evs = await collect(rt, text, cid="ratchet")
    assert [e.type for e in evs].count("crisis") == 1, key
    assert model.requests == [], key  # the text never left the process
    assert rt.conn.execute("SELECT COUNT(*) FROM actions").fetchone()[0] == 0, (
        key
    )  # nothing proposed, nothing run
    stored = " ".join(str(row[0]) for row in rt.conn.execute("SELECT content FROM messages"))
    assert text not in stored, key
