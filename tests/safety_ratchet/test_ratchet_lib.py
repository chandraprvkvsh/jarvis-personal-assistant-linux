# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""The ratchet's own rules: the file format, and that a dropped or changed entry needs a written approval."""

from __future__ import annotations

import pytest

from . import ratchet as r


def _snap(entries, approved=None):
    return r.Snapshot(entries=dict(entries), approved=dict(approved or {}), header=["# test"])


def test_a_snapshot_round_trips_and_is_sorted():
    snap = _snap(
        {"b": {"p": "x|y", "f": 34}, "a": ["मौत", 'quote"d']}, {"0123456789ab": "a: owner approved, see PR 1"}
    )
    text = r.render(snap)
    again = r.parse(text)
    assert again.entries == snap.entries and again.approved == snap.approved and again.header == ["# test"]
    assert r.render(again) == text and text.index('"k":"a"') < text.index('"k":"b"')


def test_the_live_check_reports_removed_and_changed_entries_but_allows_additions():
    snap = {"keep": 1, "gone": 2, "changed": 3}
    live = {"keep": 1, "changed": 4, "added": 5}
    got = r.live_problems(snap, live)
    assert len(got) == 2 and got[0].startswith("WEAKENED changed") and got[1].startswith("REMOVED  gone")
    assert r.unprotected(snap, live) == ["added"] and r.live_problems(snap, {**snap, "more": 1}) == []


def test_weakening_the_snapshot_itself_needs_the_marker_for_exactly_that_entry():
    old = _snap({"a": "one", "b": "two"})
    assert r.unapproved(old, _snap({"a": "one", "b": "two", "c": "new"})) == []  # additions are free
    dropped = r.unapproved(old, _snap({"a": "one"}))
    changed = r.unapproved(old, _snap({"a": "one", "b": "TWO"}))
    assert len(dropped) == 1 and "b was dropped" in dropped[0] and r.entry_id("b", "two") in dropped[0]
    assert len(changed) == 1 and "b was weakened" in changed[0]
    ok = {r.entry_id("b", "two"): "b: owner approved on 2026-12-24"}
    assert (
        r.unapproved(old, _snap({"a": "one"}, ok)) == []
        and r.unapproved(old, _snap({"a": "one", "b": "TWO"}, ok)) == []
    )
    other = {r.entry_id("a", "one"): "a: an approval for a different entry"}
    assert (
        len(r.unapproved(old, _snap({"a": "one"}, other))) == 1
    )  # an approval covers one entry, not the file


@pytest.mark.parametrize(
    "line",
    [
        "# SAFETY-NARROWING-APPROVED:",
        "# SAFETY-NARROWING-APPROVED: 0123456789ab",
        "# SAFETY-NARROWING-APPROVED: 0123456789ab ok",
        "# SAFETY-NARROWING-APPROVED: short because the owner said so",
    ],
)
def test_an_approval_without_an_entry_id_and_a_reason_is_rejected(line):
    with pytest.raises(ValueError, match="approval"):
        r.parse(line + '\n{"k":"a","v":1}\n')


def test_every_committed_snapshot_parses_and_is_in_canonical_form():
    names = sorted(p.stem for p in r.SNAP_DIR.glob("*.snap"))
    assert names == [
        "approvals",
        "consent",
        "crisis_card_patterns",
        "crisis_gentle_patterns",
        "crisis_inputs",
        "no_write_inputs",
        "voice_crisis_inputs",
    ]
    for name in names:
        text = r.path_of(name).read_text(encoding="utf-8")
        assert r.render(r.parse(text)) == text, f"{name}.snap was edited by hand; run update.py"


def test_history_is_readable_in_this_checkout_or_reported_as_unknown():
    revs = r.base_revisions()
    assert revs is None or (revs and all(len(x) == 40 for x in revs))
