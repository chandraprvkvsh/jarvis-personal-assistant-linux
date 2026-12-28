# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
""" "log my weight as seventy two kilos" was proposed as a note, tagged a private
health note ("it is not shared with the model") and then read aloud with "Yes or no": the health text was spoken through
the speaker and a spoken yes could save it.

A note, memory or capture whose text is private (health or relationship) gets no spoken challenge: it is approved on the
screen, like every health entry and like a private evening answer. General notes keep their spoken yes."""

from __future__ import annotations

import pytest

from .helpers import collect, make_runtime
from .va_helpers import Harness

pytestmark = pytest.mark.anyio

PRIVATE = [
    ("notes.quick_note", {"text": "my weight as 72 kilos"}),
    ("notes.quick_note", {"text": "my therapist says I should sleep more"}),
    ("notes.quick_note", {"text": "blood pressure was 140 over 90 this morning"}),
]


@pytest.mark.parametrize(("tool", "args"), PRIVATE)
async def test_a_private_note_gets_no_spoken_challenge(tmp_path, tool, args):
    h = Harness(tmp_path)
    rec = h.propose(tool, args, preview=f"Save note: {args['text']}")
    _, offer = await h.challenge(rec)
    assert not offer.voice and offer.reason == "private_text"
    assert offer.say is None  # nothing of it is read aloud
    assert h.mgr.active is None
    r = await h.say("yes")  # None: no challenge is open, so the word is not an answer
    assert (r is None or r.result != "approved") and h.status(rec) == "proposed"


async def test_a_general_note_keeps_its_spoken_yes(tmp_path):
    h = Harness(tmp_path)
    rec = h.propose(
        "notes.quick_note",
        {"text": "the investor call went well"},
        preview="Save note: the investor call went well",
    )
    _, offer = await h.challenge(rec)
    assert offer.voice and "Yes or no." in offer.say


async def test_the_reply_points_at_the_screen(tmp_path):
    rt = make_runtime(tmp_path, None)
    evs = await collect(rt, "log my weight as 72 kilos", source="voice")
    said = " ".join(getattr(e, "text", "") for e in evs)
    assert "private health note" in said
    assert "Approve it on the screen" in said and "Say yes" not in said
