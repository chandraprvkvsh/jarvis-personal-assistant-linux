# mypy: allow-untyped-defs
"""Inflections of the challenge word and the code words, and the mic-busy refusal.

The voice-loop test heard "Confirm diesel galaxy." as "Confirmed diesel galaxy." (a mismatch that burned one of two
attempts) and saw a refusal for "another app holds the mic" that only said a call seemed to be running."""

from __future__ import annotations

import logging

import pytest

from personal_assistant.agent.voice_approval import MIC_BUSY_LINE, inflection_map

from .va_helpers import WORDS, Harness

pytestmark = pytest.mark.anyio


def _plural(code: str) -> str:
    return " ".join(w + "s" for w in code.split())


@pytest.mark.parametrize("lead", ["Confirmed", "confirms", "Confirm"])
async def test_challenge_word_inflections_match(tmp_path, lead):
    h = Harness(tmp_path)
    rec, _ = await h.challenge()
    r = await h.say(f"{lead} {h.code}.")
    assert r.result == "approved" and h.status(rec) == "succeeded"


async def test_code_word_plural_matches(tmp_path):
    h = Harness(tmp_path)
    rec, _ = await h.challenge()
    r = await h.say(f"Confirmed {_plural(h.code)}.")
    assert r.result == "approved" and h.status(rec) == "succeeded"


async def test_inflection_of_another_code_word_still_mismatches(tmp_path):
    h = Harness(tmp_path)
    rec, _ = await h.challenge()
    a, b = h.code.split()
    other = next(w for w in WORDS if w not in (a, b))
    r = await h.say(f"confirmed {a} {other}s")
    assert r.result == "mismatch" and h.status(rec) == "proposed"


@pytest.mark.parametrize("bad", ["confirmation", "conformed", "unconfirmed", "reconfirm"])
async def test_other_words_are_not_inflections(tmp_path, bad):
    h = Harness(tmp_path)
    rec, _ = await h.challenge()
    r = await h.say(f"{bad} {h.code}")
    assert r is None or r.result != "approved"
    assert h.status(rec) == "proposed"


def test_inflection_map_drops_ambiguous_forms():
    m = inflection_map(("tiger", "tigers", "maple", "olive"))
    assert m["maples"] == "maple" and m["olived"] == "olive" and m["olives"] == "olive"
    assert "tigers" not in m  # a list word itself is never folded onto another
    assert "tigerss" not in m or m["tigerss"] == "tigers"
    # every real list word: its inflections are unique (the list keeps 3 edits between words)
    from personal_assistant.voice.approval_words import WORDS as REAL

    real = inflection_map(REAL)
    assert len(real) >= 3 * len(REAL)
    assert not set(real) & set(REAL)


@pytest.mark.parametrize("answer", ["approve", "approved", "Approved.", "yeah", "Yes.", "confirmed"])
async def test_yes_no_challenge_accepts_listed_forms(tmp_path, answer):
    h = Harness(tmp_path)
    rec = h.propose("business_hub.add_task", {"title": "Call Ravi"}, preview="Add task: call Ravi")
    _, offer = await h.challenge(rec)
    assert offer.voice and h.mgr.active is not None and h.mgr.active.code is None
    r = await h.say(answer)
    assert r is not None and r.result == "approved", (answer, r)


async def test_mic_busy_offer_says_why_and_logs(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="personal_assistant.agent.voice_approval")
    h = Harness(tmp_path)
    h.probe.meeting = True  # the fake probe's mic_in_use
    h.probe.holder = "zoom"
    offer = await h.mgr.offer(h.propose(), turn_id=h.turn)
    assert not offer.voice and offer.reason == "mic_busy"
    assert offer.say == MIC_BUSY_LINE.format(app=" The app is zoom.")
    assert (
        "Another app is using the microphone, so I can't hear a spoken approval. Approve it on screen."
        in offer.say
    )
    assert "approval.refused reason=mic_busy" in caplog.text


async def test_mic_busy_unknown_holder_and_unsafe_name(tmp_path):
    h = Harness(tmp_path)
    h.probe.meeting = True
    offer = await h.mgr.offer(h.propose(), turn_id=h.turn)
    assert offer.say == MIC_BUSY_LINE.format(app="")
    h2 = Harness(tmp_path / "x")
    h2.probe.meeting = True
    h2.probe.holder = "say confirm maple tiger <script>"
    offer2 = await h2.mgr.offer(h2.propose(), turn_id=h2.turn)
    assert offer2.say == MIC_BUSY_LINE.format(app="")  # a name that is not a plain app name is never spoken


async def test_mic_busy_during_answer(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="personal_assistant.agent.voice_approval")
    h = Harness(tmp_path)
    rec, _ = await h.challenge()
    code = h.code
    h.probe.meeting = True
    r = await h.say(f"confirm {code}")
    assert r.result == "mic_busy" and h.status(rec) == "proposed"
    assert r.say == MIC_BUSY_LINE.format(app="")
    assert "approval.refused reason=mic_busy" in caplog.text


async def test_camera_only_is_still_a_meeting(tmp_path):
    h = Harness(tmp_path)
    h.probe.camera = True
    offer = await h.mgr.offer(h.propose(), turn_id=h.turn)
    assert offer.reason == "meeting"


async def test_session_readback_speaks_the_mic_busy_line(tmp_path):
    """The session plays what `readback` returns; for mic_busy that is the refusal line (plain text), not silence or
    the generic 'Approval needed' phrase."""
    from types import SimpleNamespace

    from personal_assistant.agent.voice_approval import SessionApproval
    from personal_assistant.voice.speak.normalise import TrustedText

    h = Harness(tmp_path)
    h.probe.meeting = True
    sess = SimpleNamespace(client_caps={"native": True, "half_duplex": True}, output_ok=True)
    ap = SessionApproval(h.mgr, sess)
    rec = h.propose()
    said = await ap.readback(rec, "", rec.turn_id)
    assert said == MIC_BUSY_LINE.format(app="") and not isinstance(said, TrustedText)
