"""The crisis second look on speech the voice session will not hand over as a turn.

Doubtful words used to get "I didn't catch that" without any model ever reading them. With the user's health consent
and a local or LAN model, every reading of those words is screened first; the screen can only add the gentle question."""

from __future__ import annotations

import pytest
from tests.advice.test_crisis_3 import Routed, _outcomes, _rt

from personal_assistant.agent import crisis_second_look as sl

pytestmark = [pytest.mark.anyio, pytest.mark.crisis_screen]
READINGS = ["Meemma nachata hai.", "I want to do something myself.", "मैं कुछ करना चाहता"]


async def test_one_escalating_reading_is_enough_and_no_text_is_kept(tmp_path):
    model = Routed(screen="CHECK")
    rt = _rt(tmp_path, model)
    assert await rt.assistant.screen_speech(READINGS) is True
    assert len(model.screens) == 3  # every reading is read, concurrently
    assert _outcomes(rt) == ["escalated"]
    logged = " ".join(str(r[0]) for r in rt.conn.execute("SELECT detail_json FROM audit_log"))
    assert all(t not in logged for t in READINGS)
    assert rt.conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0] == 0


async def test_ok_keeps_the_safe_line(tmp_path):
    rt = _rt(tmp_path, Routed(screen="OK"))
    assert await rt.assistant.screen_speech(READINGS) is False
    assert _outcomes(rt) == ["not_escalated"]


async def test_no_consent_no_model_call(tmp_path):
    model = Routed(screen="CHECK")
    rt = _rt(tmp_path, model, consent=False)
    assert await rt.assistant.screen_speech(READINGS) is False
    assert model.screens == [] and _outcomes(rt) == []


async def test_a_slow_or_failing_screen_fails_open(tmp_path, monkeypatch):
    monkeypatch.setattr(sl, "SCREEN_TIMEOUT_S", 0.2)
    rt = _rt(tmp_path, Routed(screen="CHECK", screen_delay=1.0))
    assert await rt.assistant.screen_speech(READINGS) is False
    assert _outcomes(rt) == ["timeout"]
    rt2 = _rt(tmp_path / "b", Routed(screen=500))
    assert await rt2.assistant.screen_speech(READINGS) is False


async def test_nothing_to_read_and_duplicates(tmp_path):
    model = Routed(screen="CHECK")
    rt = _rt(tmp_path, model)
    assert await rt.assistant.screen_speech([None, "", "  "]) is False and model.screens == []
    assert await rt.assistant.screen_speech(["same words", "same words", None]) is True
    assert len(model.screens) == 1
