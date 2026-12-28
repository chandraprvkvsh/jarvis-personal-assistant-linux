from __future__ import annotations

import wave
from pathlib import Path

import pytest
from pydantic import ValidationError

from personal_assistant.agent import router
from personal_assistant.cli import build_parser, main
from personal_assistant.contracts.fakes import FakeTTS
from personal_assistant.tools.definitions import build_registry
from personal_assistant.voice import say_cli


def test_parser_has_voice_say_and_keeps_other_voice_commands() -> None:
    p = build_parser()
    a = p.parse_args(["voice", "say", "hello there", "--voice", "bf_emma", "--speed", "1.1"])
    assert (a.text, a.voice, a.speed) == ("hello there", "bf_emma", 1.1) and a.func is say_cli._say
    assert p.parse_args(["voice", "status"]).voice_cmd == "status"
    assert p.parse_args(["voice"]).func is not say_cli._say


def test_check_voice_allowlist() -> None:
    assert say_cli.check_voice("af_bella", all_voices=False) is None
    assert "allowlist" in (say_cli.check_voice("am_adam", all_voices=False) or "")
    assert say_cli.check_voice("am_adam", all_voices=True) is None
    assert say_cli.check_voice("../etc", all_voices=True)


def test_say_writes_a_wav_with_normalised_text(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tts = FakeTTS()
    monkeypatch.setattr(say_cli, "_load_tts", lambda: tts)
    out = tmp_path / "x.wav"
    rc = main(
        ["voice", "say", "Meeting at 4:30 PM costs ₹2,50,000.", "--voice", "bf_emma", "--out", str(out)]
    )
    assert rc == 0
    assert "four thirty P M" in capsys.readouterr().out
    assert any("two lakh fifty thousand rupees" in s for s in tts.sentences)
    with wave.open(str(out), "rb") as w:
        assert w.getframerate() == 24000 and w.getnframes() > 0


def test_say_rejects_bad_voice_and_speed(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["voice", "say", "hi", "--voice", "am_adam"]) == 2
    assert main(["voice", "say", "hi", "--voice", "af_heart", "--speed", "5"]) == 2


@pytest.mark.parametrize(
    ("text", "voice"),
    [
        ("use the Emma voice", "bf_emma"),
        ("switch voice to Bella", "af_bella"),
        ("Please use the Kore voice.", "af_kore"),
    ],
)
def test_router_maps_voice_intent(text: str, voice: str) -> None:
    m = router.route(text)
    assert isinstance(m, router.Match) and m.tool == "settings.set_voice" and m.args == {"voice": voice}


def test_router_ignores_other_voices() -> None:
    m = router.route("use the Adam voice")
    assert not (isinstance(m, router.Match) and m.tool == "settings.set_voice")


def test_tool_is_low_local_undoable_and_not_for_the_model() -> None:
    t = build_registry().get("settings.set_voice")
    assert t is not None
    assert t.spec.tier.value == "low" and t.spec.undo.value == "local" and not t.spec.model_callable
    with pytest.raises(ValidationError):
        t.spec.args_model.model_validate({"voice": "am_adam"})
