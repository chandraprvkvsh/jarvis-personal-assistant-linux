"""`pa status` says whether Jarvis can hear, with which recogniser, and what to do when it cannot."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from personal_assistant import paths
from personal_assistant.agent import status as st
from personal_assistant.voice import engine_note

VOICE: dict[str, Any] = {"state": "listening", "listening": True, "mode": "handsfree", "connected": True}


def rows(**d: Any) -> dict[str, st.Row]:
    base: dict[str, Any] = {"web": {"up": True}, "voice": VOICE}
    return {r.label: r for r in st.build({**base, **d})}


def test_hearing_yes() -> None:
    r = rows()["hearing"]
    assert r.level == "ok" and r.text.startswith("yes")


@pytest.mark.parametrize(
    ("change", "word"),
    [
        ({"muted": True}, "muted"),
        ({"mic_ok": False}, "microphone"),
        ({"connected": False}, "lost"),
        ({"state": "heat_paused"}, "hot"),
        ({"state": "wake_paused"}, "noise"),
        ({"state": "yielded"}, "another program"),
        ({"state": "idle", "listening": False}, "not listening"),
    ],
)
def test_hearing_no_gives_reason_and_fix(change: dict[str, Any], word: str) -> None:
    r = rows(voice={**VOICE, **change})["hearing"]
    assert r.level == "warn" and r.text.startswith("NO") and word in r.text and r.fix


def test_hearing_no_when_web_or_daemon_is_down() -> None:
    assert rows(web={"up": False})["hearing"].text.startswith("NO")
    assert rows(voice=None)["hearing"].text.startswith("NO")


def test_hearing_push_to_talk() -> None:
    v = {**VOICE, "mode": "ptt", "state": "idle", "listening": False}
    assert "push-to-talk" in rows(voice=v)["hearing"].text


def test_recogniser_in_plain_words() -> None:
    gpu = rows(engine={"stt": "faster-whisper:whisper-small-en:cuda:int8_float16"})["recogniser"]
    assert gpu.text == "whisper-small-en on the GPU"
    cpu = rows(engine={"stt": "faster-whisper:whisper-base-en:cpu:int8"})["recogniser"]
    assert "CPU" in cpu.text
    assert "not loaded" in rows()["recogniser"].text


def test_what_to_do_is_printed() -> None:
    text = st.render(st.build({"web": {"up": False}, "voice": None, "cpu_c": 93.0}))
    assert "What to do:" in text and "fix hearing:" in text and "fix cpu:" in text


def test_engine_note_round_trip_and_dead_process(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paths, "state_dir", lambda: tmp_path)
    assert engine_note.read() is None
    engine_note.write("a:b:cpu", "c")
    assert engine_note.read() == {"stt": "a:b:cpu", "tts": "c"}
    (tmp_path / "voice-engine.json").write_text(json.dumps({"stt": "a", "tts": "c", "pid": 2**40}))
    assert engine_note.read() is None
    (tmp_path / "voice-engine.json").write_text("not json")
    assert engine_note.read() is None


def test_a_failed_recogniser_is_never_reported_as_fine() -> None:
    r = rows(engine={"failed": "yes"})
    assert r["recogniser"].level == "warn" and r["recogniser"].fix == "pa doctor --voice"
    assert r["hearing"].text.startswith("NO") and r["hearing"].fix == "pa doctor --voice"


def test_parakeet_is_not_called_cpu() -> None:
    r = rows(engine={"stt": "parakeet:parakeet-tdt-v2:cpu:int8"})["recogniser"]
    assert r.text == "parakeet-tdt-v2 on Apple Silicon (MLX)"


def test_speaker_down_has_a_fix_and_no_empty_heading() -> None:
    speaker = rows(voice={**VOICE, "output_ok": False})["voice"]
    assert speaker.level == "warn" and "speaker" in speaker.fix
    assert "What to do:" not in st.render([st.Row("voice", "warn", "speaker down")])


def test_wake_pause_names_its_reason() -> None:
    v = {**VOICE, "state": "wake_paused", "phase_reason": "too many segments"}
    assert "too many sounds" in rows(voice=v)["hearing"].text


def test_engine_note_failure_and_reused_pid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paths, "state_dir", lambda: tmp_path)
    engine_note.write_failed()
    assert engine_note.read() == {"failed": "yes"}
    monkeypatch.setattr(engine_note, "_started", lambda pid: "1")
    engine_note.write("a", "b")
    monkeypatch.setattr(engine_note, "_started", lambda pid: "2")
    assert engine_note.read() is None
