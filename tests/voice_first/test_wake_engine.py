"""The optional acoustic wake engine (`wake_engine = text|acoustic`, pinned openWakeWord 'hey jarvis').

Model files are never needed here: fakes stand in for the ONNX model. The one test that runs the real model is skipped
unless PA_TEST_WAKE_MODEL_DIR points at a fetched `wake-hey-jarvis` folder."""

from __future__ import annotations

import asyncio
import os
import sqlite3
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from personal_assistant.contracts.fakes import FakeAssistantService, FakeSTT, FakeTTS, FakeVAD
from personal_assistant.contracts.settings import VoiceSettings
from personal_assistant.data.db import connect
from personal_assistant.voice import models as mm
from personal_assistant.voice import ws as voice_ws
from personal_assistant.voice.cli import _manifest_selection
from personal_assistant.voice.native import config_cli as cc
from personal_assistant.voice.native import wake
from personal_assistant.voice.native.state import CueSettings, PhaseTracker
from personal_assistant.voice.session import VoiceSessionImpl

from .helpers import Clock, make_daemon, speak_segment


class FakeOWW:
    def __init__(self, score: float = 0.9) -> None:
        self.score = score

    def predict(self, chunk: np.ndarray) -> dict[str, float]:
        return {"hey_jarvis": self.score if (chunk == 1000).any() else 0.0}

    def reset(self) -> None: ...


def _engine(cfg: dict[str, Any], phrase: str | None = "hey jarvis", **kw: Any) -> tuple[Any, str]:
    kw.setdefault("folder", lambda: Path("/nonexistent"))
    kw.setdefault("pinned_factory", lambda d: FakeOWW())
    return wake.load_wake_engine(cfg, phrase, **kw)


# ------------------------------------------------------------------------------------------- engine selection
def test_text_is_the_default_engine() -> None:
    gate, note = _engine({})
    assert gate is None and "text" in note
    gate, note = _engine({"wake_engine": "text", "wake_model": "/x/m.onnx"})
    assert gate is None  # an explicit text choice wins over an old wake_model setting


def test_acoustic_uses_the_pinned_hey_jarvis_model_with_threshold_and_cooldown() -> None:
    seen: list[Path] = []

    def factory(d: Path) -> FakeOWW:
        seen.append(d)
        return FakeOWW()

    gate, note = _engine(
        {"wake_engine": "acoustic", "wake_threshold": 0.7, "wake_cooldown_s": 3},
        folder=lambda: Path("/models/wake-hey-jarvis/v0.5.1"),
        pinned_factory=factory,
    )
    assert gate is not None and "hey jarvis" in note
    assert seen == [Path("/models/wake-hey-jarvis/v0.5.1")]
    assert gate.threshold == 0.7 and gate.cooldown_s == 3.0


@pytest.mark.parametrize("raw", ["abc", 0.0, 1.5, None])
def test_bad_thresholds_fall_back_to_the_default(raw: Any) -> None:
    gate, _ = _engine({"wake_engine": "acoustic", "wake_threshold": raw})
    assert gate is not None and gate.threshold == wake.DEFAULT_ACOUSTIC_THRESHOLD


def test_acoustic_with_another_phrase_falls_back_to_text() -> None:
    gate, note = _engine({"wake_engine": "acoustic"}, phrase="hey petra")
    assert gate is None and "only knows 'hey jarvis'" in note


def test_acoustic_without_the_fetched_model_falls_back_with_the_fetch_command() -> None:
    def missing() -> Path:
        raise mm.ModelError("model wake-hey-jarvis is missing")

    gate, note = _engine({"wake_engine": "acoustic"}, folder=missing)
    assert gate is None and "pa models fetch wake-hey-jarvis" in note


def test_acoustic_runtime_failure_falls_back() -> None:
    def broken(d: Path) -> Any:
        raise RuntimeError("onnxruntime exploded")

    gate, note = _engine({"wake_engine": "acoustic"}, pinned_factory=broken)
    assert gate is None and "failed to load" in note


def test_old_settings_with_only_a_wake_model_stay_acoustic(tmp_path: Path) -> None:
    m = tmp_path / "mine.onnx"
    m.write_bytes(b"x")
    gate, note = _engine({"wake_model": str(m)}, custom_factory=lambda p: FakeOWW())
    assert gate is not None and note == "acoustic wake model loaded"


# ------------------------------------------------------------------------------------------- gate behaviour
def test_cooldown_ignores_repeat_hits_from_the_same_utterance() -> None:
    c = Clock()
    g = wake.AcousticWakeGate(FakeOWW(), threshold=0.5, cooldown_s=2.0, clock=c)
    loud = np.full(1280, 1000 / 32767, dtype=np.float32)
    assert g.feed(loud) is True
    c.t += 0.5
    assert g.feed(loud) is False  # same phrase, still scoring high: one wake only
    c.t += 2.0
    assert g.feed(loud) is True
    assert g.hits == 2


def test_daemon_tells_the_server_the_wake_was_heard_before_sending_audio(tmp_path: Path) -> None:
    async def go() -> tuple[list[dict[str, Any]], int, list[Any]]:
        played: list[Any] = []
        g = wake.AcousticWakeGate(FakeOWW(), threshold=0.5)
        cues = PhaseTracker(played.append, CueSettings(mode="soft", quiet_hours=None))
        d, ws, clock, said = make_daemon(tmp_path, acoustic=g, cues=cues)
        await speak_segment(d)  # no wake word: nothing at all goes out
        assert not ws.audio and not [j for j in ws.json if j.get("type") == "wake_heard"]
        await speak_segment(d, marker=1000 / 32767)
        return ws.json, len(ws.audio), played

    sent, n_audio, played = asyncio.run(go())
    assert [j for j in sent if j.get("type") == "wake_heard"] == [{"type": "wake_heard"}]
    assert n_audio >= 20
    assert len(played) == 1  # the soft 'wake accepted' tone, once


def test_wake_ack_is_silent_with_cues_off_or_in_quiet_hours() -> None:
    played: list[Any] = []
    PhaseTracker(played.append, CueSettings(mode="off", quiet_hours=None)).wake_accepted()
    PhaseTracker(played.append, CueSettings(mode="soft", quiet_hours=(0, 1439))).wake_accepted()
    assert played == []


def test_thinking_cue_is_not_doubled_after_a_wake_ack() -> None:
    played: list[Any] = []
    c = Clock()
    t = PhaseTracker(played.append, CueSettings(mode="soft", quiet_hours=None), clock=c)
    t.update("listening")
    t.wake_accepted()
    t.update("thinking")
    assert len(played) == 1
    c.t += 30
    t.update("listening")
    t.update("thinking")
    assert len(played) == 2  # a later turn without an acoustic wake gets its normal cue


# ------------------------------------------------------------------------------------------- server side
@pytest.mark.parametrize(
    ("heard", "want"),
    [
        ("Hey Jogus, what's on my plate today?", "what's on my plate today?"),
        ("Hey Jarvis, start the planner.", "start the planner."),
        ("Hijarvis start the planner", "start the planner"),
        ("Hey Jervus, read my next reminder.", "read my next reminder."),
        ("Remind me to call mum.", "Remind me to call mum."),  # nothing like the phrase: kept whole
        ("Hey Travis, start the planner.", None),  # a real near-name the model confuses: never a wake
        ("Hey Davis, nice shot.", None),
        ("Hey, Mavis, dinner is ready.", None),
    ],
)
def test_acoustic_strip(heard: str, want: str | None) -> None:
    assert wake.acoustic_strip(heard, "hey jarvis") == want


def _session(clock: Clock) -> VoiceSessionImpl:
    return VoiceSessionImpl(
        vad=FakeVAD(),
        stt=FakeSTT([""]),
        tts=FakeTTS(),
        assistant=FakeAssistantService(),
        settings=VoiceSettings(mode="handsfree", wake_phrase="hey jarvis"),
        clock=clock,
    )


def test_session_accepts_a_garbled_phrase_only_after_an_acoustic_wake() -> None:
    c = Clock()
    s = _session(c)
    garbled = "Hey Jogus, what's on my plate today?"
    assert s._wake_filter(garbled) is None  # text engine: a mishearing is not a wake
    s.acoustic_wake()
    assert s._wake_filter(garbled) == "what's on my plate today?"
    c.t += wake.ACOUSTIC_WAKE_TTL_S + 1
    assert s._wake_filter(garbled) is None  # stale: it covered one segment only


def test_ws_command_wake_heard_reaches_the_session() -> None:
    c = Clock()
    s = _session(c)
    asyncio.run(voice_ws._command(s, {"type": "wake_heard"}))
    assert s._acoustic_wake_fresh()


# ------------------------------------------------------------------------------------------- settings and models
@pytest.fixture
def conn(tmp_path: Path) -> sqlite3.Connection:
    return connect(tmp_path / "a.db")


def test_set_wake_engine_and_threshold(conn: sqlite3.Connection) -> None:
    r = cc.set_value(conn, "wake-engine", "acoustic")
    assert r.ok and "pa models fetch wake-hey-jarvis" in r.message and "non-commercial" in r.message
    assert "only hears 'hey jarvis'" in r.message  # no phrase saved yet
    cc.set_value(conn, "wake-phrase", "hey jarvis")
    assert "only hears" not in cc.set_value(conn, "wake-engine", "acoustic").message
    assert cc.set_value(conn, "wake-threshold", "0.6").ok
    assert not cc.set_value(conn, "wake-threshold", "2").ok
    assert not cc.set_value(conn, "wake-engine", "neural").ok
    nat = cc.load_native(conn)
    assert nat["wake_engine"] == "acoustic" and nat["wake_threshold"] == 0.6
    assert any("acoustic 'hey jarvis'" in line for line in cc.status_report(conn, {}))
    assert cc.set_value(conn, "wake-engine", "text").ok
    assert any(line == "wake engine: text check" for line in cc.status_report(conn, {}))


def test_models_toml_pins_the_wake_model_and_keeps_it_out_of_the_default_fetch() -> None:
    spec = mm.load_manifest()[wake.PINNED_WAKE_MODEL]
    assert spec.pinned and spec.source == "github-release" and spec.revision == "v0.5.1"
    assert spec.license == "CC-BY-NC-SA-4.0"
    assert tuple(f.name for f in spec.files) == wake.PINNED_WAKE_FILES
    assert all(f.size > 0 for f in spec.files)
    assert wake.PINNED_WAKE_MODEL not in {m.name for m in _manifest_selection([], all_platforms=False)}


def test_onnx_wake_word_rejects_wrong_chunks() -> None:
    from personal_assistant.voice.native.oww_onnx import OnnxWakeWord

    m = OnnxWakeWord.__new__(OnnxWakeWord)  # no model files needed to check the input contract
    with pytest.raises(ValueError):
        m.predict(np.zeros(1000, dtype=np.int16))
    with pytest.raises(ValueError):
        m.predict(np.zeros(1280, dtype=np.float32))


@pytest.mark.skipif(
    not os.environ.get("PA_TEST_WAKE_MODEL_DIR"), reason="needs the fetched wake-hey-jarvis model"
)
def test_real_model_scores_silence_low() -> None:  # pragma: no cover - optional, needs the model files
    from personal_assistant.voice.native.oww_onnx import OnnxWakeWord

    d = Path(os.environ["PA_TEST_WAKE_MODEL_DIR"])
    m = OnnxWakeWord(*(d / n for n in wake.PINNED_WAKE_FILES))
    scores = [m.predict(np.zeros(1280, dtype=np.int16))["hey_jarvis"] for _ in range(40)]
    assert max(scores) < 0.1
