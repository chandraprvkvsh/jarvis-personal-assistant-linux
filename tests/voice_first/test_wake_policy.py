"""Item 1: wake-word quality. Text-side policy (name at the start, near-name deny list), the wake-candidate budget,
and the optional acoustic gate (openWakeWord, user-supplied model; faked here: no model is bundled)."""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import pytest

from personal_assistant.voice.native import wake
from personal_assistant.voice.native.wake import WakeBudget, fuzzy_wake_filter, wake_candidate

from .helpers import make_daemon, speak_segment, win

P = "hey petra"


@pytest.mark.parametrize(
    "heard",
    [
        "Hey, Petta, can you come here?",  # the measured false accept ("hey Peta")
        "hey peta can you help me",
        "hey pita bread is in the fridge",
        "Hey Pietra, check this.",
        "hey tetra pak is recyclable",
        "hey petri dish",
        "Hey, Petrie, come here",
        "heypetta go",  # a merged near-name must not slip through the joined-letters path
    ],
)
def test_near_names_do_not_wake(heard: str) -> None:
    assert fuzzy_wake_filter(heard, P) is None


@pytest.mark.parametrize(
    "heard,phrase",
    [
        ("hey travis what's up", "hey jarvis"),
        ("service is slow", "jarvis"),
        ("hey harvest time", "hey jarvis"),
    ],
)
def test_near_names_for_other_phrases(heard: str, phrase: str) -> None:
    assert fuzzy_wake_filter(heard, phrase) is None


@pytest.mark.parametrize(
    "heard",
    [
        "hey petra what time is it",
        "Hey, Petra! what time is it",
        "hay petra what time is it",
        "Hey Petra. What time is it?",
    ],
)
def test_real_wake_still_works(heard: str) -> None:
    out = fuzzy_wake_filter(heard, P)
    assert out is not None and out.lower().startswith("what time is it")


@pytest.mark.parametrize(
    "heard", ["so hey petra what time is it", "I told her hey petra", "tell petra hello"]
)
def test_name_must_be_at_the_start(heard: str) -> None:
    assert fuzzy_wake_filter(heard, P) is None


def test_denylist_ships_as_a_data_file() -> None:
    deny = wake.near_name_denylist()
    assert {"peta", "petta", "pita", "travis"} <= deny
    assert "petra" not in deny and "jarvis" not in deny


def test_wake_candidate_is_cheap_and_narrow() -> None:
    assert wake_candidate("hey petra what time is it", P)
    assert wake_candidate("hey peter bring the laptop", P)  # a near miss is a candidate (counted), not a wake
    assert not wake_candidate("the meeting moved to friday so let's wait", P)
    assert not wake_candidate("hey there how are you", P)
    assert not wake_candidate("", P)


# ---------------------------------------------------------------------------- budget: candidates only


def test_conversation_without_the_name_never_pauses_the_daemon(tmp_path: Path) -> None:
    """VOICE-ASSESSMENT measured 15-16 segments a minute of plain conversation; the old budget paused at 12."""

    async def go() -> tuple[bool, list[str], int]:
        d, ws, clock, said = make_daemon(tmp_path)
        for _ in range(20):  # 20 segments within one minute
            await speak_segment(d)
            clock.t += 3
        return d.budget.paused(), said, len(ws.audio)

    paused, said, sent = asyncio.run(go())
    assert not paused and not said
    assert sent > 0  # without an acoustic gate the server still gets the segments (it does the text check)


def test_server_wake_paused_event_pauses_the_daemon(tmp_path: Path) -> None:
    async def go() -> tuple[bool, list[str], list[str | None]]:
        d, ws, clock, said = make_daemon(tmp_path)
        await d._on_event({"type": "error", "code": "wake_paused", "message": wake.NOISY_MESSAGE})
        return d.budget.paused(), said, [j.get("mode") for j in ws.json if j["type"] == "hello"]

    paused, said, modes = asyncio.run(go())
    assert paused and said and said[0].startswith("Noisy room")
    assert modes == ["ptt"]


def test_transcription_ceiling_still_protects_the_cpu(tmp_path: Path) -> None:
    async def go() -> bool:
        d, ws, clock, said = make_daemon(tmp_path)
        for _ in range(45):
            await speak_segment(d)
            clock.t += 1
        return d.ceiling.paused()

    assert asyncio.run(go())


def test_wake_budget_trip() -> None:
    t = [0.0]
    b = WakeBudget(clock=lambda: t[0])
    b.trip()
    assert b.paused()
    t[0] += 301
    assert not b.paused() and b.resumed()


# ---------------------------------------------------------------------------- acoustic gate (fake model)


class FakeOWW:
    """Stands in for openwakeword.Model: scores 0.9 on a chunk whose int16 sample 1 is the marker, else 0.0."""

    def __init__(self) -> None:
        self.calls = 0

    def predict(self, chunk: np.ndarray) -> dict[str, float]:
        self.calls += 1
        assert chunk.dtype == np.int16 and chunk.shape[0] == 1280
        return {"mine": 0.9 if (chunk == 1000).any() else 0.0}

    def reset(self) -> None: ...


def test_acoustic_gate_absent_is_graceful(tmp_path: Path) -> None:
    gate, reason = wake.load_acoustic_gate(None)
    assert gate is None and "no wake model" in reason
    gate, reason = wake.load_acoustic_gate(str(tmp_path / "missing.onnx"))
    assert gate is None and "not found" in reason


def test_acoustic_gate_never_loads_bundled_pretrained_models(tmp_path: Path) -> None:
    m = tmp_path / "alexa_v0.1.onnx"
    m.write_bytes(b"x")
    gate, reason = wake.load_acoustic_gate(str(m), factory=lambda p: FakeOWW())
    assert gate is not None  # a user-supplied path is used as given (the user trained or licensed it)
    gate, reason = wake.load_acoustic_gate("alexa", factory=lambda p: FakeOWW())
    assert (
        gate is None and "file path" in reason
    )  # bare names would pick openWakeWord's non-commercial models


def test_acoustic_gate_drops_segments_without_the_wake_word(tmp_path: Path) -> None:
    async def go() -> tuple[int, int, int]:
        g = wake.AcousticWakeGate(FakeOWW(), threshold=0.5)
        d, ws, clock, said = make_daemon(tmp_path, acoustic=g)
        await speak_segment(d)  # plain speech: dropped in the daemon, never sent
        n_plain = len(ws.audio)
        await speak_segment(d, marker=1000 / 32767)  # the wake word: whole segment (with pre-roll) goes out
        n_wake = len(ws.audio)
        return n_plain, n_wake, len(d.budget._calls)

    n_plain, n_wake, counted = asyncio.run(go())
    assert n_plain == 0
    assert n_wake >= 20
    assert counted == 1  # only the detection counts against the budget


def test_acoustic_gate_is_bypassed_right_after_the_assistant_spoke(tmp_path: Path) -> None:
    """An approval answer or a follow-up has no wake word: it must still reach the server."""

    async def go() -> int:
        g = wake.AcousticWakeGate(FakeOWW(), threshold=0.5)
        d, ws, clock, said = make_daemon(tmp_path, acoustic=g, headphones="yes")
        d.sink.buffer.last_audio_t = clock.t  # TTS just finished
        clock.t += 2
        await speak_segment(d)
        return len(ws.audio)

    assert asyncio.run(go()) >= 20


def test_status_reports_wake_engine(tmp_path: Path) -> None:
    d, *_ = make_daemon(tmp_path)
    assert d.status()["wake_engine"] == "text"
    g = wake.AcousticWakeGate(FakeOWW(), threshold=0.5)
    d2, *_ = make_daemon(tmp_path, acoustic=g)
    assert d2.status()["wake_engine"] == "acoustic"
    _ = win


def test_paths_inside_the_openwakeword_package_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """openwakeword 0.4.0 (what resolves on Python 3.14) ships its non-commercial pretrained models inside the
    package: a path into that folder is refused even when given explicitly."""
    pkg = tmp_path / "site" / "openwakeword" / "resources" / "models"
    pkg.mkdir(parents=True)
    bundled = pkg / "alexa_v0.1.onnx"
    bundled.write_bytes(b"x")
    monkeypatch.setattr(wake, "_bundled_model_dirs", lambda: [pkg])
    gate, reason = wake.load_acoustic_gate(str(bundled), factory=lambda p: FakeOWW())
    assert gate is None and "bundled" in reason


def test_factory_supports_old_and_new_openwakeword_signatures() -> None:
    calls: list[dict] = []

    class Old:
        def __init__(self, wakeword_model_paths: list[str]) -> None:
            calls.append({"old": wakeword_model_paths})

    class New:
        def __init__(self, wakeword_models: list[str], inference_framework: str) -> None:
            calls.append({"new": wakeword_models, "fw": inference_framework})

    wake._make_oww(Old, "/x/m.onnx")
    wake._make_oww(New, "/x/m.onnx")
    assert calls == [{"old": ["/x/m.onnx"]}, {"new": ["/x/m.onnx"], "fw": "onnx"}]
