from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from personal_assistant import cli
from personal_assistant.voice import doctor
from personal_assistant.voice import models as mm
from personal_assistant.voice import select as sel
from personal_assistant.voice.audio import float_to_pcm16, pcm16_to_float, resample
from personal_assistant.voice.bench import word_overlap
from personal_assistant.voice.stt import clean_text

REPO = Path(__file__).resolve().parents[2]


def test_models_list_cli_runs_without_network(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("PA_MODELS_TOML", str(REPO / "models.toml"))
    assert cli.main(["models", "list"]) == 0
    out = capsys.readouterr().out
    assert (
        "kokoro-int8" in out and "missing" in out and "parakeet" not in out
    )  # mac-only model hidden on Linux


def test_models_unknown_name_is_an_error(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PA_MODELS_TOML", str(REPO / "models.toml"))
    assert cli.main(["models", "verify", "nope"]) == 2


def test_all_models_in_repo_are_fully_pinned() -> None:
    man = mm.load_manifest(REPO / "models.toml")
    assert [n for n, s in man.items() if not s.pinned] == []


def test_doctor_reports_missing_models_and_gpu(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PA_MODELS_TOML", str(REPO / "models.toml"))
    hw = sel.HardwareInfo(
        cuda_devices=1,
        gpu_name="GTX",
        vram_total_mb=4096,
        vram_used_mb=3000,
        ort_providers=["CPUExecutionProvider"],
    )
    checks = doctor.run_voice_checks(root=tmp_path, hw=hw)
    by = {c.name: c for c in checks}
    assert by["gpu"].status == "warn" and "1096 MiB free" in by["gpu"].detail
    assert by["model silero-vad"].status == "fail" and by["model kokoro-int8"].status == "fail"
    assert "stt chain" in by and doctor.format_checks(checks).count("\n") >= 5


def test_pcm_roundtrip_and_resample() -> None:
    t = np.arange(2400, dtype=np.float32) / 24000
    x = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    assert np.allclose(pcm16_to_float(float_to_pcm16(x)), x, atol=1e-3)
    y = resample(x, 24000, 16000)
    assert y.shape[0] == 1600 and abs(float(np.sqrt((y**2).mean())) - float(np.sqrt((x**2).mean()))) < 0.01


def test_word_overlap_and_clean_text() -> None:
    assert word_overlap("call the dentist today", "Call the dentist, today!") == 1.0
    assert word_overlap("call the dentist today", "dentist") == 0.25
    assert clean_text("[BLANK_AUDIO] hello (music)  there") == "hello there"


def test_voice_test_check_prints_doctor(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.setenv("PA_MODELS_TOML", str(REPO / "models.toml"))
    rc = cli.main(["voice-test", "--check"])
    out = capsys.readouterr().out
    assert (
        "stt chain" in out and "tts chain" in out and rc == 1
    )  # models are not downloaded in an empty cache


def test_wer_helper() -> None:
    from personal_assistant.voice.bench import WER_SENTENCES, wer

    assert len(WER_SENTENCES) == 20
    assert wer("add a task today", "Add a task today.") == 0.0
    assert wer("add a task today", "add task today") == 0.25
    assert wer("it is twelve days", "it is 12 days") == 0.0


def test_voice_check_fix_line_only_when_not_ok() -> None:
    cs = [
        doctor.Check("espeak-ng", "warn", "missing", "sudo apt install espeak-ng"),
        doctor.Check("gpu", "ok", "x", "n/a"),
    ]
    out = doctor.format_checks(cs)
    assert "       fix: sudo apt install espeak-ng" in out and "n/a" not in out
