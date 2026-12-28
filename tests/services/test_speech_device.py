# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Speech ran on the CPU on a machine with an NVIDIA GPU and nothing said so."""

from __future__ import annotations

import pytest

from personal_assistant.services import catalogue as C
from personal_assistant.services import preflight
from personal_assistant.voice import cuda, select
from personal_assistant.voice import models as mm

VOICE = (
    'version = 1\nsandbox = true\n[service.voice]\ntitle = "V"\nkind = "process"\ncommand = ["/bin/true"]\n'
)
CUDA = ["CUDAExecutionProvider", "CPUExecutionProvider"]


@pytest.fixture
def check(monkeypatch, tmp_path):
    monkeypatch.delenv("PA_TTS_CPU", raising=False)

    def go(have_models=True, names=None, **hw):
        base = {"system": "Linux", "machine": "x86_64", "gpu_name": "GTX 1060", "vram_total_mb": 4096,
                "vram_used_mb": 100, "cuda_devices": 1, "ort_providers": CUDA}  # fmt: skip
        monkeypatch.setattr(select, "detect_hardware", lambda: select.HardwareInfo(**{**base, **hw}))
        monkeypatch.setattr(cuda, "missing_libs", list)
        monkeypatch.setattr(mm, "model_dir", lambda *_a: tmp_path if have_models else tmp_path / "none")
        return preflight.speech(C.parse(VOICE), names)

    return go


def test_gpu_speech_is_ok(check):
    (f,) = check()
    assert f.level == "ok" and "GTX 1060" in f.message


@pytest.mark.parametrize(
    ("hw", "what"),
    [
        ({"ort_providers": ["CPUExecutionProvider"]}, "voice on the CPU"),
        ({"cuda_devices": 0, "ort_providers": []}, "recogniser and voice on the CPU"),
    ],
)
def test_missing_gpu_packages_are_a_warning_with_the_fix(check, hw, what):
    (f,) = check(**hw)
    assert f.level == "warn" and what in f.message and "install.sh" in f.hint
    assert not preflight.blocking([f])


def test_missing_gpu_models_are_named(check):
    (f,) = check(have_models=False)
    assert f.level == "warn" and f.hint == "pa models fetch kokoro-fp16-gpu whisper-small-en"


def test_a_full_gpu_is_said_as_that(check):
    (f,) = check(vram_used_mb=4000)
    assert f.level == "warn" and "96 MiB" in f.message


@pytest.mark.parametrize("hw", [{"gpu_name": ""}, {"system": "Darwin"}])
def test_no_nvidia_gpu_says_nothing(check, hw):
    assert check(**hw) == []


def test_another_service_only_says_nothing(check):
    assert check(names=["planner"]) == []


def test_a_check_that_breaks_is_said_and_never_raises(monkeypatch):
    def boom():
        raise RuntimeError("driver")

    monkeypatch.setattr(select, "detect_hardware", boom)
    (f,) = preflight.speech(C.parse(VOICE))
    assert f.level == "warn" and "could not check" in f.message
