# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""A GPU is there but libcublas.so.12 is not. CTranslate2 loads the model on the GPU and fails only at the first
real call, so a chain that only loads picks the GPU and every spoken turn crashes (measurement run). The
runtime probed with a real call; the measuring scripts and `pa voice-test` did not, and the doctor said nothing."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from personal_assistant.services import catalogue as C
from personal_assistant.services import preflight
from personal_assistant.voice import cuda
from personal_assistant.voice import models as mm
from personal_assistant.voice import select as sel

ROOT = Path(__file__).resolve().parents[2]
GPU = sel.EngineChoice("faster-whisper", "whisper-small-en", "cuda", "int8_float16")
CPU = sel.EngineChoice("faster-whisper", "whisper-base-en", "cpu", "int8")


class _Whisper:
    def __init__(self, choice):
        self.choice = choice

    def load(self):
        pass  # CTranslate2 loads the model without cublas

    def transcribe(self, audio, **kw):
        if self.choice.device == "cuda":
            raise RuntimeError("Library libcublas.so.12 is not found or cannot be loaded")
        return "text"


def test_the_recogniser_falls_back_to_the_cpu_when_the_first_call_fails(monkeypatch):
    monkeypatch.setattr(sel, "build_stt", lambda c, man, root=None: _Whisper(c))
    eng, choice, failures = sel.load_stt([GPU, CPU], {})
    assert choice == CPU and eng.transcribe(None) == "text"
    assert len(failures) == 1 and "libcublas.so.12" in failures[0]


def test_every_recogniser_is_loaded_with_the_probe():
    files = [p for p in (ROOT / "src").rglob("*.py") if p.name != "select.py"] + list(
        (ROOT / "scripts").glob("*.py")
    )
    bad = [
        str(p.relative_to(ROOT))
        for p in files
        if re.search(r"load_chain\([^)]{0,60}(?:build_stt|plan\.stt)", p.read_text())
    ]
    assert bad == []


VOICE = (
    'version = 1\nsandbox = true\n[service.voice]\ntitle = "V"\nkind = "process"\ncommand = ["/bin/true"]\n'
)


@pytest.mark.parametrize("missing", [["libcublas.so.12"], []])
def test_the_doctor_says_when_a_cuda_library_is_missing(monkeypatch, tmp_path, missing):
    hw = sel.HardwareInfo(system="Linux", machine="x86_64", gpu_name="GTX 1060", vram_total_mb=4096, vram_used_mb=100,
                          cuda_devices=1, ort_providers=["CUDAExecutionProvider"])  # fmt: skip
    monkeypatch.delenv("PA_TTS_CPU", raising=False)
    monkeypatch.setattr(sel, "detect_hardware", lambda: hw)
    monkeypatch.setattr(mm, "model_dir", lambda *_a: tmp_path)
    monkeypatch.setattr(cuda, "missing_libs", lambda: missing)
    (f,) = preflight.speech(C.parse(VOICE))
    if missing:
        assert f.level == "warn" and "libcublas.so.12" in f.message and "CPU" in f.message
        assert "install.sh" in f.hint and not preflight.blocking([f])
    else:
        assert f.level == "ok"


def test_missing_libs_names_what_does_not_load(monkeypatch):
    import ctypes

    monkeypatch.setattr(cuda, "preload_cuda_libs", list)

    def cdll(name, *a, **k):
        if "cublas" in name:
            raise OSError("not found")

    monkeypatch.setattr(ctypes, "CDLL", cdll)
    assert cuda.missing_libs() == ["libcublas.so.12"]
