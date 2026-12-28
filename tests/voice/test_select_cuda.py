from __future__ import annotations

from typing import Any

import pytest

from personal_assistant.contracts.settings import VoiceSettings
from personal_assistant.voice import cuda
from personal_assistant.voice import select as sel

SMI = "NVIDIA GeForce GTX 1060, 4096 MiB, 827 MiB, 595.99.02\n"


def kinds(chain: list[sel.EngineChoice]) -> list[str]:
    return [c.label for c in chain]


def test_parse_nvidia_smi() -> None:
    assert sel.parse_nvidia_smi(SMI) == ("NVIDIA GeForce GTX 1060", 4096, 827, "595.99.02")


def test_linux_cuda_chain() -> None:
    hw = sel.HardwareInfo(cuda_devices=1, vram_total_mb=4096, vram_used_mb=827)
    p = sel.plan_engines(hw)
    assert kinds(p.stt)[0] == "faster-whisper:whisper-small-en:cuda:int8_float16"
    assert (
        kinds(p.stt)[1].endswith("cuda:float16")
        and kinds(p.stt)[-1] == "faster-whisper:whisper-tiny-en:cpu:int8"
    )
    assert kinds(p.tts) == [
        "kokoro:kokoro-int8:cpu:int8",
        "piper:piper-lessac-medium:cpu:int8",
    ]  # no espeak unless PA_VOICE_ALLOW_ESPEAK=1


def test_linux_low_vram_falls_to_cpu_with_note() -> None:
    hw = sel.HardwareInfo(cuda_devices=1, vram_total_mb=4096, vram_used_mb=3500)
    p = sel.plan_engines(hw)
    assert kinds(p.stt)[0] == "faster-whisper:whisper-base-en:cpu:int8" and p.notes


def test_linux_cpu_only() -> None:
    p = sel.plan_engines(sel.HardwareInfo())
    assert kinds(p.stt) == [
        "faster-whisper:whisper-base-en:cpu:int8",
        "faster-whisper:whisper-tiny-en:cpu:int8",
    ]


def test_macos_arm_and_intel() -> None:
    arm = sel.plan_engines(sel.HardwareInfo(system="Darwin", machine="arm64", metal=True))
    assert kinds(arm.stt)[0] == "parakeet:parakeet-tdt-v2:cpu:int8" and arm.stt[-1].kind == "faster-whisper"
    assert arm.tts[-1].kind == "say"
    intel = sel.plan_engines(sel.HardwareInfo(system="Darwin", machine="x86_64", rosetta=True))
    assert [c.kind for c in intel.stt] == ["faster-whisper"] and intel.notes


def test_user_preference_reorders_chain(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PA_VOICE_ALLOW_ESPEAK", "1")  # espeak is in the chain only when the user allows it
    hw = sel.HardwareInfo(cuda_devices=1, vram_total_mb=4096, vram_used_mb=0)
    p = sel.plan_engines(hw, VoiceSettings(stt_engine="whisper-base-en", tts_engine="espeak"))
    assert p.stt[0].model == "whisper-base-en" and p.tts[0].kind == "espeak"
    assert len(p.stt) == 4


def test_detect_hardware_uses_fixed_argv() -> None:
    seen: list[Any] = []

    class CP:
        stdout = SMI

    def run(argv: list[str], **kw: Any) -> CP:
        seen.append(argv)
        assert kw.get("shell") is None
        return CP()

    hw = sel.detect_hardware(run=run)
    if hw.system == "Linux":
        assert seen[0][0] == "nvidia-smi" and hw.vram_free_mb == 4096 - 827 and hw.gpu_name.endswith("1060")


def test_load_chain_falls_back_and_reports() -> None:
    class Eng:
        def __init__(self, ok: bool) -> None:
            self.ok = ok

        def load(self) -> None:
            if not self.ok:
                raise RuntimeError("cuda missing")

    chain = [sel.EngineChoice("faster-whisper", "a", "cuda"), sel.EngineChoice("faster-whisper", "b", "cpu")]
    eng, choice, failures = sel.load_chain(chain, lambda c: Eng(c.device == "cpu"))
    assert choice is chain[1] and eng is not None and "cuda missing" in failures[0]
    eng, choice, failures = sel.load_chain(chain, lambda c: Eng(False))
    assert eng is None and len(failures) == 2


def test_cuda_reexec_sets_path_once_with_fake_exec() -> None:
    env: dict[str, str] = {"LD_LIBRARY_PATH": "/usr/lib"}
    calls: list[tuple[str, list[str]]] = []

    def fake_exec(path: str, args: Any) -> None:
        calls.append((path, list(args)))

    done = cuda.ensure_cuda_libs(
        environ=env,
        execv=fake_exec,
        argv=["/venv/python", "-m", "x"],
        libs=["/n/cublas/lib", "/n/cudnn/lib"],
        platform="linux",
    )
    assert done and calls == [("/venv/python", ["/venv/python", "-m", "x"])]
    assert env["LD_LIBRARY_PATH"] == "/n/cublas/lib:/n/cudnn/lib:/usr/lib" and env[cuda.MARKER] == "1"
    # second call: marker set, no exec
    assert not cuda.ensure_cuda_libs(environ=env, execv=fake_exec, libs=["/n/cublas/lib"], platform="linux")
    assert len(calls) == 1


def test_cuda_reexec_skipped_off_linux_or_without_wheels_or_already_set() -> None:
    def no_exec(path: str, args: Any) -> None:
        raise AssertionError("must not exec")

    assert not cuda.ensure_cuda_libs(environ={}, execv=no_exec, libs=["/a"], platform="darwin")
    assert not cuda.ensure_cuda_libs(environ={}, execv=no_exec, libs=[], platform="linux")
    assert not cuda.ensure_cuda_libs(
        environ={"LD_LIBRARY_PATH": "/a"}, execv=no_exec, libs=["/a"], platform="linux"
    )


def test_tts_threads_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PA_TTS_THREADS", raising=False)
    assert sel.tts_threads() == 2
    monkeypatch.setenv("PA_TTS_THREADS", "4")
    assert sel.tts_threads() == 4
    monkeypatch.setenv("PA_TTS_THREADS", "99")
    assert sel.tts_threads() == 4
    monkeypatch.setenv("PA_TTS_THREADS", "x")
    assert sel.tts_threads() == 2


def test_gpu_kokoro_first_only_with_onnxruntime_gpu() -> None:
    base = dict(cuda_devices=1, vram_total_mb=4096, vram_used_mb=800)
    cpu_ort = sel.plan_engines(sel.HardwareInfo(**base, ort_providers=["CPUExecutionProvider"]))  # type: ignore[arg-type]
    assert cpu_ort.tts[0].kind == "kokoro"
    gpu_ort = sel.plan_engines(
        sel.HardwareInfo(**base, ort_providers=["CUDAExecutionProvider", "CPUExecutionProvider"])  # type: ignore[arg-type]
    )
    assert [c.kind for c in gpu_ort.tts] == ["kokoro-cuda", "kokoro", "piper"]
    low = sel.plan_engines(
        sel.HardwareInfo(
            cuda_devices=1, vram_total_mb=4096, vram_used_mb=3800, ort_providers=["CUDAExecutionProvider"]
        )
    )
    assert low.tts[0].kind == "kokoro"  # not enough free VRAM: stay on the CPU


def test_cuda_lib_dirs_cover_ort_gpu_packages() -> None:
    assert {"nvidia.cublas", "nvidia.cudnn", "nvidia.cuda_runtime", "nvidia.cufft", "nvidia.curand"} <= set(
        cuda._LIB_PACKAGES
    )


def test_fallback_goes_to_the_gpu_only_when_there_is_room(monkeypatch) -> None:
    roomy = sel.HardwareInfo(cuda_devices=1, vram_total_mb=4096, vram_used_mb=1000)
    tight = sel.HardwareInfo(cuda_devices=1, vram_total_mb=4096, vram_used_mb=3000)
    assert sel.fallback_choice(roomy).label == "faster-whisper:whisper-small:cuda:int8_float16"
    assert sel.fallback_choice(tight).label == "faster-whisper:whisper-small:cpu:int8"
    assert sel.fallback_choice(sel.HardwareInfo(system="Darwin")).device == "cpu"


def test_with_fallback_wraps_only_english_only_whisper(monkeypatch, tmp_path) -> None:
    from personal_assistant.voice import models as mm
    from personal_assistant.voice.stt import FallbackSTT

    man = mm.load_manifest()
    monkeypatch.setattr(mm, "verify", lambda spec, root=None: type("R", (), {"ok": True})())
    from personal_assistant.contracts.fakes import FakeSTT

    stt = FakeSTT()
    small_en = sel.EngineChoice("faster-whisper", "whisper-small-en", "cuda", "int8_float16")
    assert isinstance(sel.with_fallback(stt, small_en, man), FallbackSTT)
    assert sel.with_fallback(stt, sel.EngineChoice("faster-whisper", "whisper-large-v3-turbo"), man) is stt
    assert sel.with_fallback(stt, sel.EngineChoice("parakeet", "parakeet-tdt-v2"), man) is stt
    monkeypatch.setenv("PA_STT_FALLBACK", "0")
    assert sel.with_fallback(stt, small_en, man) is stt
    monkeypatch.delenv("PA_STT_FALLBACK")
    monkeypatch.setattr(mm, "verify", lambda spec, root=None: type("R", (), {"ok": False})())
    assert sel.with_fallback(stt, small_en, man) is stt  # model not downloaded: primary alone


def test_fallback_stays_on_the_cpu_when_the_primary_had_to(monkeypatch) -> None:
    """the GPU is listed but its libraries do not load (no libcublas), so the primary chain fell to the CPU. The
    multilingual fallback must follow it; on the GPU it failed on every doubtful (Hinglish) clip and was swallowed."""
    from personal_assistant.voice import models as mm

    man = mm.load_manifest()
    monkeypatch.setattr(mm, "verify", lambda spec, root=None: type("R", (), {"ok": True})())
    roomy = sel.HardwareInfo(cuda_devices=1, vram_total_mb=4096, vram_used_mb=1000)
    monkeypatch.setattr(sel, "detect_hardware", lambda: roomy)
    built: list[str] = []

    def fake_build(c, m, root=None):
        built.append(c.label)
        return object()

    monkeypatch.setattr(sel, "build_stt", fake_build)
    from personal_assistant.contracts.fakes import FakeSTT

    cpu_primary = sel.with_fallback(
        FakeSTT(), sel.EngineChoice("faster-whisper", "whisper-base-en", "cpu", "int8"), man
    )
    cpu_primary._make()  # type: ignore[attr-defined]
    gpu_primary = sel.with_fallback(
        FakeSTT(), sel.EngineChoice("faster-whisper", "whisper-small-en", "cuda", "int8_float16"), man
    )
    gpu_primary._make()  # type: ignore[attr-defined]
    assert built == [
        "faster-whisper:whisper-small:cpu:int8",
        "faster-whisper:whisper-small:cuda:int8_float16",
    ]
