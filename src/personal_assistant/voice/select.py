"""Runtime selection of STT/TTS engines per platform and GPU, with the fallback chains.

`detect_hardware` is pure probing (fixed argument lists, guarded imports). `plan_engines` turns
hardware into ordered chains; `load_chain` builds and loads the first engine that works and records
why earlier ones failed.
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from personal_assistant.contracts.settings import VoiceSettings
from personal_assistant.contracts.voice import VAD, STTEngine, TTSEngine
from personal_assistant.voice import models as mm

# Optional larger speech models (settings.voice.stt_engine = the key). Measured on 33 generated clips: none beat small.en.
EXTRA_STT = {"whisper-medium-en": "whisper-medium-en", "whisper-distil-large-v3": "whisper-distil-large-v3",
             "whisper-large-v3-turbo": "whisper-large-v3-turbo"}  # fmt: skip
MIN_FREE_VRAM_MB = 1500
# HEURISTIC: the default EXHAUSTIVE cuDNN search re-benchmarks convolution algorithms for every new input length, which costs
# 250-550 ms on each new sentence length (measured); the heuristic choice is within a few ms of it.
CUDA_PROVIDERS: list[str | tuple[str, dict[str, str]]] = [
    ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
    "CPUExecutionProvider",
]
Runner = Callable[..., Any]


@dataclass
class HardwareInfo:
    system: str = "Linux"
    machine: str = "x86_64"
    cuda_devices: int = 0
    gpu_name: str = ""
    vram_total_mb: int = 0
    vram_used_mb: int = 0
    driver: str = ""
    ort_providers: list[str] = field(default_factory=list)
    metal: bool = False
    rosetta: bool = False
    min_free_mb: int = MIN_FREE_VRAM_MB  # the coexistence guard may raise or lower it (setting)

    @property
    def vram_free_mb(self) -> int:
        return max(0, self.vram_total_mb - self.vram_used_mb)

    @property
    def cuda_usable(self) -> bool:
        return self.system == "Linux" and self.cuda_devices > 0 and self.vram_free_mb >= self.min_free_mb

    @property
    def apple_silicon(self) -> bool:
        return self.system == "Darwin" and self.machine == "arm64"


def parse_nvidia_smi(out: str) -> tuple[str, int, int, str]:
    """`name, total MiB, used MiB, driver` from `--format=csv,noheader` output (first GPU)."""
    line = out.strip().splitlines()[0]
    name, total, used, driver = [x.strip() for x in line.split(",")]
    return name, int(total.split()[0]), int(used.split()[0]), driver


def detect_hardware(run: Runner = subprocess.run) -> HardwareInfo:
    hw = HardwareInfo(system=platform.system(), machine=platform.machine())
    try:
        import onnxruntime as ort  # type: ignore[import-not-found,import-untyped,unused-ignore]

        hw.ort_providers = list(ort.get_available_providers())
    except Exception:
        pass
    if hw.system == "Linux":
        try:
            import ctranslate2  # type: ignore[import-not-found,import-untyped,unused-ignore]

            hw.cuda_devices = int(ctranslate2.get_cuda_device_count())
        except Exception:
            hw.cuda_devices = 0
        try:
            cp = run(
                ["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
                 "--format=csv,noheader"],
                capture_output=True, text=True, timeout=10, check=True,
            )  # fmt: skip
            hw.gpu_name, hw.vram_total_mb, hw.vram_used_mb, hw.driver = parse_nvidia_smi(cp.stdout)
        except Exception:
            if hw.cuda_devices:
                hw.vram_total_mb = hw.vram_used_mb = 0  # unknown memory: treated as not usable
    elif hw.system == "Darwin":
        try:
            import mlx.core as mx  # type: ignore[import-not-found,import-untyped,unused-ignore]

            hw.metal = bool(mx.metal.is_available())  # API name UNVERIFIED across mlx versions
        except Exception:
            hw.metal = False
        try:
            cp = run(["sysctl", "-n", "sysctl.proc_translated"], capture_output=True, text=True, timeout=5)
            hw.rosetta = cp.stdout.strip() == "1"
        except Exception:
            pass
    return hw


@dataclass(frozen=True)
class EngineChoice:
    kind: str  # faster-whisper | parakeet | kokoro | espeak | say
    model: str = ""  # models.toml key
    device: str = "cpu"
    compute_type: str = "int8"

    @property
    def label(self) -> str:
        return ":".join(x for x in (self.kind, self.model, self.device, self.compute_type) if x)


@dataclass
class EnginePlan:
    stt: list[EngineChoice]
    tts: list[EngineChoice]
    notes: list[str] = field(default_factory=list)


def plan_engines(hw: HardwareInfo, settings: VoiceSettings | None = None) -> EnginePlan:
    s = settings or VoiceSettings()
    notes: list[str] = []
    fw = EngineChoice
    kokoro = [fw("kokoro", "kokoro-int8")]
    if hw.system == "Linux":
        tts = [*kokoro, fw("piper", "piper-lessac-medium")]
        from personal_assistant.voice.native.phrases import espeak_allowed

        if (
            espeak_allowed()
        ):  # the mechanical voice: only when the user asked for it (PA_VOICE_ALLOW_ESPEAK=1)
            tts.append(fw("espeak"))
        if (
            hw.cuda_usable
            and "CUDAExecutionProvider" in hw.ort_providers
            and os.environ.get("PA_TTS_CPU") != "1"
        ):
            # onnxruntime-gpu is installed: Kokoro fp16 on the GPU (RTF 0.2 on an entry-level laptop GPU); falls back to the CPU int8 file
            tts.insert(0, fw("kokoro-cuda", "kokoro-fp16-gpu", "cuda", "fp16"))
        if hw.cuda_usable:
            stt = [
                fw("faster-whisper", "whisper-small-en", "cuda", "int8_float16"),
                fw("faster-whisper", "whisper-small-en", "cuda", "float16"),
                fw("faster-whisper", "whisper-base-en", "cpu", "int8"),
                fw("faster-whisper", "whisper-tiny-en", "cpu", "int8"),
            ]
        else:
            if hw.cuda_devices and hw.vram_free_mb < MIN_FREE_VRAM_MB:
                notes.append(f"CUDA skipped: {hw.vram_free_mb} MiB free, need {MIN_FREE_VRAM_MB}")
            stt = [
                fw("faster-whisper", "whisper-base-en", "cpu", "int8"),
                fw("faster-whisper", "whisper-tiny-en", "cpu", "int8"),
            ]
    elif hw.system == "Darwin":
        base = fw("faster-whisper", "whisper-base-en", "cpu", "int8")
        stt = [fw("parakeet", "parakeet-tdt-v2"), base] if hw.apple_silicon else [base]
        tts = [*kokoro, fw("say")]
        if hw.rosetta:
            notes.append("Python runs under Rosetta (x86): install an arm64 Python for Parakeet and speed")
    else:
        stt = [fw("faster-whisper", "whisper-base-en", "cpu", "int8")]
        tts = list(kokoro)
    extra = EXTRA_STT.get(s.stt_engine or "")
    if extra is not None and hw.system == "Linux":
        # opt-in larger models (not better on the controlled comparison, see STATUS); GPU only, the VRAM guard decides at runtime
        stt = [fw("faster-whisper", extra, "cuda", "int8_float16"), *stt] if hw.cuda_usable else stt
    stt = _prefer(stt, s.stt_engine)
    tts = _prefer(tts, s.tts_engine)
    return EnginePlan(stt=stt, tts=tts, notes=notes)


def _prefer(chain: list[EngineChoice], wanted: str | None) -> list[EngineChoice]:
    if not wanted:
        return chain
    first = [c for c in chain if wanted in (c.kind, c.model, c.label)]
    return first + [c for c in chain if c not in first]


def _spec(manifest: dict[str, mm.ModelSpec], name: str) -> mm.ModelSpec:
    try:
        return manifest[name]
    except KeyError as e:
        raise mm.ModelError(f"model {name!r} is not in models.toml") from e


FALLBACK_MODEL = (
    "whisper-small"  # multilingual; used only when the English-only result is doubtful (voice/stt.py)
)
FALLBACK_GPU_MIN_FREE_MB = (
    1200  # free VRAM needed at build time to put the fallback (about 550 MiB) on the GPU
)


def fallback_choice(hw: HardwareInfo) -> EngineChoice:
    """GPU int8_float16 when the card has room right now, else CPU int8 (about 3 s per reading at 2 threads)."""
    if hw.system == "Linux" and hw.cuda_devices > 0 and hw.vram_free_mb >= FALLBACK_GPU_MIN_FREE_MB:
        return EngineChoice("faster-whisper", FALLBACK_MODEL, "cuda", "int8_float16")
    return EngineChoice("faster-whisper", FALLBACK_MODEL, "cpu", "int8")


def with_fallback(
    stt: STTEngine, choice: EngineChoice | None, manifest: dict[str, mm.ModelSpec], root: Path | None = None
) -> STTEngine:
    """Wrap an English-only Whisper engine so a doubtful result also gets a multilingual reading (Hinglish).

    Off for engines without Whisper confidence (Parakeet), for multilingual primaries, when `PA_STT_FALLBACK=0`, and when the
    fallback model is not downloaded (`pa models fetch whisper-small`): the primary then runs alone, as before.
    """
    from personal_assistant.voice.stt import FallbackSTT

    if os.environ.get("PA_STT_FALLBACK") == "0" or choice is None or choice.kind != "faster-whisper":
        return stt
    if not choice.model.endswith("-en") or FALLBACK_MODEL not in manifest:
        return stt
    if not mm.verify(manifest[FALLBACK_MODEL], root).ok:
        return stt

    def make() -> STTEngine:
        fb = fallback_choice(detect_hardware())
        if choice.device == "cpu":
            # the primary runs on the CPU (no GPU, or its CUDA libraries did not load): so does the fallback. On the GPU it
            # failed on every doubtful clip and the failure was swallowed
            fb = EngineChoice(fb.kind, fb.model, "cpu", "int8")
        return build_stt(fb, manifest, root)

    return FallbackSTT(stt, make)


def tts_threads(default: int = 2) -> int:
    """CPU threads for Kokoro: 2 by default (thermal budget); PA_TTS_THREADS=1..4 overrides.

    Measured on a an entry-level GPU: 2 threads run 1.3x slower than real time, 4 threads 0.8x.
    """
    try:
        return max(1, min(4, int(os.environ.get("PA_TTS_THREADS", str(default)))))
    except ValueError:
        return default


def build_stt(c: EngineChoice, manifest: dict[str, mm.ModelSpec], root: Path | None = None) -> STTEngine:
    from personal_assistant.voice.stt import FasterWhisperSTT, ParakeetSTT

    d = mm.path_for(_spec(manifest, c.model), root=root)
    if c.kind == "faster-whisper":
        from personal_assistant.voice.vocab import stored_prompt

        # English-only models get the user's vocabulary prompt (measured, voice/vocab.py); the multilingual
        # fallback that reads Hinglish does not
        return FasterWhisperSTT(
            d,
            device=c.device,
            compute_type=c.compute_type,
            prompt_source=stored_prompt if c.model.endswith("-en") else None,
        )
    if c.kind == "parakeet":
        return ParakeetSTT(d)
    raise mm.ModelError(f"unknown STT engine {c.kind!r}")


def build_tts(c: EngineChoice, manifest: dict[str, mm.ModelSpec], root: Path | None = None) -> TTSEngine:
    from personal_assistant.voice.tts import EspeakTTS, KokoroTTS, PiperTTS, SayTTS

    if c.kind == "kokoro":
        spec = _spec(manifest, c.model)
        return KokoroTTS(
            mm.path_for(spec, "kokoro-v1.0.int8.onnx", root),
            mm.path_for(spec, "voices-v1.0.bin", root),
            threads=tts_threads(),
        )
    if c.kind == "kokoro-cuda":
        spec = _spec(manifest, c.model)
        voices = mm.path_for(_spec(manifest, "kokoro-int8"), "voices-v1.0.bin", root)
        return KokoroTTS(
            mm.path_for(spec, "kokoro-v1.0.fp16-gpu.onnx", root),
            voices,
            providers=CUDA_PROVIDERS,
            threads=tts_threads(
                4
            ),  # the CPU part of the GPU model scales with threads: 257 ms at 2, 193 ms at 4
            require_provider="CUDAExecutionProvider",
            cpu_model_path=mm.path_for(_spec(manifest, "kokoro-int8"), "kokoro-v1.0.int8.onnx", root),
            cpu_threads=tts_threads(),
        )
    if c.kind == "piper":
        spec = _spec(manifest, c.model)
        return PiperTTS(mm.path_for(spec, "en_US-lessac-medium.onnx", root), threads=tts_threads())
    if c.kind == "espeak":
        return EspeakTTS()
    if c.kind == "say":
        return SayTTS()
    raise mm.ModelError(f"unknown TTS engine {c.kind!r}")


def load_chain(
    chain: list[EngineChoice],
    build: Callable[[EngineChoice], Any],
    probe: Callable[[Any], object] | None = None,
) -> tuple[Any, EngineChoice | None, list[str]]:
    """Build and load (`.load()`) the first engine that works. Returns (engine, choice, failures)."""
    failures: list[str] = []
    for c in chain:
        try:
            eng = build(c)
            eng.load()
            if probe is not None:
                probe(
                    eng
                )  # a first real call: CUDA libraries are only resolved here, so failures fall to the next engine
            return eng, c, failures
        except Exception as e:
            failures.append(f"{c.label}: {type(e).__name__}: {str(e)[:200]}")
    return None, None, failures


def load_stt(
    chain: list[EngineChoice], manifest: dict[str, mm.ModelSpec]
) -> tuple[Any, EngineChoice | None, list[str]]:
    """The first recogniser that really transcribes. Every caller loads it here: CTranslate2 loads a model on
    the GPU without its CUDA libraries and fails at the first call, so one second of silence is read before it is chosen."""
    import numpy as np

    eng, choice, failures = load_chain(
        chain,
        lambda c: build_stt(c, manifest),
        probe=lambda e: e.transcribe(np.zeros(16000, dtype=np.float32)),
    )
    if hasattr(eng, "cpu_retry"):
        eng.cpu_retry = True  # only now: a GPU that fails the probe must fall to the next engine of the chain
    return eng, choice, failures


def load_vad(manifest: dict[str, mm.ModelSpec], root: Path | None = None) -> VAD:
    from personal_assistant.voice.vad import SileroVAD

    return SileroVAD(mm.path_for(_spec(manifest, "silero-vad"), "silero_vad.onnx", root))


def is_linux() -> bool:
    return sys.platform == "linux"
