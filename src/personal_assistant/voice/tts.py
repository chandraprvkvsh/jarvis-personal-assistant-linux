"""Text-to-speech engines: Kokoro (kokoro-onnx), espeak-ng (only with PA_VOICE_ALLOW_ESPEAK=1), `say` (macOS fallback).

External programs run as fixed argument lists, never through a shell.
"""

from __future__ import annotations

import io
import logging
import shutil
import subprocess
import tempfile
import threading
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from personal_assistant.contracts.voice import AudioFormat

_SAFE_VOICE = set("abcdefghijklmnopqrstuvwxyz_0123456789")


_LANG_BY_PREFIX = {"af": "en-us", "am": "en-us", "bf": "en-gb", "bm": "en-gb", "hf": "hi", "hm": "hi"}


def kokoro_lang(voice: str) -> str:
    """Kokoro `lang` for a voice name: af_/am_ en-us, bf_/bm_ en-gb, hf_/hm_ hi (default en-us)."""
    return _LANG_BY_PREFIX.get(voice[:2], "en-us")


_BACKENDS: dict[str, Any] = {}  # language -> phonemizer's espeak backend, one per process
_BACKEND_LOCK = threading.Lock()


def _backend(lang: str) -> Any:
    if lang not in _BACKENDS:
        from phonemizer.backend import EspeakBackend  # type: ignore[import-not-found,import-untyped,unused-ignore]

        _BACKENDS[lang] = EspeakBackend(lang, preserve_punctuation=True, with_stress=True)
    return _BACKENDS[lang]


def reuse_phonemiser(k: Any) -> None:
    """kokoro-onnx asks for a new espeak backend per sentence, and each one copies the 650 KB library into a temp folder of
    its own and loads it again: 1.6 GB of copies had piled up in /tmp, until its quota was used up and
    Jarvis could not speak. The same phonemes come from one backend, kept."""
    tok: Any = getattr(k, "tokenizer", None)
    if not hasattr(tok, "vocab"):
        return

    def phonemize(text: str, lang: str = "en-us", norm: bool = True) -> str:
        lines = [x.strip() for x in text.splitlines() if x.strip()]
        with _BACKEND_LOCK:
            got = _backend(lang).phonemize(lines) if lines else []
        return "".join(c for c in "".join(got) if c in tok.vocab).strip()

    tok.phonemize = phonemize


class KokoroTTS:
    output_format = AudioFormat(sample_rate=24000)

    def __init__(
        self,
        model_path: Path | str,
        voices_path: Path | str,
        *,
        providers: list[str | tuple[str, dict[str, str]]] | None = None,
        threads: int = 2,
        require_provider: str | None = None,
        cpu_model_path: Path | str | None = None,
        cpu_threads: int = 2,
    ) -> None:
        # the int8 file this engine moves to when a GPU call fails (None: the error is raised)
        self.cpu_model_path, self.cpu_threads = cpu_model_path, cpu_threads
        self.gpu_failed = (
            False  # a GPU call failed and this engine moved to the CPU (voice/runtime.py reloads then)
        )
        self._load_lock = threading.RLock()
        self.model_path, self.voices_path = str(model_path), str(voices_path)
        self.providers = providers or ["CPUExecutionProvider"]
        self.threads = threads
        self.require_provider = require_provider
        self.name = "kokoro-onnx:" + (
            "cuda"
            if any((p[0] if isinstance(p, tuple) else p) == "CUDAExecutionProvider" for p in self.providers)
            else "cpu"
        )
        self._k: Any = None

    def load(self) -> None:
        with self._load_lock:
            self._load()

    def _load(self) -> None:
        if self._k is not None:
            return
        import onnxruntime as ort  # type: ignore[import-not-found,import-untyped,unused-ignore]
        from kokoro_onnx import Kokoro

        if self.name.endswith("cuda") and not self.gpu_failed and hasattr(ort, "preload_dlls"):
            ort.preload_dlls()  # find the CUDA libraries of the nvidia-* wheels without LD_LIBRARY_PATH
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(self.model_path, sess_options=opts, providers=self.providers)
        if self.require_provider and self.require_provider not in sess.get_providers():
            # ONNX Runtime silently falls back to the CPU; refuse so the chain moves on to the int8 CPU model
            raise RuntimeError(f"{self.require_provider} could not be loaded (CUDA libraries missing?)")
        k = Kokoro.from_session(sess, self.voices_path)
        reuse_phonemiser(k)
        self._k = k

    def _to_cpu(self, e: Exception) -> bool:
        """After a GPU error: use the CPU model from now on. False when the error is not the GPU's or there is no CPU
        file. `name` stays, so the phrases already synthesised are still found (session cache key)."""
        from personal_assistant.voice.cuda import is_gpu_error

        if self.cpu_model_path is None or not is_gpu_error(e):
            return False
        with self._load_lock:
            if not self.gpu_failed:  # another thread may have moved it already
                logging.getLogger("pa.voice").warning(
                    "GPU voice failed (%s); using the CPU voice", type(e).__name__
                )
                self.model_path, self.threads = str(self.cpu_model_path), self.cpu_threads
                self.providers, self.require_provider = ["CPUExecutionProvider"], None
                self.gpu_failed, self._k = True, None
        return True

    def _run(self, call: Callable[[Any], tuple[Any, int]]) -> np.ndarray:
        """`call` with the loaded model, and once more on the CPU when the GPU fails."""
        failed_before = self.gpu_failed
        try:
            samples, sr = call(self._model())
        except Exception as e:
            if failed_before or not self._to_cpu(e):
                raise
            samples, sr = call(self._model())
        if sr != 24000:
            raise RuntimeError(f"unexpected Kokoro sample rate {sr}")
        return np.asarray(samples, dtype=np.float32)

    def _model(self) -> Any:
        with self._load_lock:
            self.load()
            return self._k

    def synthesize(self, sentence: str, *, voice: str, speed: float = 1.0) -> np.ndarray:
        if not voice or not set(voice) <= _SAFE_VOICE:
            raise ValueError("invalid voice name")
        from personal_assistant.voice.speak.normalise import speakable

        sentence = speakable(sentence)  # no digits or currency signs ever reach the phonemiser
        return self._run(
            lambda k: k.create(sentence, voice=voice, speed=float(speed), lang=kokoro_lang(voice))
        )

    def synthesize_mix(
        self, sentence: str, *, mix: list[tuple[str, float]], speed: float = 1.0
    ) -> np.ndarray:
        """A blend of allowed voices for slight warmth (voice/conversation/prosody.py validates the mix)."""
        from personal_assistant.voice.conversation.prosody import mixed_style

        lang = kokoro_lang(mix[0][0])
        return self._run(
            lambda k: k.create(sentence, voice=mixed_style(k, mix), speed=float(speed), lang=lang)
        )


def _wav_to_float(data: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(data), "rb") as w:
        sr, n, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width != 2:
        raise RuntimeError("expected 16-bit WAV")
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    mono: np.ndarray = x.reshape(-1, n).mean(axis=1) if n > 1 else x
    return mono, sr


def _resample(x: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst or x.size == 0:
        return x.astype(np.float32)
    n = int(round(x.size * dst / src))
    y: np.ndarray = np.interp(np.linspace(0, x.size - 1, n), np.arange(x.size), x).astype(np.float32)
    return y


class EspeakTTS:
    name = "espeak-ng"
    output_format = AudioFormat(sample_rate=24000)

    def __init__(self, binary: str | None = None) -> None:
        self.binary = binary or ""

    def load(self) -> None:
        """The mechanical fallback voice: refused unless the user set PA_VOICE_ALLOW_ESPEAK=1."""
        from personal_assistant.voice.native.phrases import espeak_allowed

        if not espeak_allowed():
            raise RuntimeError("espeak is off (set PA_VOICE_ALLOW_ESPEAK=1 to allow the fallback voice)")
        if not self.binary:
            self.binary = shutil.which("espeak-ng") or shutil.which("espeak") or ""
        if not self.binary:
            raise RuntimeError("espeak-ng is not installed")

    def synthesize(self, sentence: str, *, voice: str, speed: float = 1.0) -> np.ndarray:
        from personal_assistant.voice.native.phrases import espeak_allowed

        if not espeak_allowed():
            raise RuntimeError("espeak is off (set PA_VOICE_ALLOW_ESPEAK=1 to allow the fallback voice)")
        self.load()
        wpm = str(int(175 * max(0.5, min(speed, 2.0))))
        # "--" ends options so a sentence starting with "-" is never read as a flag; no shell.
        cp = subprocess.run(  # noqa: S603
            [self.binary, "-v", "en-us", "-s", wpm, "--stdout", "--", sentence],
            capture_output=True,
            timeout=30,
            check=True,
        )
        x, sr = _wav_to_float(cp.stdout)
        return _resample(x, sr, 24000)


class SayTTS:
    """macOS `say`, as the last fallback. Writes a private temp WAV (16-bit PCM)."""

    name = "macos-say"
    output_format = AudioFormat(sample_rate=24000)

    def load(self) -> None:
        if not shutil.which("say"):
            raise RuntimeError("`say` is not available")

    def synthesize(self, sentence: str, *, voice: str, speed: float = 1.0) -> np.ndarray:
        self.load()
        with tempfile.TemporaryDirectory(prefix="pa-say-") as d:
            out = Path(d) / "s.wav"
            subprocess.run(  # noqa: S603
                ["say", "-r", str(int(175 * max(0.5, min(speed, 2.0)))), "-o", str(out),
                 "--data-format=LEI16@24000", "--", sentence],
                capture_output=True, timeout=30, check=True,
            )  # fmt: skip
            x, sr = _wav_to_float(out.read_bytes())
        return _resample(x, sr, 24000)


def find_piper() -> str:
    """Path of the external `piper` program: PA_PIPER_BIN, then PATH, then the installer's private venv."""
    import os

    from personal_assistant import paths

    env = os.environ.get("PA_PIPER_BIN", "")
    if env and Path(env).is_file():
        return env
    found = shutil.which("piper")
    if found:
        return found
    cand = paths.data_dir() / "piper-venv" / "bin" / "piper"
    return str(cand) if cand.is_file() else ""


class PiperTTS:
    """Piper as a SEPARATE PROCESS (one `piper --output-raw` call per sentence). Piper is GPL-3.0, so it is never
    imported or bundled: the user installs it themselves (`install.sh --piper`), and only its stdout is used."""

    output_format = AudioFormat(sample_rate=24000)

    def __init__(self, model_path: Path | str, binary: str | None = None, threads: int = 2) -> None:
        import json

        self.model_path = str(model_path)
        self.binary = binary or find_piper()
        self.threads = threads
        cfg = Path(self.model_path + ".json")
        self.sample_rate = int(json.loads(cfg.read_text())["audio"]["sample_rate"])
        self.name = "piper:" + Path(self.model_path).stem

    def load(self) -> None:
        if not self.binary or not Path(self.binary).is_file():
            raise RuntimeError("piper is not installed (see `install.sh --piper`)")

    def synthesize(self, sentence: str, *, voice: str, speed: float = 1.0) -> np.ndarray:
        import os

        self.load()
        from personal_assistant.voice.speak.normalise import speakable

        text = " ".join(speakable(sentence).split())
        if not text:
            return np.zeros(0, dtype=np.float32)
        env = {**os.environ, "OMP_NUM_THREADS": str(self.threads), "HF_HUB_DISABLE_TELEMETRY": "1"}
        cp = subprocess.run(  # noqa: S603  fixed argv, text on stdin, no shell
            [self.binary, "-m", self.model_path, "--length-scale", f"{1.0 / max(0.5, min(speed, 2.0)):.3f}",
             "--output-raw"],
            input=text.encode(), capture_output=True, timeout=30, check=True, env=env,
        )  # fmt: skip
        pcm = np.frombuffer(cp.stdout[: len(cp.stdout) // 2 * 2], dtype="<i2").astype(np.float32) / 32768.0
        return _resample(pcm, self.sample_rate, 24000)
