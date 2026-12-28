"""Engine runtime for /ws/voice: builds VAD/STT/TTS once (lazily, in a thread) and makes sessions.

`app.state.voice_runtime` may hold any object with `async make_session(...)`; tests and `pa serve --fake` use
`FakeVoiceRuntime`. The real runtime follows the selection chains in voice/select.py.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import os
import threading
import time
from typing import Any

import anyio

from personal_assistant.contracts.fakes import FakeSTT, FakeTTS, FakeVAD
from personal_assistant.contracts.services import AssistantService
from personal_assistant.contracts.settings import VoiceSettings
from personal_assistant.contracts.voice import VAD, STTEngine, TTSEngine
from personal_assistant.voice import cuda, engine_note
from personal_assistant.voice import models as mm
from personal_assistant.voice import select as sel
from personal_assistant.voice.session import Emit, SessionConfig, VoiceSessionImpl


def warm_up(stt: STTEngine, tts: TTSEngine, settings: VoiceSettings) -> dict[str, int]:
    """First calls into ONNX Runtime and CTranslate2 are slow (graph optimisation, kernel and memory set-up): do them
    now, with the cached phrases (the answer-time TTS call then starts hot), instead of during the first turn."""
    import numpy as np

    from personal_assistant.voice import session as sess

    t0 = time.perf_counter()
    out: dict[str, int] = {}
    stt.transcribe(np.zeros(16000, dtype=np.float32))
    out["stt"] = round((time.perf_counter() - t0) * 1000)
    t0 = time.perf_counter()
    for phrase in (
        sess.CACHED_PHRASES
    ):  # all of them now: lazy synthesis in a session competes with the first turn for the CPU
        pcm = tts.synthesize(phrase, voice=settings.voice, speed=settings.speed)
        sess._PHRASE_CACHE[(tts.name, settings.voice, float(settings.speed), phrase)] = pcm
    tts.synthesize("Okay, I will add that.", voice=settings.voice, speed=settings.speed)
    out["tts"] = round((time.perf_counter() - t0) * 1000)
    return out


LOAD_RETRY_S = 30.0  # after no engine could be loaded: new sessions get the same answer without loading again


class VoiceUnavailable(RuntimeError):
    pass


def preload_fallback(stt: Any) -> None:
    """Load the multilingual second model in the background: it was loaded inside the first request that needed it."""
    preload = getattr(stt, "preload", None)
    if callable(preload):
        threading.Thread(target=preload, name="stt-preload", daemon=True).start()


def session_vad(vad: VAD) -> VAD:
    """Each session gets its own VAD state: the model session is shared, the stream context is not."""
    clone = getattr(vad, "clone", None)
    if callable(clone):
        return clone()  # type: ignore[no-any-return]
    return copy.copy(vad)


class FakeVoiceRuntime:
    """Fake engines: every 20 frames of speech make one utterance when used in hands-free mode."""

    def __init__(
        self, vad: VAD | None = None, stt: STTEngine | None = None, tts: TTSEngine | None = None
    ) -> None:
        self.vad: VAD = vad or FakeVAD([0.0])
        self.stt: STTEngine = stt or FakeSTT(["hello assistant"])
        self.tts: TTSEngine = tts or FakeTTS()

    async def make_session(
        self,
        assistant: AssistantService,
        settings: VoiceSettings,
        emit: Emit,
        config: SessionConfig | None = None,
    ) -> VoiceSessionImpl:
        return VoiceSessionImpl(
            vad=session_vad(self.vad),
            stt=self.stt,
            tts=self.tts,
            assistant=assistant,
            settings=settings,
            emit=emit,
            config=config,
        )


class VoiceRuntime:
    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._engines: tuple[VAD, STTEngine, TTSEngine] | None = None
        self.failures: list[str] = []
        self._load_error = ""  # why the last first load failed, kept for LOAD_RETRY_S
        self._retry_at = 0.0
        self.stt_label = ""
        self.tts_label = ""
        self._settings: VoiceSettings | None = None
        self.vram_note: str | None = None
        self.vram: Any = None
        self.vram_poll_s = 60
        try:  # coexistence: dynamic GPU memory guard (shared 4 GB card), see coexist/vram.py
            from personal_assistant.coexist.config import load_config
            from personal_assistant.coexist.vram import VramGuard

            cx = load_config()
            if cx.enabled:
                self.vram = VramGuard(min_free_mb=cx.min_free_vram_mb, release_mb=cx.release_vram_mb)
                self.vram_poll_s = cx.vram_poll_s
        except Exception:
            self.vram = None

    def _load(self, settings: VoiceSettings) -> tuple[VAD, STTEngine, TTSEngine]:
        man = mm.load_manifest()
        hw = sel.detect_hardware()
        if self.vram is not None and hw.system == "Linux" and hw.cuda_devices > 0:
            self.vram.last = None
            if self.vram.decide_load() == "cpu":
                hw.cuda_devices = 0  # not enough free GPU memory right now: this load uses the CPU
            hw.min_free_mb = self.vram.min_free_mb
            self.vram_note = self.vram.warning
            if self.vram_note:
                logging.getLogger("pa.voice").warning("%s", self.vram_note)
        plan = sel.plan_engines(hw, settings)
        if hw.system == "Linux":
            cuda.preload_cuda_libs()
        stt, sc, f1 = sel.load_stt(plan.stt, man)
        tts, tc, f2 = sel.load_chain(plan.tts, lambda c: sel.build_tts(c, man))
        self.failures = [*f1, *f2]
        if stt is not None:
            stt = sel.with_fallback(stt, sc, man)
        if stt is None or tts is None:
            if self._engines is None:  # a failed reload keeps the engines already in use
                engine_note.write_failed()
            raise VoiceUnavailable("; ".join(self.failures) or "no voice engine could be loaded")
        assert sc is not None and tc is not None
        self.stt_label, self.tts_label = sc.label, tc.label
        engine_note.write(sc.label, tc.label)
        vad = sel.load_vad(man)
        self.warm_ms = warm_up(stt, tts, settings)
        return vad, stt, tts

    @property
    def on_gpu(self) -> bool:
        return self._engines is not None and "cuda" in f"{self.stt_label} {self.tts_label}".lower()

    async def reload(self) -> None:
        """Load the engines again (the guard decides GPU or CPU) and swap them in; running sessions keep theirs."""
        if self._settings is None:
            return
        async with self._lock:
            settings = self._settings
            engines = await anyio.to_thread.run_sync(lambda: self._load(settings))
            self._engines = engines
        preload_fallback(engines[1])

    def _gpu_call_failed(self) -> bool:
        """The recogniser or the voice hit a GPU error during a call and moved itself to the CPU."""
        if self._engines is None:
            return False
        _vad, stt, tts = self._engines
        return any(getattr(e, "gpu_failed", False) is True for e in (getattr(stt, "primary", stt), tts))

    async def _first_load(self, settings: VoiceSettings) -> tuple[VAD, STTEngine, TTSEngine]:
        async with self._lock:
            if self._engines is not None:
                return self._engines
            if self._load_error and time.monotonic() < self._retry_at:
                raise VoiceUnavailable(self._load_error)
            # No re-exec here: exec in a running server would drop every connection. `pa serve` does it at start;
            # without the CUDA libraries on LD_LIBRARY_PATH the CUDA engines fail to load and the CPU ones are used.
            self._settings = settings
            try:
                engines = await anyio.to_thread.run_sync(lambda: self._load(settings))
            except Exception as e:
                self._load_error = str(e) or type(e).__name__
                self._retry_at = time.monotonic() + LOAD_RETRY_S
                logging.getLogger("pa.voice").warning("voice engines not loaded: %s", self._load_error[:500])
                raise
            self._engines, self._load_error = engines, ""
        preload_fallback(engines[1])
        return engines

    async def vram_watch(self, stop: asyncio.Event) -> None:
        """Every `vram_poll_s` seconds: drop a GPU model that would soon hit out-of-memory (reload on the CPU), and
        move back to the GPU once memory has been free for a while (hysteresis in VramGuard)."""
        guard = self.vram
        if guard is None:
            return
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(), timeout=self.vram_poll_s)
                return
            except TimeoutError:
                pass
            if self._engines is None:
                continue
            try:
                if self._gpu_call_failed():  # load the CPU chain; the guard moves back to the GPU later
                    guard.note_gpu_failure()
                    await self.reload()
                    continue
                act = await anyio.to_thread.run_sync(lambda: guard.poll(on_gpu=self.on_gpu))
                if act in ("release", "promote"):
                    await self.reload()
            except Exception as e:
                logging.getLogger("pa.voice").warning("vram guard: %s", type(e).__name__)

    async def make_session(
        self,
        assistant: AssistantService,
        settings: VoiceSettings,
        emit: Emit,
        config: SessionConfig | None = None,
    ) -> VoiceSessionImpl:
        # with engines in use, never wait for the lock: a reload holds it for seconds
        vad, stt, tts = self._engines or await self._first_load(settings)
        from personal_assistant.voice.conversation.settings import stored_conversation_settings
        from personal_assistant.voice.known_names import stored_terms as _known_terms
        from personal_assistant.voice.name_hints import stored_name_hints as _name_hints
        from personal_assistant.voice.speak.stored import (
            stored_privacy_mode,
            stored_speech_settings,
            stored_wake_phrase,
        )

        def current() -> tuple[Any, Any]:
            eng = self._engines
            return (eng[1], eng[2]) if eng is not None else (stt, tts)

        sess = VoiceSessionImpl(
            vad=session_vad(vad),
            stt=stt,
            tts=tts,
            assistant=assistant,
            settings=settings,
            emit=emit,
            config=config,
            speech=stored_speech_settings(),
            wake_lookup=stored_wake_phrase,
            privacy_lookup=stored_privacy_mode,
            name_lookup=_name_hints,
            conversation=stored_conversation_settings(),
            term_lookup=_known_terms,
        )
        sess.engine_source = current
        return sess


def runtime_for(app_state: Any) -> Any:
    rt = getattr(app_state, "voice_runtime", None)
    if rt is None:
        # `pa serve --fake` uses fake engines; PA_VOICE_REAL=1 keeps the real engines (used by the browser e2e test)
        use_fake = getattr(app_state, "fake", False) and os.environ.get("PA_VOICE_REAL") != "1"
        rt = FakeVoiceRuntime() if use_fake else VoiceRuntime()
        app_state.voice_runtime = rt
    return rt
