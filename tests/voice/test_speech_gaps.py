"""GPU errors during a call, a second model that does not load, and engine loads that block sessions. No models."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from typing import Any

import anyio
import numpy as np
import pytest

from personal_assistant.agent.crisis import check_crisis
from personal_assistant.coexist.vram import VramGuard
from personal_assistant.contracts.fakes import FakeAudioSink, FakeSTT, FakeTTS, FakeVAD
from personal_assistant.contracts.settings import VoiceSettings
from personal_assistant.contracts.voice import Transcript
from personal_assistant.voice import runtime as rtm
from personal_assistant.voice import select as sel
from personal_assistant.voice import stt as stt_mod
from personal_assistant.voice.cuda import is_gpu_error
from personal_assistant.voice.session import VoiceSessionImpl
from personal_assistant.voice.speak.safety import is_low_confidence
from personal_assistant.voice.stt import ROMAN_PROMPT, FallbackSTT, FasterWhisperSTT, native_token_cap
from personal_assistant.voice.tts import KokoroTTS

AUDIO = np.zeros(16000, np.float32)
OOM = "CUDA failed with error out of memory"


def _tr(text: str, lp: float = -0.9) -> Transcript:
    return Transcript(text=text, duration_s=1.0, engine="x", avg_logprob=lp)


def _segment(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        text=text, avg_logprob=-0.2, no_speech_prob=0.0, compression_ratio=1.0, tokens=[1, 2]
    )


class GpuWhisper(FasterWhisperSTT):
    """The real engine with fake models: the GPU one fails with `error`, the CPU one hears "add a task"."""

    def __init__(self, error: Exception) -> None:
        super().__init__("/none/whisper-small-en/rev", device="cuda", compute_type="int8_float16")
        self.error, self.loads = error, []  # type: ignore[var-annotated]

    def _load(self) -> None:
        if self._model is not None:
            return
        self.loads.append(self.device)

        def transcribe(audio: Any, **kw: Any) -> Any:
            if self.loads[-1] == "cuda":
                raise self.error
            return iter([_segment(" add a task")]), SimpleNamespace(language="en")

        self._model = SimpleNamespace(transcribe=transcribe)


def test_a_gpu_error_is_told_from_other_errors() -> None:
    assert is_gpu_error(RuntimeError(OOM))
    assert is_gpu_error(RuntimeError("Library libcublas.so.12 is not found or cannot be loaded"))
    assert is_gpu_error(RuntimeError("BFCArena: Failed to allocate memory for requested buffer of size 1024"))
    assert not is_gpu_error(ValueError("invalid voice name"))


def test_words_said_when_the_gpu_fails_are_read_on_the_cpu() -> None:
    eng = GpuWhisper(RuntimeError(OOM))
    eng.cpu_retry = True
    assert eng.transcribe(AUDIO).text == "add a task"
    assert eng.gpu_failed and eng.device == "cpu" and eng.name.endswith(":cpu:int8")
    eng.transcribe(AUDIO)
    assert eng.loads == ["cuda", "cpu"]  # it stays there: the CPU model is loaded once


def test_other_errors_and_engines_still_being_chosen_do_not_move_to_the_cpu() -> None:
    other = GpuWhisper(ValueError("prompt too long"))
    other.cpu_retry = True
    with pytest.raises(ValueError):
        other.transcribe(AUDIO)
    choosing = GpuWhisper(RuntimeError(OOM))  # load_stt's probe: the next engine of the chain is the answer
    with pytest.raises(RuntimeError):
        choosing.transcribe(AUDIO)
    assert not other.gpu_failed and not choosing.gpu_failed


def test_load_stt_allows_the_move_only_for_the_chosen_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    broken, good = GpuWhisper(RuntimeError(OOM)), GpuWhisper(RuntimeError(OOM))
    good.device = "cpu"
    engines = iter([broken, good])
    monkeypatch.setattr(sel, "build_stt", lambda c, m: next(engines))
    chain = [
        sel.EngineChoice("faster-whisper", "whisper-small-en", "cuda", "float16"),
        sel.EngineChoice("faster-whisper", "whisper-base-en"),
    ]
    eng, choice, failures = sel.load_stt(chain, {})
    assert eng is good and choice is chain[1] and len(failures) == 1
    assert good.cpu_retry and not broken.cpu_retry


class GpuKokoro(KokoroTTS):
    def __init__(self, error: Exception, cpu_model: str | None) -> None:
        super().__init__(
            "/none/gpu.onnx", "/none/voices.bin", providers=["CUDAExecutionProvider"], threads=4,
            require_provider="CUDAExecutionProvider", cpu_model_path=cpu_model, cpu_threads=2,
        )  # fmt: skip
        self.error, self.loads = error, []  # type: ignore[var-annotated]

    def _load(self) -> None:
        if self._k is not None:
            return
        self.loads.append((self.model_path, self.threads))
        gpu = self.model_path.endswith("gpu.onnx")

        def create(text: str, **kw: Any) -> tuple[np.ndarray, int]:
            if gpu:
                raise self.error
            return np.ones(2400, np.float32), 24000

        self._k = SimpleNamespace(create=create)


def test_a_sentence_is_still_spoken_when_the_gpu_fails() -> None:
    tts = GpuKokoro(RuntimeError(OOM), "/none/int8.onnx")
    name = tts.name
    assert tts.synthesize("Okay.", voice="af_heart").size == 2400
    tts.synthesize("Okay.", voice="af_heart")
    assert tts.loads == [
        ("/none/gpu.onnx", 4),
        ("/none/int8.onnx", 2),
    ]  # the CPU thread budget, not the GPU's
    assert tts.gpu_failed and tts.name == name  # the cached phrases are stored under the name


def test_a_voice_error_that_is_not_the_gpus_is_raised() -> None:
    for tts in (
        GpuKokoro(KeyError("af_none"), "/none/int8.onnx"),
        GpuKokoro(RuntimeError(OOM), None),  # no CPU file to move to
    ):
        with pytest.raises((KeyError, RuntimeError)):
            tts.synthesize("Okay.", voice="af_heart")
        assert not tts.gpu_failed


def _primary() -> SimpleNamespace:
    return SimpleNamespace(name="p", load=lambda: None, transcribe=lambda *a, **k: _tr("garbled"))


GARBLE = "Muthe Jinan Hehe."  # "mujhe jeena nahi hai" as the English model writes it, sounding sure
HINDI_CRISIS = "मुझे जीने का मन नहीं है"
ROMAN_CRISIS = "main marna chahta hoon"


class Second:
    """A second model with a reading per language; the Roman one has the prompt. An exception is raised."""

    name, device, num_workers = "s", "cpu", 2

    def __init__(self, en: Any = "the blue chair", roman: Any = "neeli kursi", hi: Any = "नीली कुर्सी") -> None:
        self.answers = {"en": en, "roman": roman, "hi": hi}

    def load(self) -> None: ...

    def transcribe(self, audio: Any, *, language: str = "en", _prompt: str | None = None) -> Transcript:
        out = self.answers["roman" if _prompt else language]
        if isinstance(out, Exception):
            raise out
        return _tr(out, -0.4)


def _sure_garble() -> SimpleNamespace:
    return SimpleNamespace(name="p", load=lambda: None, transcribe=lambda *a, **k: _tr(GARBLE, -0.2))


def _say(stt: Any) -> tuple[list[str], list[str], list[Any]]:
    """One push-to-talk turn through the real session: (texts the agent got, sentences spoken, events)."""
    texts: list[str] = []
    said: list[str] = []
    events: list[Any] = []

    class Agent:
        async def run_turn(self, conversation_id: Any, text: str, **kw: Any) -> Any:
            texts.append(text)
            if False:
                yield None

    class Tts(FakeTTS):
        def synthesize(self, sentence: str, *, voice: str, speed: float = 1.0) -> np.ndarray:
            said.append(sentence)
            return super().synthesize(sentence, voice=voice, speed=speed)

    async def emit(ev: Any) -> None:
        events.append(ev)

    async def go() -> None:
        s = VoiceSessionImpl(
            vad=FakeVAD([0.0]), stt=stt, tts=Tts(), assistant=Agent(),  # type: ignore[arg-type]
            settings=VoiceSettings(mode="ptt", wake_phrase=None), emit=emit,
        )  # fmt: skip
        s._sink = FakeAudioSink()
        s._limiter_stt = anyio.CapacityLimiter(1)
        s._limiter_tts = anyio.CapacityLimiter(1)
        s._start_turn(AUDIO)
        await asyncio.wait_for(s._turn_task, timeout=30)  # type: ignore[arg-type]

    asyncio.run(go())
    return texts, said, events


def test_the_garble_is_confident_and_is_not_seen_by_the_crisis_checks() -> None:
    """What the tests below rely on: only a second reading shows this phrase."""
    tr = _tr(GARBLE, -0.2)
    assert stt_mod.needs_fallback(tr) and check_crisis(GARBLE) is None and not is_low_confidence(tr)


def test_a_failed_load_is_tried_again_on_the_very_next_clip(caplog: pytest.LogCaptureFixture) -> None:
    tries: list[int] = []

    def make() -> Any:
        tries.append(1)
        if len(tries) < 4:
            raise FileNotFoundError("model missing")
        return Second(hi=HINDI_CRISIS)

    f = FallbackSTT(_sure_garble(), make, roman=False)
    with caplog.at_level("WARNING", logger="pa.voice"):
        f.preload()  # a failure before the user has said anything opens no gap either
        for n in (2, 3):
            tr = f.transcribe(AUDIO)
            assert tr.second_reading_failed and tr.text == GARBLE and len(tries) == n
        assert "model missing" in f.secondary_error
        texts, _, _ = _say(f)
    assert texts == [HINDI_CRISIS]  # the crisis gate gets the phrase that only the second model heard
    assert f.secondary_error == ""
    assert sum("not loaded" in r.getMessage() for r in caplog.records) == 1


def test_a_sure_garble_gets_the_helplines_while_the_second_model_cannot_load() -> None:
    def make() -> Any:
        raise MemoryError("no memory")

    f = FallbackSTT(_sure_garble(), make)
    for _ in range(2):
        texts, said, events = _say(f)
        assert texts == []  # the model never gets the garble
        spoken = " ".join(said)
        asked_gently = any(type(e).__name__ == "Crisis" for e in events)
        assert asked_gently or "one four four one six" in spoken


def test_an_english_command_is_not_dropped_when_the_second_model_cannot_load() -> None:
    def make() -> Any:
        raise MemoryError("no memory")

    text = "add a task to call Ravi tomorrow"
    primary = SimpleNamespace(name="p", load=lambda: None, transcribe=lambda *a, **k: _tr(text, -0.9))
    texts, spoken, _ = _say(FallbackSTT(primary, make))
    assert texts == [] and any(
        "Did you say" in x and "call Ravi tomorrow" in x for x in spoken
    )  # doubtful write: asked first


def test_a_failed_hindi_reading_keeps_the_finished_ones(caplog: pytest.LogCaptureFixture) -> None:
    f = FallbackSTT(
        _sure_garble(), lambda: Second(roman=ROMAN_CRISIS, hi=RuntimeError("secret words")), roman=True
    )
    with caplog.at_level("WARNING", logger="pa.voice"):
        tr = f.transcribe(AUDIO)
    assert (tr.alt_text, tr.alt_roman_text, tr.alt_native_text) == ("the blue chair", ROMAN_CRISIS, None)
    assert tr.second_reading_failed
    assert "RuntimeError" in caplog.text and "secret words" not in caplog.text
    texts, _, _ = _say(f)
    assert texts == [ROMAN_CRISIS]


def test_a_guess_does_not_replace_the_missing_hindi_reading() -> None:
    f = FallbackSTT(
        _sure_garble(), lambda: Second(en="I want to do something", hi=RuntimeError("x")), roman=False
    )
    texts, _, _ = _say(f)
    assert texts == []


def test_a_complete_second_reading_is_not_marked_as_failed() -> None:
    assert not FallbackSTT(_sure_garble(), Second, roman=True).transcribe(AUDIO).second_reading_failed


def test_a_failed_second_reading_is_logged_without_the_words(caplog: pytest.LogCaptureFixture) -> None:
    def fail(*a: Any, **k: Any) -> Any:
        raise RuntimeError("secret words")

    f = FallbackSTT(_primary(), lambda: SimpleNamespace(name="s", load=lambda: None, transcribe=fail))
    with caplog.at_level("WARNING", logger="pa.voice"):
        tr = f.transcribe(AUDIO)
    assert tr.text == "garbled" and tr.second_reading_failed
    assert "RuntimeError" in caplog.text and "secret words" not in caplog.text


def test_preload_builds_the_second_model_once_and_never_raises() -> None:
    built: list[int] = []
    calls: list[str] = []

    def transcribe(audio: Any, *, language: str = "en") -> Transcript:
        calls.append(language)
        return _tr("hello there", -0.3)

    def make() -> Any:
        built.append(1)
        return SimpleNamespace(name="s", load=lambda: None, transcribe=transcribe)

    f = FallbackSTT(_primary(), make)
    f.preload()
    assert built == [1] and calls == ["en"] and f.secondary_name == "s"
    f.transcribe(AUDIO)
    assert built == [1]

    def broken() -> Any:
        raise RuntimeError("no memory")

    FallbackSTT(_primary(), broken).preload()


def test_the_second_models_english_and_roman_readings_have_a_token_cap() -> None:
    seen: list[dict[str, Any]] = []

    class Second:
        name, device, num_workers, takes_decode = "s", "cpu", 2, True

        def load(self) -> None: ...

        def transcribe(self, audio: Any, **kw: Any) -> Transcript:
            seen.append(kw)
            return _tr("so the train was late", -0.4)

    second = Second()
    f = FallbackSTT(_primary(), lambda: second, roman=True)
    f._ensure_secondary()
    f._english_and_roman(AUDIO, _tr("Aj Mira Kaplan Hei."))
    assert len(seen) == 2 and {k.get("_prompt") for k in seen} == {None, ROMAN_PROMPT}
    # Whisper's own temperatures are kept
    assert all(k["_decode"] == {"max_new_tokens": native_token_cap(1.0)} for k in seen)
    # long speech has no cap but the model's own: a cut would lose the end of what was said
    assert stt_mod.reading_decode(np.zeros(16000 * 10, np.float32)) == {"max_new_tokens": 298}
    for seconds in (11, 30):
        assert stt_mod.reading_decode(np.zeros(16000 * seconds, np.float32)) == {}


def _runtime() -> rtm.VoiceRuntime:
    rt = rtm.VoiceRuntime()
    rt.vram = None
    return rt


async def _emit(_msg: Any) -> None: ...


def _session(rt: rtm.VoiceRuntime) -> Any:
    return rt.make_session(SimpleNamespace(), VoiceSettings(), _emit)


def test_a_new_session_does_not_wait_for_a_reload() -> None:
    rt = _runtime()
    old = (FakeVAD([0.0]), FakeSTT(["a"]), FakeTTS())
    new = (FakeVAD([0.0]), FakeSTT(["b"]), FakeTTS())
    rt._engines, rt._settings = old, VoiceSettings()
    started, go_on = threading.Event(), threading.Event()

    def slow_load(settings: Any) -> Any:
        started.set()
        go_on.wait(10)
        return new

    rt._load = slow_load  # type: ignore[method-assign]

    async def go() -> None:
        task = asyncio.create_task(rt.reload())
        try:
            assert await asyncio.to_thread(started.wait, 5)
            sess = await asyncio.wait_for(_session(rt), timeout=5)
            assert sess.stt is old[1]
        finally:
            go_on.set()
        await task
        assert rt._engines is new

    asyncio.run(go())


def test_a_failed_load_is_not_repeated_for_every_session(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [100.0]
    monkeypatch.setattr(rtm, "time", SimpleNamespace(monotonic=lambda: now[0]))
    rt = _runtime()
    loads: list[int] = []

    def load(settings: Any) -> Any:
        loads.append(1)
        if len(loads) == 1:
            raise rtm.VoiceUnavailable("kokoro: file missing")
        return (FakeVAD([0.0]), FakeSTT(["a"]), FakeTTS())

    rt._load = load  # type: ignore[method-assign]

    async def go() -> None:
        for _ in range(3):
            with pytest.raises(rtm.VoiceUnavailable, match="file missing"):
                await _session(rt)
        assert len(loads) == 1
        now[0] += rtm.LOAD_RETRY_S + 1
        await _session(rt)
        assert len(loads) == 2 and rt._engines is not None

    asyncio.run(go())


def test_after_a_gpu_error_the_guard_loads_the_cpu_engines() -> None:
    rt = _runtime()
    rt.vram = VramGuard(
        lambda argv: (0, "100, 4096")
    )  # plenty free again: only the failed call says otherwise
    rt.vram_poll_s = 0
    rt._settings = VoiceSettings()
    failed = SimpleNamespace(primary=SimpleNamespace(gpu_failed=True))
    rt._engines = (object(), failed, object())  # type: ignore[assignment]
    where: list[str] = []

    def load(settings: Any) -> Any:
        where.append(rt.vram.decide_load())
        return (object(), object(), object())

    rt._load = load  # type: ignore[method-assign]

    async def go() -> None:
        stop = asyncio.Event()
        task = asyncio.create_task(rt.vram_watch(stop))
        for _ in range(200):
            await asyncio.sleep(0.01)
            if where:
                break
        stop.set()
        await task
        assert where[0] == "cpu"

    asyncio.run(go())
