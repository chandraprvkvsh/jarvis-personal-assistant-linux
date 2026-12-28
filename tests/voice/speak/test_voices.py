from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest

from personal_assistant.voice import bench
from personal_assistant.voice import models as mm
from personal_assistant.voice import select as sel
from personal_assistant.voice.speak import voices
from personal_assistant.voice.tts import KokoroTTS, kokoro_lang


@pytest.mark.parametrize(
    ("voice", "lang"),
    [("af_heart", "en-us"), ("am_adam", "en-us"), ("bf_emma", "en-gb"), ("bm_george", "en-gb"),
     ("hf_alpha", "hi"), ("hm_omega", "hi"), ("zz_unknown", "en-us")],
)  # fmt: skip
def test_kokoro_lang_from_prefix(voice: str, lang: str) -> None:
    assert kokoro_lang(voice) == lang


def test_synthesize_passes_lang_to_kokoro() -> None:
    tts = KokoroTTS("m", "v")
    fake = MagicMock()
    fake.create.return_value = (np.zeros(10, dtype=np.float32), 24000)
    tts._k = fake
    tts.synthesize("hi", voice="bf_emma")
    assert fake.create.call_args.kwargs["lang"] == "en-gb"
    tts.synthesize("hi", voice="af_bella", speed=1.1)
    assert fake.create.call_args.kwargs["lang"] == "en-us"
    with pytest.raises(ValueError):
        tts.synthesize("hi", voice="../x")


def test_female_allowlist_and_phrases() -> None:
    assert voices.FEMALE_VOICES == ("af_heart", "af_bella", "bf_emma", "af_sarah", "af_kore")
    assert voices.voice_from_phrase("use the Emma voice") == "bf_emma"
    assert voices.voice_from_phrase("Switch voice to Bella.") == "af_bella"
    assert voices.voice_from_phrase("please use the kore voice") == "af_kore"
    assert voices.voice_from_phrase("use the Adam voice") is None
    assert voices.voice_from_phrase("what voice is this") is None


def test_bench_reads_configured_voice(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    class T:
        name = "fake"
        output_format = MagicMock(sample_rate=24000)

        def synthesize(self, s: str, *, voice: str, speed: float = 1.0) -> Any:
            seen.append(voice)
            return np.zeros(2400, dtype=np.float32)

    monkeypatch.setattr(bench, "configured_voice", lambda: "bf_emma")
    monkeypatch.setattr(sel, "detect_hardware", lambda: MagicMock())
    monkeypatch.setattr(sel, "plan_engines", lambda hw, s: MagicMock(notes=[], stt=[], tts=[]))
    monkeypatch.setattr(mm, "load_manifest", lambda: {})
    monkeypatch.setattr(sel, "load_chain", lambda chain, build: (T(), MagicMock(), []))
    monkeypatch.setattr(bench, "_pick_stt", lambda plan, device: [])
    assert bench.run(mic=False, bench_mode=False, device="cpu", text="Hello there.") == 0
    assert seen and set(seen) == {"bf_emma"}


def test_wer_round_trip_uses_the_requested_voice(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    class T:
        output_format = MagicMock(sample_rate=24000)

        def synthesize(self, s: str, *, voice: str, speed: float = 1.0) -> Any:
            seen.append(voice)
            return np.zeros(2400, dtype=np.float32)

    stt = MagicMock()
    stt.transcribe.return_value = MagicMock(text="")
    monkeypatch.setattr(bench, "configured_voice", lambda: "bf_emma")
    bench.run_wer(T(), stt)
    assert seen and set(seen) == {"bf_emma"}  # the configured voice, not a hardcoded af_heart
    seen.clear()
    bench.run_wer(T(), stt, voice="am_adam")
    assert set(seen) == {"am_adam"}
