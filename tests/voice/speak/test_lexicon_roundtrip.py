"""Round trip each lexicon entry through Kokoro (TTS) and faster-whisper (STT). Skipped when the models are
not cached (`pa models fetch`) or the engines are not installed. Run on CPU, one sentence at a time."""

from __future__ import annotations

import re

import pytest

from personal_assistant.voice import models as mm
from personal_assistant.voice.audio import resample
from personal_assistant.voice.speak.normalise import load_lexicon, normalise_for_speech
from personal_assistant.voice.stt import FasterWhisperSTT
from personal_assistant.voice.tts import KokoroTTS

man = mm.load_manifest()


def _cached(name: str) -> bool:
    try:
        return mm.verify(man[name]).status == "verified"
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not (_cached("kokoro-int8") and _cached("whisper-base-en")), reason="Kokoro or whisper-base-en not cached"
)

LEX = load_lexicon()
CASES = [(k, v) for k, v in LEX["entries"].items()] + [(w, w) for w in LEX["plain"]]


@pytest.fixture(scope="module")
def engines() -> tuple[KokoroTTS, FasterWhisperSTT]:
    pytest.importorskip("kokoro_onnx")
    pytest.importorskip("faster_whisper")
    spec = man["kokoro-int8"]
    tts = KokoroTTS(
        mm.path_for(spec, "kokoro-v1.0.int8.onnx"), mm.path_for(spec, "voices-v1.0.bin"), threads=2
    )
    stt = FasterWhisperSTT(mm.path_for(man["whisper-base-en"]), device="cpu", cpu_threads=2)
    return tts, stt


def _squash(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


@pytest.mark.parametrize(("key", "spoken"), CASES, ids=[c[0] for c in CASES])
def test_entry_round_trips(engines: tuple[KokoroTTS, FasterWhisperSTT], key: str, spoken: str) -> None:
    tts, stt = engines
    sentence = normalise_for_speech(f"The {key} update is ready.", today=None)
    assert spoken.lower() in sentence.lower()
    audio = resample(tts.synthesize(sentence, voice="af_heart"), 24000, 16000)
    heard = _squash(stt.transcribe(audio).text)
    accept = [_squash(a) for a in LEX["accept"].get(key, [])] + [_squash(key)]
    assert any(a in heard for a in accept), f"{key!r}: spoke {sentence!r}, heard {heard!r}"
