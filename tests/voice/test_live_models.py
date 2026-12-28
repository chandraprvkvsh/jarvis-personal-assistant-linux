"""Live checks that run only when the models are already cached (`pa models fetch`); skipped in CI."""

from __future__ import annotations

import numpy as np
import pytest

from personal_assistant.voice import models as mm
from personal_assistant.voice.audio import resample

man = mm.load_manifest()


def _cached(name: str) -> bool:
    try:
        return mm.verify(man[name]).status == "verified"
    except Exception:
        return False


@pytest.mark.skipif(not _cached("silero-vad"), reason="silero-vad not cached")
def test_silero_vad_separates_speech_from_silence() -> None:
    pytest.importorskip("onnxruntime")
    from personal_assistant.voice.vad import SileroVAD

    vad = SileroVAD(mm.path_for(man["silero-vad"], "silero_vad.onnx"))
    quiet = [vad.prob(np.zeros(512, dtype=np.float32)) for _ in range(20)]
    assert max(quiet) < 0.2
    if not _cached("kokoro-int8"):
        return
    pytest.importorskip("kokoro_onnx")
    from personal_assistant.voice.tts import KokoroTTS

    spec = man["kokoro-int8"]
    tts = KokoroTTS(
        mm.path_for(spec, "kokoro-v1.0.int8.onnx"), mm.path_for(spec, "voices-v1.0.bin"), threads=2
    )
    speech = resample(tts.synthesize("Hello there, this is a test.", voice="af_heart"), 24000, 16000)
    vad.reset()
    probs = [vad.prob(speech[i : i + 512]) for i in range(0, len(speech) - 512, 512)]
    assert max(probs) > 0.8 and sum(p > 0.5 for p in probs) > 10
