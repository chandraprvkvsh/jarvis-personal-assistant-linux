"""Voice interfaces. FROZEN. Owner: SCAFFOLD."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Literal, Protocol, runtime_checkable

import numpy as np
from pydantic import BaseModel

PCM16 = bytes  # little-endian mono


class AudioFormat(BaseModel, frozen=True):
    sample_rate: int
    channels: Literal[1] = 1


class Transcript(BaseModel):
    text: str
    confidence: float | None = None
    duration_s: float
    engine: str
    # Additive (speech-text builder): decoder confidence from faster-whisper; None when the engine has none.
    avg_logprob: float | None = None
    no_speech_prob: float | None = None
    compression_ratio: float | None = None
    # Additive (Hinglish fallback, v4a): language Whisper detected; and, when the English-only result was doubtful, the
    # multilingual fallback model's readings of the same audio: `alt_text` (language forced to English, so Hindi speech comes
    # out translated: "I don't want to live.") and `alt_native_text` (Hindi script). None otherwise. `text` is always the
    # primary engine's reading.
    language: str | None = None
    alt_text: str | None = None
    alt_native_text: str | None = None
    alt_avg_logprob: float | None = None
    # Additive: decoder tokens per written word. English reads at about 1.4; Hinglish through an English-only
    # model is spelled out in fragments (3 and more) even when the model sounds sure. None when the engine has no tokens
    # or fewer than two words were written.
    tokens_per_word: float | None = None
    # Additive: the multilingual model's reading with a Roman Hinglish prompt ("aaj mera kya plan hai"), taken
    # beside `alt_text` on a doubtful turn; None otherwise. Read by voice/hinglish_commands.py and the approval answer.
    alt_roman_text: str | None = None
    alt_roman_avg_logprob: float | None = None
    # Additive: the decoder confidence of `alt_native_text`; None when that reading was not taken.
    alt_native_avg_logprob: float | None = None
    # Additive: the first few written words with the recogniser's own probability for each (0 to 1), when the
    # caller asked for a wake-aware reading (hands-free with a wake phrase). Read by voice/native/wake.py
    # `name_word_probability`: a near name written as the wake name scores low. None when the engine has none.
    lead_words: list[tuple[str, float]] | None = None
    # Additive: the first reading was doubtful and a second reading that should check it could not be taken (model not
    # loaded, or it raised). A crisis phrase may be hidden in `text`, so the session treats it as low-confidence speech.
    second_reading_failed: bool = False


@runtime_checkable
class VAD(Protocol):
    frame_samples: int

    def reset(self) -> None: ...

    def prob(self, frame: np.ndarray) -> float: ...  # float32 [-1,1], frame_samples long, 16 kHz


@runtime_checkable
class STTEngine(Protocol):
    name: str
    input_format: AudioFormat  # 16 kHz

    def load(self) -> None: ...

    def transcribe(
        self, audio: np.ndarray, *, language: str = "en", hotwords: list[str] | None = None
    ) -> Transcript: ...


@runtime_checkable
class TTSEngine(Protocol):
    name: str
    output_format: AudioFormat  # Kokoro 24 kHz

    def load(self) -> None: ...

    def synthesize(self, sentence: str, *, voice: str, speed: float = 1.0) -> np.ndarray: ...  # float32


@runtime_checkable
class AudioSource(Protocol):  # browser WS or sounddevice
    def frames(self) -> AsyncIterator[np.ndarray]: ...


@runtime_checkable
class AudioSink(Protocol):
    async def play(self, utterance_id: int, pcm: np.ndarray, fmt: AudioFormat) -> None: ...

    async def cancel(self, utterance_id: int) -> None: ...


@runtime_checkable
class Notifier(Protocol):  # True: shown; False: not shown; None: cannot tell (never send it again)
    def notify(
        self, title: str, body: str, *, urgency: Literal["low", "normal"] = "normal"
    ) -> bool | None: ...


@runtime_checkable
class VoiceSession(Protocol):  # voice/session.py; drives VAD->STT->AssistantService->segmenter->TTS->sink
    async def run(self, source: AudioSource, sink: AudioSink, conversation_id: str) -> None: ...
