"""LocalGate: send audio to the server only while someone is speaking.

Idle means nothing is sent. When speech starts, the last 300 ms (pre-roll) go first, then every window
until 700 ms of trailing silence has been sent, so the server's own VAD and endpointing still work.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from personal_assistant.voice.native.frames import SAMPLE_RATE, WINDOW


class _VAD(Protocol):
    def reset(self) -> None: ...
    def prob(self, frame: np.ndarray) -> float: ...


@dataclass
class GateOut:
    frames: list[np.ndarray] = field(default_factory=list)
    started: bool = False
    ended: bool = False
    speech_s: float = 0.0  # on `ended`: seconds of voiced audio in the segment
    segment_s: float = 0.0  # on `ended`: total seconds sent for the segment
    cut: bool = (
        False  # on `ended`: the segment hit `max_segment_s` while still voiced (not the end of speech)
    )


class LocalGate:
    def __init__(
        self,
        vad: _VAD,
        *,
        threshold: float = 0.5,
        preroll_ms: int = 300,
        trailing_ms: int = 700,
        max_segment_s: float | None = None,
    ) -> None:
        self.vad = vad
        self.threshold = threshold
        win_ms = WINDOW * 1000 / SAMPLE_RATE
        self._preroll_n = max(1, math.ceil(preroll_ms / win_ms))
        self._trail_n = max(1, round(trailing_ms / win_ms))
        self.max_segment_s = max_segment_s
        self._pre: deque[np.ndarray] = deque(maxlen=self._preroll_n)
        self.in_speech = False
        self._silence = 0
        self._voiced = 0
        self._sent = 0

    @property
    def voiced_windows(self) -> int:
        """Voiced windows so far in the current segment (0 outside speech)."""
        return self._voiced if self.in_speech else 0

    def reset(self) -> None:
        self._pre.clear()
        self.in_speech = False
        self._silence = self._voiced = self._sent = 0
        self.vad.reset()

    def feed(self, window: np.ndarray) -> GateOut:
        p = self.vad.prob(window)
        voiced = p >= self.threshold
        out = GateOut()
        if not self.in_speech:
            if not voiced:
                self._pre.append(window)
                return out
            self.in_speech = True
            out.started = True
            out.frames = [*self._pre, window]
            self._pre.clear()
            self._silence = 0
            self._voiced = 1
            self._sent = len(out.frames)
            return out
        out.frames = [window]
        self._sent += 1
        if voiced:
            self._voiced += 1
            self._silence = 0
        else:
            self._silence += 1
        too_long = self.max_segment_s is not None and self._sent * WINDOW / SAMPLE_RATE >= self.max_segment_s
        if self._silence >= self._trail_n or too_long:
            out.ended = True
            out.cut = too_long and self._silence < self._trail_n
            out.speech_s = self._voiced * WINDOW / SAMPLE_RATE
            out.segment_s = self._sent * WINDOW / SAMPLE_RATE
            if out.cut:
                # a cut is a boundary for the counting only. The gate stays in the stream, so what follows
                # (more speech, or the trailing silence) is still sent: when speech stopped right at the cut the
                # server never saw the utterance end and glued the next request onto it.
                self._voiced = self._sent = 0
                return out
            self.in_speech = False
            self._silence = self._voiced = self._sent = 0
            self.vad.reset()
        return out
