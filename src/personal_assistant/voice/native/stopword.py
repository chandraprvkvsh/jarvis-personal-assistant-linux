"""StopSpotter: hears that the user speaks while Jarvis is talking, also through open speakers.

Every microphone window goes through the echo canceller (aec.py). When what is left is speech and clearly louder than
the echo usually leaves, somebody else is talking: Jarvis turns itself down (`duck`), and the short clip goes to the
server's recogniser, which looks for the stop phrase only (voice/stop_words.py). Not a stop phrase: the voice comes back
up and nothing else happens. The clip is never a request, is not stored and never leaves this computer.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from personal_assistant.voice.native.aec import EchoCanceller
from personal_assistant.voice.native.frames import SAMPLE_RATE, WINDOW

VAD_MIN = 0.5
OVER_LEAK = 2.2  # the user's voice must be this much above what the canceller usually leaves of the echo
OVER_NOISE = 2.5
MIN_RMS = 0.0015
ONSET = 3  # near-end windows (of the last 5) that start a clip
END = 6  # quiet windows that end it (192 ms)
FIRST_CHECK = 30  # still talking after about a second: look at what there is
MAX_CLIP = 56  # 1.8 s: longer talk is not a stop phrase
PREROLL = 9
MAX_PER_MIN = 40  # clips sent for recognition


@dataclass
class Heard:
    onset: bool = False  # somebody started to talk: turn the voice down
    clip: np.ndarray | None = None  # look for the stop phrase in this
    over: bool = False  # that was it (or it is too long): turn the voice up when no clip is being looked at


class StopSpotter:
    def __init__(self, vad: Callable[[np.ndarray], float], aec: EchoCanceller | None = None,
                 clock: Callable[[], float] | None = None) -> None:  # fmt: skip
        import time

        self.aec = aec or EchoCanceller()
        self._vad = vad
        self._clock = clock or time.monotonic
        self._sent: deque[float] = deque()
        self._leak: deque[float] = deque(maxlen=90)  # leftover / echo, lately
        self._noise: deque[float] = deque(maxlen=90)
        self._reset()

    def _reset(self) -> None:
        self._pre: deque[np.ndarray] = deque(maxlen=PREROLL)
        self._near: deque[bool] = deque(maxlen=5)
        self._echo: deque[float] = deque([0.0] * 4, maxlen=4)
        self._clip: list[np.ndarray] = []
        self._quiet = 0
        self._given_up = False

    def idle(self) -> None:
        """A microphone window while Jarvis is silent: only the time line goes on."""
        if self._clip or self._pre:
            self._reset()
        self.aec.skip()

    def restart(self) -> None:
        """The microphone or the speaker stream was opened again."""
        self._reset()
        self.aec.restart()

    def _is_near(self, w: np.ndarray, out: np.ndarray, echo: np.ndarray) -> bool:
        left = float(np.sqrt(np.mean(out * out)))
        y = float(np.sqrt(np.mean(echo * echo)))
        self._echo.append(y)
        loudest = max(self._echo)  # the room rings on for a moment
        leak = float(np.median(self._leak)) if len(self._leak) >= 10 else 0.5
        noise = float(np.percentile(self._noise, 20)) if self._noise else 0.0
        if y > 1e-4:
            self._leak.append(min(left / y, 2.0))
        else:
            self._noise.append(left)
        speech = self._vad(out)
        return speech >= VAD_MIN and left > max(MIN_RMS, OVER_LEAK * leak * loudest, OVER_NOISE * noise)

    def feed(self, w: np.ndarray) -> Heard:
        out, echo = self.aec.feed(w)
        near = self._is_near(w, out, echo)
        self._near.append(near)
        h = Heard()
        if not self._clip:
            self._pre.append(out)
            if self._given_up:
                self._given_up = any(self._near)
            elif sum(self._near) >= ONSET:
                self._clip, self._quiet = list(self._pre), 0
                self._pre.clear()
                h.onset = True
            return h
        self._clip.append(out)
        self._quiet = 0 if near else self._quiet + 1
        n = len(self._clip)
        if self._quiet >= END or n >= MAX_CLIP:
            h.clip, h.over = self._take(), True
            self._given_up = n >= MAX_CLIP
            self._clip = []
            self._near.clear()
        elif n == FIRST_CHECK:
            h.clip = self._take()
        return h

    def _take(self) -> np.ndarray | None:
        now = self._clock()
        while self._sent and now - self._sent[0] > 60.0:
            self._sent.popleft()
        if len(self._sent) >= MAX_PER_MIN:
            return None
        self._sent.append(now)
        x = np.concatenate(self._clip)
        peak = float(np.max(np.abs(x))) or 1.0
        return np.asarray(x * min(20.0, 0.5 / peak), dtype=np.float32)


CLIP_MAX_SAMPLES = MAX_CLIP * WINDOW
__all__ = ["CLIP_MAX_SAMPLES", "SAMPLE_RATE", "Heard", "StopSpotter"]
