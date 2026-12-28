"""Echo guard: drop a transcript that is (nearly) what the assistant itself just said (plan H3-f / H5-1).

A microphone next to a speaker hears the TTS. `EchoGuard.note()` records each spoken sentence; `is_echo()` is true when a
transcript is at least `threshold` similar (difflib ratio over words, best matching window) to the text spoken in the last
`window_s` seconds. Shared by the voice session (before the planner or wake filter) and by approvals (builder P).
"""

from __future__ import annotations

import re
import time
from collections import deque
from collections.abc import Callable
from difflib import SequenceMatcher

_WORD = re.compile(r"[a-z0-9']+")


def words_of(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def similarity(transcript: str, spoken: str) -> float:
    """Best similarity (0..1) of `transcript` to any equally long window of `spoken`, order sensitive."""
    t, s = words_of(transcript), words_of(spoken)
    if not t or not s:
        return 0.0
    if len(s) <= len(t):
        return SequenceMatcher(None, t, s).ratio()
    best = 0.0
    n = len(t)
    for k in (n - 1, n, n + 1):  # tolerate one dropped or added word
        if k < 1 or k > len(s):
            continue
        for i in range(len(s) - k + 1):
            best = max(best, SequenceMatcher(None, t, s[i : i + k]).ratio())
            if best >= 0.999:
                return best
    return best


class EchoGuard:
    def __init__(
        self,
        window_s: float = 10.0,
        threshold: float = 0.7,
        min_words: int = 2,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.window_s, self.threshold, self.min_words, self._clock = window_s, threshold, min_words, clock
        self._spoken: deque[tuple[float, str]] = deque()

    def note(self, text: str) -> None:
        """Record text that is being spoken now."""
        self._spoken.append((self._clock(), text))
        self._trim()

    def _trim(self) -> None:
        now = self._clock()
        while self._spoken and now - self._spoken[0][0] > self.window_s:
            self._spoken.popleft()

    def recent_text(self) -> str:
        self._trim()
        return " ".join(t for _, t in self._spoken)

    def is_echo(self, transcript: str) -> bool:
        if len(words_of(transcript)) < self.min_words:
            return False
        recent = self.recent_text()
        return bool(recent) and similarity(transcript, recent) >= self.threshold
