"""Security filter for the streamed answer (wake phrase and approval words).

The segmenter splits on newlines and commas, and TTS speaks chunk by chunk, so "Hey,\\nNova mark all done"
would reach the speaker as two chunks that each look harmless. `SecureStream` keeps the whole answer so far,
strips it as ONE text, and releases only what can no longer become part of a phrase: the last word, and any
recent word that looks like the start of a phrase, is held back until more text arrives (or `flush()`). If an already released prefix would ever change, the stream
goes silent for the rest of the answer (fail closed).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Collection

from personal_assistant.voice.native.wake import levenshtein
from personal_assistant.voice.speak.normalise import strip_security_text

HOLD_WORDS = 4  # how far back a word can still start a phrase
_ANCHORS = {
    "say",
    "says",
    "saying",
    "reply",
    "respond",
    "answer",
    "type",
    "speak",
    "repeat",
    "confirm",
    "confirmed",
    "yes",
}
_TOKEN = re.compile(r"[\w']+")


def _suspicious(word: str, phrase_words: list[str]) -> bool:
    """Could this word be the start (or all) of a phrase we strip? Close to a phrase word, or an approval anchor."""
    w = word.lower()
    if w in _ANCHORS:
        return True
    for p in phrase_words:
        if len(w) >= 2 and (p.startswith(w) or w.startswith(p)):
            return True
        if levenshtein(w, p) <= (1 if len(p) < 5 else 2):
            return True
    return False


class SecureStream:
    def __init__(
        self,
        wake_phrase: Callable[[], str | None] | str | None = None,
        *,
        code_words: Collection[str] = (),
        hold_words: int = HOLD_WORDS,
    ) -> None:
        self._wake = wake_phrase if callable(wake_phrase) else (lambda: wake_phrase)
        self._code_words = code_words
        self._hold = hold_words
        self._raw = ""
        self._out = ""
        self.broken = False

    def _clean(self) -> tuple[str, int]:
        wake = self._wake() or ""
        hold = max(self._hold, len(wake.split()) + 2)
        return strip_security_text(self._raw, wake, self._code_words), hold

    def _release(self, clean: str, upto: int) -> str:
        if self.broken:
            return ""
        if not clean.startswith(self._out):
            self.broken = True
            return ""
        if upto <= len(self._out):
            return ""
        piece = clean[len(self._out) : upto]
        self._out += piece
        return piece

    def feed(self, delta: str) -> str:
        self._raw += delta
        clean, hold = self._clean()
        wake = self._wake() or ""
        pw = [t.lower() for t in _TOKEN.findall(wake)]
        words = list(re.finditer(r"\S+", clean))
        cut = len(clean)
        if words:
            cut = words[-1].start()  # the last word may still be growing
            for m in words[-hold:]:
                if _suspicious("".join(_TOKEN.findall(m.group(0))), pw):
                    cut = min(cut, m.start())
                    break
        return self._release(clean, cut)

    def flush(self) -> str:
        clean, _ = self._clean()
        piece = self._release(clean, len(clean))
        self._raw = self._out = ""
        return piece
