"""Sentence segmenter for streamed text before TTS.

Splits at [.!?] followed by whitespace, at line ends, and after 120 characters at a comma. Markdown
is stripped and fenced code blocks are not spoken (replaced once per block by "code shown on
screen").
"""

from __future__ import annotations

import re

from personal_assistant import sentences

CODE_NOTE = "Code shown on screen."
COMMA_SPLIT_AT = 120
HARD_SPLIT_AT = 260

_UNITS = frozenset(
    "am pm a.m. p.m. percent % rupees rupee rs dollars dollar euros pounds lakh lakhs crore crores thousand million billion "
    "hundred k m b days day hours hour minutes minute seconds weeks months years mins min hrs km kg mg ms gb mb tb".split()
)
_BOUNDARY = re.compile(r"(?<=[.!?])[\"')\]]*\s+|\n+")
# link text stops at the next bracket and the target at the next paren, so each '[' / '(' scans only to the next one
# (a run of 50k '[' was quadratic); a nested "[a [b]](u)" now keeps its outer "[a " as text, which is fine for speech
_LINK = re.compile(r"!?\[([^\[\]]*)\]\([^()]*\)")
_WORD_SPACE = re.compile(
    r"(?<!\S)\S++\s"
)  # a word and the space after it; `(?<!\S)`: one start per word, not per char
_URL = re.compile(r"https?://\S+")
_EMPHASIS = re.compile(r"(\*\*|__|\*|_|~~|`)")
_LEAD = re.compile(r"^\s*(?:#{1,6}\s+|>\s*|[-*+]\s+|\d+[.)]\s+)")
_RULE = re.compile(r"^\s*([-*_=]\s*){3,}$")


def strip_inline(text: str) -> str:
    """Remove markdown syntax from one sentence or line; keeps the words."""
    text = _LINK.sub(r"\1", text)
    text = _URL.sub("link", text)
    out = []
    for line in text.split("\n"):
        if _RULE.match(line):
            continue
        out.append(_LEAD.sub("", line))
    text = " ".join(out)
    text = _EMPHASIS.sub("", text)
    text = text.replace("|", " ")
    return re.sub(r"\s+", " ", text).strip()


def strip_markdown(text: str) -> str:
    """One-shot helper: strip a complete message (code blocks become one spoken note)."""
    seg = SentenceSegmenter()
    return " ".join(seg.feed(text) + seg.flush())


def _speakable(s: str) -> bool:
    return any(c.isalnum() for c in s)


class SentenceSegmenter:
    """Incremental: `feed(delta)` returns finished sentences, `flush()` returns the rest at end of turn."""

    def __init__(
        self, first_chunk_words: int | None = None, hold_first: re.Pattern[str] | None = None
    ) -> None:
        """`first_chunk_words`: the first chunk of a turn is cut at the first clause mark or after that many
        words, so audio starts early while the rest is still being synthesised. `hold_first`: a sentence whose
        opening matches it is never cut early (it is passed on whole), and the early cut then applies to the
        sentence after it (a source note at the head of an answer, voice/speak/plan.py NOTE_OPENER)."""
        self._hold_first = hold_first
        self._first_words = first_chunk_words
        self._first_pending = first_chunk_words is not None
        self._raw = ""  # text not yet looked at
        self._clean = ""  # text outside code fences, waiting for a boundary
        self._in_fence = False

    # -- code fences -------------------------------------------------------------------------------
    def _consume_fences(self, final: bool) -> None:
        while self._raw:
            if self._in_fence:
                i = self._raw.find("```")
                if i < 0:
                    # keep a possible partial closing fence
                    keep = 0 if final else _partial_tail(self._raw)
                    self._raw = self._raw[len(self._raw) - keep :] if keep else ""
                    return
                self._raw = self._raw[i + 3 :]
                self._in_fence = False
            else:
                i = self._raw.find("```")
                if i < 0:
                    keep = 0 if final else _partial_tail(self._raw)
                    cut = len(self._raw) - keep
                    self._clean += self._raw[:cut]
                    self._raw = self._raw[cut:]
                    return
                self._clean += self._raw[:i] + f"\n{CODE_NOTE}\n"
                self._raw = self._raw[i + 3 :]
                self._in_fence = True
        return

    # -- splitting ---------------------------------------------------------------------------------
    def _split(self, final: bool) -> list[str]:
        out: list[str] = []
        while True:
            cut = self._find_cut()
            held = self._hold_first is not None and self._hold_first.match(self._clean) is not None
            if self._first_pending and not held:
                early = self._first_cut()
                if early is not None and (cut is None or early < cut):
                    cut = early
            if cut is None:
                break
            self._first_pending = (
                self._first_pending and held
            )  # after a held note the next sentence starts early
            sentence, self._clean = self._clean[:cut], self._clean[cut:].lstrip()
            out.append(sentence)
        if final and self._clean.strip():
            out.append(self._clean)
            self._clean = ""
        cleaned = [strip_inline(s) for s in out]
        return [s for s in cleaned if _speakable(s)]

    def _first_cut(self) -> int | None:
        """Cut for the first chunk: after a clause mark within the first words, else after N words."""
        assert self._first_words is not None
        words = list(_WORD_SPACE.finditer(self._clean))
        for i, m in enumerate(words[: self._first_words]):
            tok = m.group(0).rstrip()
            if i >= 1 and tok[-1] in ",;:\u2014\u2013" and _speakable(self._clean[: m.end()]):
                return m.end()
        n = self._first_words
        while n < len(words):
            last = words[n - 1].group(0).strip()
            nxt = words[n].group(0).strip().lower().strip(".,;:!?()")
            # never split a number from its unit or meridiem ("4:30 | PM", "2 | lakh", "66 | days")
            if any(c.isdigit() for c in last) or nxt in _UNITS:
                n += 1
                continue
            return words[n - 1].end()
        return None

    def _find_cut(self) -> int | None:
        text = self._clean
        for m in _BOUNDARY.finditer(text):
            end = m.start()
            head = text[:end].rstrip()
            if not head:
                continue
            if text[m.start()] == "\n":
                return m.end()
            # abbreviations, initials and list numbers by the whole word (personal_assistant/sentences.py)
            if text[end - 1] == "." and sentences.not_an_end(text, end - 1, m.end(), final=False):
                continue
            return m.end()
        if len(text) >= COMMA_SPLIT_AT:
            i = text.rfind(", ")
            if i >= 40:
                return i + 2
        if len(text) >= HARD_SPLIT_AT:
            i = text.rfind(" ")
            if i > 0:
                return i + 1
        return None

    def feed(self, delta: str) -> list[str]:
        self._raw += delta
        self._consume_fences(final=False)
        return self._split(final=False)

    def flush(self) -> list[str]:
        self._consume_fences(final=True)
        out = self._split(final=True)
        self._raw = self._clean = ""
        self._in_fence = False
        return out


def _partial_tail(s: str) -> int:
    """Length of a trailing run of 1 or 2 backticks (could be the start of a fence)."""
    n = 0
    while n < 2 and n < len(s) and s[-1 - n] == "`":
        n += 1
    return n
