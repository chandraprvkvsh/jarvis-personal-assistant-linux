"""Short spoken answers: at most 3 sentences / about 60 words, whatever the model wrote.

`ShortAnswer` works on the stream of finished sentences from the segmenter (markdown is already stripped
there): it passes sentences through until the budget is spent, drops the rest, and `finish()` returns
"There's more on screen." when something was dropped. The full text is still saved and shown on screen.
"""

from __future__ import annotations

import re

from personal_assistant.voice.segmenter import SentenceSegmenter, strip_markdown

MAX_SENTENCES = 3
MAX_WORDS = 60
MORE_NOTE = "There's more on screen."
_INSTANT = re.compile(r"^\s*\(instant\)\s*", re.IGNORECASE)


def strip_instant(text: str) -> str:
    """The router prefixes its replies with '(instant) ' for the screen; it must not be spoken."""
    return _INSTANT.sub("", text, count=1)


SPOKEN_ITEMS = 3
_LIST_FROM = 5
# a read-back or a question is said as written: the user must hear all of what they are asked about
_ASKS = re.compile(r"\?|\b(?:approv\w*|confirm\w*|say yes|i'll log|i'll add|i'll set)\b", re.IGNORECASE)


def brief_lists(text: str) -> str:
    """A finished reply as it is said: "8 open tasks: a; b; c; d; ...; h." becomes "8 open tasks: a; b; c; and 5 more."
    The screen keeps every item. Lists of fewer than five, questions and approval read-backs are left as they are."""
    if text.count(";") < _LIST_FROM - 1 or _ASKS.search(text):
        return text
    out = []
    for sentence in re.split(r"(?<=[.!])(\s+)(?=[A-Z])", text):
        items = sentence.split("; ")
        if len(items) >= _LIST_FROM:
            sentence = "; ".join(items[:SPOKEN_ITEMS]) + f"; and {len(items) - SPOKEN_ITEMS} more."
        out.append(sentence)
    return "".join(out)


TOO_LONG = "It's a long answer."
UNBROKEN = 200  # a piece this long with no mark at its end was cut by the segmenter inside a sentence
FINISH_WORDS = 20  # a sentence already begun may run over the budget by this much, to its end


def _clause(sentence: str, limit: int) -> str | None:
    """The opening of a long sentence up to its last comma, semicolon or colon within `limit` words, or None: a sentence
    is never stopped in the middle (owner)."""
    cut = " ".join(sentence.split()[:limit])
    j = max(cut.rfind(","), cut.rfind(";"), cut.rfind(":"))
    return cut[:j].rstrip(" ,;:") + "." if len(cut[: max(j, 0)].split()) >= 5 else None


def is_unbroken(sentence: str) -> bool:
    s = sentence.rstrip()
    return len(s) >= UNBROKEN and not s.endswith((".", "!", "?", ",", ";", ":"))


def is_piece(sentence: str, *, first: bool = False) -> bool:
    """The segmenter cut this inside a sentence: at a comma, or (`first`) as the short first chunk that starts the audio
    early. One long sentence cut in three used up the three-sentence budget, and the answer itself was never said."""
    s = sentence.rstrip()
    return s.endswith((",", ";", ":")) or (first and not s.endswith((".", "!", "?")))


class ShortAnswer:
    def __init__(self, max_sentences: int = MAX_SENTENCES, max_words: int = MAX_WORDS) -> None:
        self.max_sentences, self.max_words = max_sentences, max_words
        self.sentences = 0
        self.words = 0
        self.trimmed = False
        self.trimmed_note = False  # something else was left for the screen: say so, but go on speaking
        self._begun = False  # the last piece said was not the end of its sentence
        self._mentions_screen = False

    def feed(self, sentence: str, *, ends: bool = True) -> str | None:
        """The sentence to speak, a shortened one, or None when the budget is spent. `ends=False`: a piece of a longer
        sentence (`is_piece`), which counts its words but not as a sentence."""
        if self.trimmed or self.sentences >= self.max_sentences:
            self.trimmed = True
            return None
        n = len(sentence.split())
        out = sentence
        if self.words + n > self.max_words or is_unbroken(sentence):
            self.trimmed = True
            if self.words == 0:  # nothing said yet: its first clause, or that it is long
                out = _clause(sentence, self.max_words) or TOO_LONG
                n = len(out.split())
            elif not (self._begun and ends and n <= FINISH_WORDS):
                return None  # a whole sentence is left out rather than stopped in the middle
        self.sentences += 1 if ends else 0
        self._begun = not ends
        self.words += n
        if "on screen" in out.lower():
            self._mentions_screen = True
        return out

    def finish(self) -> str | None:
        return MORE_NOTE if (self.trimmed or self.trimmed_note) and not self._mentions_screen else None


def shorten(text: str, max_sentences: int = MAX_SENTENCES, max_words: int = MAX_WORDS) -> tuple[str, bool]:
    """One-shot form: (spoken text, trimmed?). Markdown is stripped; 'There's more on screen.' is appended when trimmed."""
    seg = SentenceSegmenter()
    sentences = seg.feed(strip_instant(strip_markdown(text)) + " ") + seg.flush()
    sa = ShortAnswer(max_sentences, max_words)
    kept = [s for s in (sa.feed(x) for x in sentences) if s]
    note = sa.finish()
    if note:
        kept.append(note)
    return " ".join(kept), sa.trimmed
