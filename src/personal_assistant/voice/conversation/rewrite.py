"""Spoken-style rewriter: rules first, no model. Works on the segmenter's finished sentences (markdown and code are
already stripped there) and makes them sound like speech:

- IDs are never read out: UUIDs, long hex/hash ids, "#1234", "(id: abc123)", "task_8f3a2b", citation markers "[1]".
- URLs are never read out; a sentence that only pointed at a link becomes nothing (the screen has it).
- A "Sources:" / "Source:" / "via" line is held back and said LAST as "Sources: <names>." (URLs reduced to site names).
- Long sentences are split at a semicolon, a dash or ", and" / ", but" so each spoken sentence stays short.

`SpokenStyle` is the streaming form (feed sentences, then finish); `spoken_style(text)` the one-shot form for tests.
"""

from __future__ import annotations

import re

from personal_assistant.voice.segmenter import SentenceSegmenter

LONG_WORDS = 18  # sentences longer than this are split when a natural break exists
_UUID = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_HEX = re.compile(r"\b(?=[0-9a-fA-F]*\d)(?=[0-9a-fA-F]*[a-fA-F])[0-9a-fA-F]{7,}\b")
_PREFIXED = re.compile(r"\b[a-z]{2,12}_(?=[0-9a-z]*\d)[0-9a-z]{5,}\b")
# (?<!\s)\s*+ : a leading space run is tried once, from its start (linear on long runs; tests/redos)
_ID_PAREN = re.compile(r"(?<!\s)\s*+[(\[]\s*(?:id|ID|Id|ref|task|row)\s*[:#=]?\s*[\w-]+\s*[)\]]")
_ID_WORD = re.compile(r"(?<!\s)\s*+\b(?:id|ID|Id)\s*(?::|#|=)\s*[\w-]+")
_HASH_NUM = re.compile(r"(?<!\s)\s*+(?<![\w&])#\d{2,}\b")
_CITE = re.compile(r"(?<!\s)\s*+(?:\[\d{1,3}\]|【\d{1,3}[^】]{0,20}】|\[\^\d{1,3}\])")
_URL = re.compile(r"(?:https?://|www\.)\S+")
_LINK_ONLY = re.compile(
    r"^(?:(?:see|read|more|details|open|check|visit|source|link|here)\b[\w\s:,-]{0,30})?(?:link|here)?[.:!]?$",
    re.IGNORECASE,
)
LINK_LINE = "The link is on screen."
_SOURCES = re.compile(
    r"^\s*(?:sources?|references?|via|citations?)\s*[:\-–]\s*(.+?)\s*\.?\s*$", re.IGNORECASE
)
_EMPTY_PARENS = re.compile(r"\(\s*[,;:]?\s*\)|\[\s*\]")
_SPACE_PUNCT = re.compile(r"(?<!\s)\s++([,.;:!?])")
_DOUBLE_PUNCT = re.compile(r"([,;:])\s*([,;:.!?])")
_SPLIT_AT = re.compile(
    r"(?<!\s)\s*+;\s+|(?<!\s)\s++[—–]\s+|(?<!\s)\s++-\s+|,\s+(?=(?:and|but|so|then|which)\s)"
)


def _site(name: str) -> str:
    """'https://www.livemint.com/x/y' -> 'livemint'; plain names stay."""
    n = name.strip().strip("<>()[]\"'")
    m = re.match(r"^(?:https?://)?(?:www\.)?([a-z0-9-]+)(?:\.[a-z0-9-]+)+(?:/\S*)?$", n, re.IGNORECASE)
    if m and ("." in n):
        return m.group(1)
    return n


def source_names(raw: str) -> list[str]:
    parts = re.split(r"(?<!\s)\s*+(?:,|;|·|\band\b|\|)\s*", raw)
    out: list[str] = []
    for p in parts:
        p = _CITE.sub("", p).strip(" .")
        p = re.sub(r"^\d{1,3}[.)]\s*", "", p)
        p = re.sub(r"(?<!\s)\s*+[(\[]?\blink\b[)\]]?\s*", " ", p, flags=re.IGNORECASE).strip(
            " .:-"
        )  # the segmenter's url stand-in
        if not p:
            continue
        name = _site(p)
        if name and name.lower() not in (o.lower() for o in out):
            out.append(name)
    return out[:4]


def _join(names: list[str]) -> str:
    # a plain comma list: the speech normaliser reads a "Sources:" line token by token, so "a and b" would
    # come out as "a, and, b"
    return ", ".join(names)


def clean_sentence(s: str, *, close: bool = True) -> str:
    """`close=False` keeps an unpunctuated chunk open (the streaming first chunk "First point is" must not become a
    sentence with a full stop)."""
    t = _UUID.sub("", s)
    t = _ID_PAREN.sub("", t)
    t = _ID_WORD.sub("", t)
    t = _CITE.sub("", t)
    t = _URL.sub("", t)
    t = _PREFIXED.sub("", t)
    t = _HEX.sub("", t)
    t = _HASH_NUM.sub("", t)
    t = _EMPTY_PARENS.sub("", t)
    t = re.sub(r"\s{2,}", " ", t)
    t = _SPACE_PUNCT.sub(r"\1", t)
    t = _DOUBLE_PUNCT.sub(r"\2", t)
    t = t.strip(" ,;:-")
    if not any(c.isalnum() for c in t):
        return ""
    # an open first chunk ("Here is a", "See the") is the start of a sentence, not one that only points at a link
    if (
        close
        and _LINK_ONLY.match(t)
        or close
        and _LINK_ONLY.match(re.sub(r"\b(?:for details|for more)\b", "", t).strip())
    ):
        return LINK_LINE if re.search(r"\b(?:link|here)\b", s, re.IGNORECASE) or _URL.search(s) else ""
    if t and t[-1] not in ".!?" and (close or s.rstrip()[-1:] in ".!?"):
        t += "."
    return t


def split_long(s: str, limit: int = LONG_WORDS) -> list[str]:
    if len(s.split()) <= limit:
        return [s]
    parts = [p for p in _SPLIT_AT.split(s) if p and p.strip()]
    if len(parts) < 2:
        return [s]
    out: list[str] = []
    for p in parts:
        p = p.strip(" ,")
        if out and len(p.split()) < 4:
            out[-1] = out[-1].rstrip(".!?") + ", " + p  # a tiny tail stays with the sentence before it
            continue
        p = p[0].upper() + p[1:]
        out.append(p if p[-1] in ".!?" else p + ".")
    for i, p in enumerate(out):
        if p[-1] not in ".!?":
            out[i] = p + "."
    return out


class SpokenStyle:
    """Streaming spoken-style filter over finished sentences."""

    def __init__(self, *, first_chunk: bool = False) -> None:
        self.sources: list[str] = []
        self._open_first = first_chunk  # the segmenter's early first chunk may stop mid-sentence

    def feed(self, sentence: str) -> list[str]:
        close = not self._open_first
        self._open_first = False
        m = _SOURCES.match(sentence)
        if m:
            for n in source_names(m.group(1)):
                if n.lower() not in (x.lower() for x in self.sources):
                    self.sources.append(n)
            return []
        t = clean_sentence(sentence, close=close)
        return split_long(t) if t else []

    def finish(self, raw: str | None = None) -> list[str]:
        """`raw`: the whole answer as written, when known: its "Sources:" urls give site names the segmenter lost."""
        if raw and self.sources:
            full = sources_from_raw(raw)
            if full:
                self.sources = full
        if not self.sources:
            return []
        word = "Source" if len(self.sources) == 1 else "Sources"
        line = f"{word}: {_join(self.sources[:4])}."
        self.sources = []
        return [line]


def sources_from_raw(raw: str) -> list[str]:
    names: list[str] = []
    for line in _URL_TO_SITE(raw).split("\n"):
        m = _SOURCES.match(line)
        if m:
            names.extend(n for n in source_names(m.group(1)) if n.lower() not in (x.lower() for x in names))
    return names[:4]


def spoken_style(text: str) -> list[str]:
    """One-shot: the sentences that would be spoken for a complete answer (before the short-answer budget)."""
    seg = SentenceSegmenter()
    style = SpokenStyle()
    out: list[str] = []
    for s in [*seg.feed(_URL_TO_SITE(text) + "\n"), *seg.flush()]:
        out.extend(style.feed(s))
    out.extend(style.finish())
    return out


def _URL_TO_SITE(text: str) -> str:  # noqa: N802 - keeps the "Sources:" urls readable through the segmenter's url stripping
    lines = []
    for line in text.split("\n"):
        m = _SOURCES.match(re.sub(r"^\s*(?:[-*+]\s+|#+\s+|\*\*)", "", line).replace("**", ""))
        if m:
            lines.append(f"Sources: {', '.join(source_names(m.group(1)))}.")
            continue
        m2 = _INLINE_SOURCES.search(line)  # "... 12 days [1]. Sources: a.com, https://b.com/x" on one line
        lines.append(
            f"{line[: m2.start()]}\nSources: {', '.join(source_names(m2.group(1)))}." if m2 else line
        )
    return "\n".join(lines)


_INLINE_SOURCES = re.compile(r"(?<=[.!?\]])\s+(?:sources?|references?)\s*:\s*(.+?)\s*$", re.IGNORECASE)
