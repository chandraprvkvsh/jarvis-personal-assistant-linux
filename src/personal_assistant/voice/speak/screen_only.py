"""What a reply holds that is for the eyes only: it stays on screen and is never read aloud.

Heard in the real session before this: table cells one by one, JSON, a Python traceback, file paths letter by letter, the
model's hidden reasoning, chat tokens, "and nbsp;", broken encodings, letters mashed together.

`ScreenOnly` works on the raw stream, BEFORE voice/speak/stream.py `SecureStream`: taking something out may join two words,
and the security filter must see the joined text. `clean_spoken` works on one finished sentence. Fixed lines (the crisis card,
helplines, an approval read-back) never pass through here.
"""

from __future__ import annotations

import html
import re

ON_SCREEN_LINE = "The answer is on screen."

_THINK_OPEN = re.compile(r"<(think|thinking|reasoning)>", re.IGNORECASE)
_THINK_CLOSE = re.compile(r"</(?:think|thinking|reasoning)>", re.IGNORECASE)
_TOKEN = re.compile(r"<\|[^|<>\n]{1,40}\|>")
_TAG = re.compile(r"</?[A-Za-z][^<>\n]{0,200}>")
_URL = re.compile(r"(?:https?://|www\.)[^\s)\]]*[^\s)\].,;:!?]")
_TAKES_LINK = re.compile(
    r"(?i)\b(?:see|at|and|or|to|from|visit|on|via|open|in)\s+$"
)  # "See the link and ..."
# the end of the text so far that may still become one of the things above: held until it is decided
_UNDECIDED = re.compile(
    r"(?:<(?:[A-Za-z/|][^<>\n]{0,200})?|&#?\w{0,8}|(?i:\b(?:h|ht|htt|https?|https?:\S{0,400}|w|ww|www|www\.\S{0,400})))$"
)

_HEADING = re.compile(r"^\s{0,3}#{1,6}\s")
_TABLE_ROW = re.compile(r"^\s*\||^\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+$")
_JSON_START = re.compile(r"^\s*(?:\{\s*(?:[\"']|$|\})|\[\s*(?:[\[{\"]|$))")
_TRACE = "Traceback (most recent call last)"
_HOLD_LINE = ("|", "{", "#")
_MAX_LINE = 4000  # a line this long is not held any more


def _undecided_line(line: str) -> bool:
    s = line.lstrip()
    if not s:
        return True
    if s[0] in _HOLD_LINE or (s[0] == "[" and _JSON_START.match(s)):
        return True
    return _TRACE.startswith(s[: len(_TRACE)]) or (s[0] in ":-" and not s.strip(":-| "))


class ScreenOnly:
    """`feed(delta)` gives the text that may be spoken, `flush()` the rest. `dropped`: something is on screen only."""

    def __init__(self) -> None:
        self.dropped = False
        self.heading = ""  # the last heading left out: said only when nothing else was
        self._raw = ""  # as the model wrote it
        self._buf = ""  # without the hidden reasoning, not passed on yet
        self._tail = ""  # the last characters passed on
        self._mid_line = False  # the start of this line was passed on already
        self._think = False
        self._depth = 0  # open brackets of a JSON block
        self._trace = False

    def feed(self, delta: str) -> str:
        self._raw += delta
        return self._run(final=False)

    def flush(self) -> str:
        return self._run(final=True)

    def _run(self, *, final: bool) -> str:
        self._buf += self._visible(final)
        self._markup(final)
        out: list[str] = []
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            out.append(self._line(line))
            self._mid_line = False
        rest = self._buf
        if final:
            out.append(self._line(rest).rstrip("\n") if rest else "")
            self._buf, self._mid_line = "", False
        elif rest and not self._depth and not self._trace:
            if self._mid_line or not _undecided_line(rest) or len(rest) >= _MAX_LINE:
                m = _UNDECIDED.search(rest, max(0, len(rest) - 420))
                cut = len(rest) if m is None else m.start()
                out.append(rest[:cut])
                self._buf = rest[cut:]
                self._mid_line = self._mid_line or bool(rest[:cut].strip())
        text = "".join(out)
        self._tail = (self._tail + text)[-12:]
        return text

    def _visible(self, final: bool) -> str:
        """The raw text without the model's hidden reasoning; the start of a possible "<think>" waits for more."""
        out: list[str] = []
        while True:
            if self._think:
                m = _THINK_CLOSE.search(self._raw)
                if m is None:
                    self.dropped = self.dropped or final  # it never came to an answer
                    self._raw = "" if final else self._raw[-12:]
                    break
                self._raw, self._think = self._raw[m.end() :], False
            m = _THINK_OPEN.search(self._raw)
            if m is not None:
                out.append(self._raw[: m.start()])
                self._raw, self._think = self._raw[m.end() :], True
                continue
            i = self._raw.rfind("<")
            if final or i < 0 or len(self._raw) - i > 12 or ">" in self._raw[i:]:
                i = len(self._raw)
            out.append(self._raw[:i])
            self._raw = self._raw[i:]
            break
        return "".join(out)

    def _markup(self, final: bool) -> None:
        """Chat tokens, tags, entities and links in the part not passed on yet."""
        self._buf = _TAG.sub("", _TOKEN.sub("", self._buf))
        if "&" in self._buf:
            self._buf = re.sub(
                r"&#?\w{1,8};", lambda e: html.unescape(e.group(0)).replace("\xa0", " "), self._buf
            )
        if "://" in self._buf or "www." in self._buf:
            before = self._tail
            self._buf = _URL.sub(
                lambda m: (
                    "the link"
                    if (final or m.end() < len(m.string))
                    and _TAKES_LINK.search(before + m.string[: m.start()])
                    else m.group(0)
                ),
                self._buf,
            )

    def _line(self, line: str) -> str:
        if self._mid_line:
            return line + "\n"
        if self._trace:
            if line.strip() and not line[0].isspace():
                self._trace = False  # "ValueError: ...", the last line of it
            return ""
        if self._depth:
            self._depth = max(0, self._depth + _brackets(line)) if line.strip() else 0
            return ""
        if line.lstrip().startswith(_TRACE):
            self._trace = self.dropped = True
            return ""
        if _JSON_START.match(line):
            self._depth, self.dropped = max(0, _brackets(line)), True
            return ""
        if _TABLE_ROW.match(line):
            self.dropped = True
            return ""
        if _HEADING.match(line):
            self.heading = line.strip("# \t")
            return "\n"
        return line + "\n"


def _brackets(line: str) -> int:
    return sum(line.count(c) for c in "{[") - sum(line.count(c) for c in "}]")


_PATH = re.compile(r"(?<![\w/.:])(?:~|\.{1,2})?(?:/[\w.\-]{1,80}){2,}/?|\b[A-Za-z]:\\\S+")
_FORMULA = re.compile(r"\$[^$\n]{0,200}[=\\^_][^$\n]{0,200}\$|\\[a-z]{2,12}(?:\{[^{}]{0,80}\}){1,3}")
_JSON_BIT = re.compile(r"[\"'][\w -]{1,40}[\"']\s*:\s*(?:[\[{\"'\d]|true|false|null)|\{[^{}]{0,200}\}")
_LONG_TOKEN = re.compile(r"(?:\b(?:id|ID|Id)\s+)?(?<![\w-])\w{8,}\b(?!-)")
_BROKEN = re.compile(r"\ufffd|[ÃÂĂâ][^\x00-\x7f]{1,3}")
_ASCII_WORD = re.compile(r"\b[a-z]{4,}\b")
_NO_VOWELS = re.compile(r"[bcdfghjklmnpqrstvwxz]{5,}")
REPEATS = 4


def _machine_id(m: re.Match[str]) -> str:
    """A token that changes between letters and digits three times or more ("req_01HZXAbC9"); "chandrayaan3" is a word."""
    tok = m.group(0).split()[-1]
    kinds = [c.isdigit() for c in tok if c != "_"]
    return "" if sum(a != b for a, b in zip(kinds, kinds[1:], strict=False)) >= 3 else m.group(0)


def _mashed(s: str) -> bool:
    """ "asdkjh zxmcnb lkjsdf": at least two words and half of them no word in any language written in Latin letters."""
    words = _ASCII_WORD.findall(s)
    bad = sum(1 for w in words if _NO_VOWELS.search(w) or not re.search(r"[aeiouy]", w))
    return bad >= 2 and bad * 2 >= len(words)


def _once(s: str) -> str:
    """One to four words said four times or more in a row are said once."""
    words = s.split()
    for n in range(1, 5):
        i, out = 0, []
        while i < len(words):
            j = i + n
            while words[j : j + n] == words[i : i + n] and len(words[i : i + n]) == n:
                j += n
            out += (
                words[i : i + n] if (j - i) // n >= REPEATS else words[i:j] if j - i > n else words[i : i + 1]
            )
            i = j if j - i > n else i + 1
        words = out
    return " ".join(words)


def clean_spoken(sentence: str) -> tuple[str, bool]:
    """(what may be said of this sentence, was something left for the screen). '' when nothing of it can be said."""
    s = sentence
    if len(_BROKEN.findall(s)) and ("\ufffd" in s or len(_BROKEN.findall(s)) >= 2):
        return "", True
    out = _PATH.sub("a path", _FORMULA.sub("a formula", s))
    if _mashed(out) or _JSON_BIT.search(out):
        return "", True
    out = _LONG_TOKEN.sub(_machine_id, out)
    dropped = out != s
    once = _once(out)
    if once != " ".join(out.split()):
        out, dropped = once, True
    out = re.sub(r" ([,.;:!?])", r"\1", " ".join(out.split()))
    return (out if any(c.isalnum() for c in out) else ""), dropped
