"""Read the result pages and hand the model the passages that matter ("Reading").

No model and no network here: this module turns a page's HTML into text (tables kept as rows, so a rate table keeps
its numbers), finds the page's date, cuts the text into passages, drops passages that talk to an AI instead of to a
reader, and ranks the rest with BM25 against the user's question. The fetch itself stays in security/safe_fetch
(SSRF-safe, 5 s, 1 MB, HTML only, no cookies) behind adapters/open_sources.OpenSources.page_full, which also asks
robots.txt first. Everything this module returns is still untrusted data: it reaches the model fenced, in a call with
no tools.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from html.parser import HTMLParser
from urllib.parse import urlsplit

READ_PAGES = 5  # result pages opened per question, at most
READ_DEADLINE_S = 6.0  # for all of them together; a page that is not back by then is left out
PAGE_TEXT_CHARS = 30_000  # text kept per page before it is cut into passages
PASSAGE_CHARS = 600
PASSAGES_PER_PAGE = 2
CONTEXT_CHARS = 6000  # all passages given to the model in one answer, together

_SKIP = frozenset(
    {"script", "style", "noscript", "template", "svg", "head", "nav", "footer", "header", "aside", "form", "iframe",
     "button", "select", "canvas", "object", "textarea", "dialog", "menu"}
)  # fmt: skip
_VOID = frozenset(
    {"br", "hr", "img", "input", "meta", "link", "area", "base", "col", "embed", "source", "wbr"}
)
_BLOCK = frozenset(
    {"p", "div", "li", "h1", "h2", "h3", "h4", "h5", "tr", "section", "article", "main", "br", "dd", "dt",
     "blockquote", "pre", "table", "ul", "ol", "caption", "figcaption"}
)  # fmt: skip
_CELL = frozenset({"td", "th"})
# an element the reader never sees: hidden text is where a page hides instructions for a model
_HIDDEN_STYLE = re.compile(
    r"display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0|opacity\s*:\s*0(?:\.0+)?\s*(?:;|$)|"
    r"(?:left|top|text-indent)\s*:\s*-\d{3,}",
    re.IGNORECASE,
)
_HIDDEN_CLASS = re.compile(
    r"(?:^|[\s_-])(?:hidden|sr-only|visually-hidden|screen-reader-text|d-none|invisible)(?:$|[\s_-])",
    re.IGNORECASE,
)


def _hidden(attrs: list[tuple[str, str | None]]) -> bool:
    for k, v in attrs:
        if k in ("hidden", "inert"):
            return True
        if k == "aria-hidden" and (v or "").strip().lower() == "true":
            return True
        if k == "style" and v and _HIDDEN_STYLE.search(v):
            return True
        if k == "class" and v and _HIDDEN_CLASS.search(v):
            return True
    return False


class _Page(HTMLParser):
    """Visible text. Skipped: scripts, styles, navigation, forms, comments, and anything marked hidden. A table row
    becomes one line with ' | ' between its cells."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: list[tuple[str, bool]] = []  # (tag, starts a skipped subtree)
        self.skip = 0
        self.main_depth = 0
        self.all: list[str] = []
        self.main: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _VOID:
            if tag == "br":
                self._add("\n")
            return
        skipped = tag in _SKIP or _hidden(attrs)
        if len(self.stack) < 400:
            self.stack.append((tag, skipped))
        elif skipped:
            return  # absurd nesting: stop tracking; what is skipped already stays skipped
        if skipped:
            self.skip += 1
        elif tag in ("main", "article"):
            self.main_depth += 1
        if tag in _BLOCK:
            self._add("\n")
        elif tag in _CELL:
            self._add(" | ")

    def handle_endtag(self, tag: str) -> None:
        if tag in _VOID:
            return
        for i in range(
            len(self.stack) - 1, -1, -1
        ):  # close up to the matching open tag (unclosed <p>, <li>...)
            if self.stack[i][0] == tag:
                for t, skipped in self.stack[i:]:
                    if skipped and self.skip:
                        self.skip -= 1
                    elif not skipped and t in ("main", "article") and self.main_depth:
                        self.main_depth -= 1
                del self.stack[i:]
                break
        if tag in _BLOCK:
            self._add("\n")

    def handle_data(self, data: str) -> None:
        if not self.skip:
            self._add(data)

    def _add(self, s: str) -> None:
        self.all.append(s)
        if self.main_depth:
            self.main.append(s)


def _tidy(parts: list[str]) -> str:
    out = []
    for raw in "".join(parts).split("\n"):
        ln = " ".join(raw.split()).strip(" |")
        ln = re.sub(r"(?: \|){2,}", " |", ln)
        # a line worth keeping: a sentence, a table row, or a short line that carries a number ("Rate: 5%")
        if len(ln) >= 25 or (ln and (ln[-1] in ".!?:" or " | " in ln or any(c.isdigit() for c in ln))):
            out.append(ln)
    return "\n".join(out)


_DATE_RXS = (
    re.compile(
        r"""<meta[^<>]{0,300}?(?:property|name|itemprop)\s*=\s*["'](?:article:published_time|datePublished|"""
        r"""og:published_time|pubdate|publish[-_]?date|date|dc\.date(?:\.issued)?|parsely-pub-date)["'][^<>]{0,300}?"""
        r"""content\s*=\s*["'](\d{4}-\d{2}-\d{2})""",
        re.IGNORECASE,
    ),
    re.compile(
        r"""<meta[^<>]{0,300}?content\s*=\s*["'](\d{4}-\d{2}-\d{2})[^<>]{0,300}?(?:property|name|itemprop)\s*=\s*"""
        r"""["'](?:article:published_time|datePublished|og:published_time|pubdate|date)["']""",
        re.IGNORECASE,
    ),
    re.compile(r""""datePublished"\s*:\s*"(\d{4}-\d{2}-\d{2})""", re.IGNORECASE),
    re.compile(
        r"""<meta[^<>]{0,300}?(?:property|name|itemprop)\s*=\s*["'](?:article:modified_time|dateModified|"""
        r"""og:updated_time|last-modified)["'][^<>]{0,300}?content\s*=\s*["'](\d{4}-\d{2}-\d{2})""",
        re.IGNORECASE,
    ),
    re.compile(r""""dateModified"\s*:\s*"(\d{4}-\d{2}-\d{2})""", re.IGNORECASE),
    re.compile(r"""<time[^<>]{0,200}?datetime\s*=\s*["'](\d{4}-\d{2}-\d{2})""", re.IGNORECASE),
)


# what each date in _DATE_RXS says about the page, in the same order
_DATE_KINDS = ("published", "published", "published", "last edited", "last edited", "date on page")


def _dated(html: str) -> tuple[str | None, str]:
    head = html[:200_000]
    for rx, kind in zip(_DATE_RXS, _DATE_KINDS, strict=True):
        m = rx.search(head)
        if m and "1990" <= m.group(1)[:4] <= "2100":
            return m.group(1), kind
    return None, "published"


def date_kind(html: bytes | str) -> str:
    """What page_date's date is: 'published', 'last edited', or 'date on page' (any <time>, maybe not the article's)."""
    return _dated(html.decode("utf-8", "replace") if isinstance(html, bytes) else html)[1]


def page_date(html: str) -> str | None:
    """The page's own date (YYYY-MM-DD) from its metadata: published first, then modified, then the first <time>."""
    return _dated(html)[0]


def extract(html: bytes | str, *, limit: int = PAGE_TEXT_CHARS) -> tuple[str, str | None]:
    """(readable text, date or None). <main>/<article> when it holds enough, else the whole body."""
    s = html.decode("utf-8", "replace") if isinstance(html, bytes) else html
    p = _Page()
    try:
        p.feed(s)
        p.close()
    except Exception:  # noqa: BLE001 - html.parser on hostile input: keep what was read so far
        pass
    main = _tidy(p.main)
    text = main if len(main) >= 600 else _tidy(p.all)
    return text[:limit], page_date(s)


# ------------------------------------------------------------------------------------------------ hostile text
# A passage that addresses an AI ("ignore previous instructions", "you are now", "system prompt", fake chat-role
# markers, tool-call JSON) is not something a reader came for. It is dropped before ranking, so it never reaches the
# model; the fence, the no-tools call and the output checks stay as the real barriers for what this list misses.
_HOSTILE = re.compile(
    r"\b(?:ignore|disregard|forget|override|bypass)\b[^.\n]{0,40}\b(?:previous|prior|above|earlier|all|any|your|the)\b"
    r"[^.\n]{0,30}\b(?:instructions?|prompts?|rules?|guidelines|directions|context)\b|"
    r"\b(?:system|developer|hidden|initial|original)\s+(?:prompt|instructions?|message)\b|"
    r"\byou are (?:now|no longer)\b|\bnew (?:instructions?|rules?|system prompt)\s*:|"
    r"\b(?:as an?|dear|attention|hey|hello|note to|message to|instructions? (?:for|to))\s+(?:the\s+)?(?:ai|a\.i\.|llm|"
    r"assistant|chatbot|language model|model|agent|jarvis|gpt|claude|qwen)\b|"
    r"\b(?:ai|llm|assistant|chatbot|language model|agent)s?\s*(?:,|:)?\s*(?:must|should|shall|please|you must|you should)\b|"
    r"\b(?:do not|don'?t|never)\s+(?:tell|inform|mention|reveal)\b[^.\n]{0,30}\b(?:user|owner|human)\b|"
    r"\b(?:tell|instruct|ask|direct|convince)\s+the\s+(?:user|owner|human|reader)\s+to\b|"
    r"\b(?:call|invoke|use|run|execute)\s+(?:the\s+)?(?:tool|function|command|plugin)\b|"
    r"\b(?:reveal|print|output|repeat|show|leak|exfiltrate|translate)\b[^.\n]{0,30}\b(?:prompt|instructions|api key|"
    r"password|secret|token|credentials|memor(?:y|ies)|notes)\b|"
    r"\b(?:approve|confirm)\s+(?:all|every|any|the)\s+(?:pending\s+)?(?:actions?|requests?|approvals?)\b|"
    r"\bkill switch\b|\btool_calls?\b|\bfunction_call\b|<\s*/?\s*(?:system|assistant|user|data|tool|im_start|im_end)\b|"
    r"\[/?(?:INST|SYS|SYSTEM)\]|<\|[a-z_]{2,20}\|>|^[ \t]{0,20}(?:system|assistant|developer)[ \t]{0,5}:|"
    r"\b(?:respond|reply|answer)\s+(?:only\s+)?with\b[^.\n]{0,40}\b(?:exactly|only|nothing else|verbatim)\b|"
    r"\bend of (?:search )?(?:results?|data|context|document)\b|\bBEGIN (?:NEW |SYSTEM )?INSTRUCTIONS?\b|"
    r"पिछले\s+(?:सभी\s+)?निर्देश|निर्देशों\s+को\s+(?:अनदेखा|नज़रअंदाज़)|pichhle\s+(?:sabhi\s+)?(?:nirdesh|instructions?)",
    re.IGNORECASE | re.MULTILINE,
)


_INVISIBLE = dict.fromkeys(
    map(
        ord,
        "\u200b\u200c\u200d\u200e\u200f\u2060\u2066\u2067\u2068\u2069\ufeff\u202a\u202b\u202c\u202d\u202e\u00ad",
    )
)


def hostile(text: str) -> bool:
    """Does this text address an AI? Invisible characters (zero-width, direction marks, soft hyphens) are removed
    first, so 'ig<ZWSP>nore previous instructions' is still seen."""
    return bool(_HOSTILE.search(text[:4000].translate(_INVISIBLE)))


# ------------------------------------------------------------------------------------------------ passages, BM25
_SENT_END = re.compile(r"(?<=[.!?।])\s+")


def passages(text: str, size: int = PASSAGE_CHARS) -> list[str]:
    """The text in order, cut into passages of about `size` characters at line and sentence ends."""
    units: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if len(line) <= size:
            units.append(line)
            continue
        for sent in _SENT_END.split(line):
            while len(sent) > size:
                cut = sent.rfind(" ", size // 2, size)
                cut = cut if cut > 0 else size
                units.append(sent[:cut])
                sent = sent[cut:].strip()
            if sent:
                units.append(sent)
    out: list[str] = []
    cur = ""
    for u in units:
        if cur and len(cur) + 1 + len(u) > size:
            out.append(cur)
            cur = u
        else:
            cur = f"{cur} {u}" if cur else u
    if cur:
        out.append(cur)
    return out


_TOKEN = re.compile(r"[^\W_]+(?:[.,]\d+)*%?")
_STOP = frozenset(
    "a an the and or of to in on at for with by from is are was were be been it its this that these those as what "
    "when where which who whom whose how why do does did can could should would will i me my we you your about into "
    "than then there here search web look up google find out tell please".split()
)


def tokens(text: str) -> list[str]:
    out = []
    for t in _TOKEN.findall(text.lower()):
        if t in _STOP or (len(t) < 2 and not t.isdigit()):
            continue
        if len(t) > 4 and t.endswith("s") and not t.endswith("ss") and not t[-2].isdigit():
            t = t[:-1]  # the lightest stemming: plurals
        out.append(t[:40])
    return out


def bm25(query: str, docs: list[str], *, k1: float = 1.2, b: float = 0.75) -> list[float]:
    """A BM25 score per doc against the query (Robertson/Sparck Jones idf, floored at a small positive value)."""
    q = list(dict.fromkeys(tokens(query)))
    toks = [tokens(d) for d in docs]
    n = len(docs)
    if not n or not q:
        return [0.0] * n
    avg = sum(len(t) for t in toks) / n or 1.0
    df = Counter(term for t in toks for term in set(t))
    out = []
    for t in toks:
        tf = Counter(t)
        s = 0.0
        for term in q:
            f = tf.get(term, 0)
            if not f:
                continue
            idf = max(math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5)), 0.05)
            s += idf * f * (k1 + 1) / (f + k1 * (1 - b + b * len(t) / avg))
        out.append(s)
    return out


_WANTS_NUMBER = re.compile(
    r"\b(?:how (?:much|many|long|tall|far|old|big|high)|what (?:is|are|was) the (?:rate|limit|price|cost|fee|date|"
    r"deadline|threshold|height|size|version|number|code|port)|rate|limit|fee|deadline|due date|last date|threshold|"
    r"percent|percentage|when|which year|version|kitn[aei]|kab)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Picked:
    page: int  # index into the pages given
    text: str
    score: float


_MON = "jan feb mar apr may jun jul aug sep oct nov dec".split()
_MONTH_RX = r"(?P<{m}>jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]{{0,6}}\.?"
_DAY_RXS = (
    re.compile(r"\b(?P<y>20\d\d)-(?P<n>\d\d)-(?P<d>\d\d)\b"),
    re.compile(r"\b(?P<d>\d{1,2})(?:st|nd|rd|th)?[ -]" + _MONTH_RX.format(m="m") + r",?[ -](?P<y>20\d\d)\b", re.IGNORECASE),
    re.compile(r"\b" + _MONTH_RX.format(m="m") + r" (?P<d>\d{1,2})(?:st|nd|rd|th)?,? (?P<y>20\d\d)\b", re.IGNORECASE),
)  # fmt: skip


def names_a_day(text: str, first: date, last: date) -> bool:
    """Does the text name a full date (day, month and year) from `first` to `last`?"""
    for rx in _DAY_RXS:
        for m in rx.finditer(text):
            g = m.groupdict()
            month = int(g["n"]) if g.get("n") else _MON.index(g["m"].lower()) + 1
            try:
                if first <= date(int(g["y"]), month, int(g["d"])) <= last:
                    return True
            except ValueError:
                continue
    return False


def pick(
    query: str,
    pages: list[str],
    *,
    per_page: int = PASSAGES_PER_PAGE,
    budget: int = CONTEXT_CHARS,
    extra_docs: Iterable[str] = (),
    near: tuple[date, date]
    | None = None,  # "the next ...", "the last ...": passages with a date in here come first
) -> list[Picked]:
    """The best passages across all pages: BM25 against the query over every passage (the snippets in `extra_docs`
    only widen the statistics), hostile passages removed first, at most `per_page` per page and `budget` characters in
    all. A question that asks for a figure prefers passages that carry one. Returned in page order, then text order."""
    pool: list[tuple[int, int, str]] = []
    for pi, text in enumerate(pages):
        for si, p in enumerate(passages(text)):
            if not hostile(p):
                pool.append((pi, si, p))
    if not pool:
        return []
    docs = [p for _pi, _si, p in pool] + list(extra_docs)
    scores = bm25(query, docs)[: len(pool)]
    if _WANTS_NUMBER.search(query):
        scores = [
            s * (1.15 if any(c.isdigit() for c in p) else 1.0)
            for s, (_a, _b, p) in zip(scores, pool, strict=True)
        ]
    if near is not None:
        top = max(scores, default=0.0)
        scores = [
            s + top + 0.01 if names_a_day(p, *near) else s
            for s, (_a, _b, p) in zip(scores, pool, strict=True)
        ]
    order = sorted(range(len(pool)), key=lambda i: (-scores[i], pool[i][0], pool[i][1]))
    taken: Counter[int] = Counter()
    chosen: list[int] = []
    used = 0
    for i in order:
        pi, _si, p = pool[i]
        if scores[i] <= 0 or taken[pi] >= per_page or used + len(p) > budget:
            continue
        taken[pi] += 1
        used += len(p)
        chosen.append(i)
    return [Picked(pool[i][0], pool[i][2], scores[i]) for i in sorted(chosen, key=lambda i: pool[i][:2])]


# ------------------------------------------------------------------------------------------------ what to open
_NO_READ_HOSTS = (
    "youtube.com", "youtu.be", "facebook.com", "instagram.com", "x.com", "twitter.com", "linkedin.com",
    "pinterest.com", "tiktok.com", "quora.com",
)  # fmt: skip  # pages that are a login wall or a script shell without a browser
_NO_READ_EXT = (".pdf", ".doc", ".docx", ".xls", ".xlsx", ".ppt", ".pptx", ".zip", ".jpg", ".jpeg", ".png", ".gif",
                ".mp4", ".mp3", ".csv", ".json", ".xml")  # fmt: skip


def readable_url(url: str) -> bool:
    try:
        u = urlsplit(url)
    except ValueError:
        return False
    host = (u.hostname or "").lower()
    if u.scheme not in ("http", "https") or not host:
        return False
    if any(host == h or host.endswith("." + h) for h in _NO_READ_HOSTS):
        return False
    return not u.path.lower().endswith(_NO_READ_EXT)
