"""Research, the parts without a model or a network (agent/research.py runs them, "Research").

- `ask`: is this a request to research something, and is it really one plain fact ("research who founded Infosys")?
- `cut`: a page's text as numbered lines, the parts that match the question first, text that addresses an AI removed;
- `facts`: what a reading call reported, kept only when the page lines it points at really carry it;
- `check`: the sentences of the answer, kept only when the facts they cite really carry them;
- `compose`: the short spoken form and the full findings for the screen.

A figure therefore travels from a page line to the answer only by being on that line; nothing a model adds survives.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote_plus

from personal_assistant.agent import websearch_read as wsread
from personal_assistant.agent.reasoning import strip_reasoning

_FLAGS = re.IGNORECASE
PAGE_CHARS = (
    4200  # of one page given to a reading call: small, so another turn never waits long for the model
)
GROUP_CHARS = 600
LINE_CHARS = 300
SPAN_LINES = 8  # a fact points at no more lines than this
MAX_FACTS_PAGE = 5
SPOKEN_WORDS = 95  # with the "how sure" line

# ------------------------------------------------------------------------------------------------ the request
# Single spaces only (the caller collapses the text): linear on any input.
_ASKS = (
    re.compile(
        r"^(?:(?:do|run|make) )?(?:me )?(?:some |a |a bit of |a quick |a little )?(?:(?:deep|web|online|internet|proper|"
        r"thorough|detailed) ){0,2}research (?:on|about|into|for|to find|and find)(?: out)? (?P<q>.{3,400})$",
        _FLAGS,
    ),
    re.compile(r"^(?:deep |properly |thoroughly )?research (?P<q>.{3,400})$", _FLAGS),
    re.compile(r"^(?:do a )?deep dive (?:on|into) (?P<q>.{3,400})$", _FLAGS),
    re.compile(
        r"^(?P<q>.{3,400}?) (?:pe |par |ke baare (?:mein |me ))?research (?:karo|kar do|karke batao)$", _FLAGS
    ),
)
# a pick within a budget needs several pages even when the word "research" is not said
_PICK = re.compile(
    r"^(?:(?:find|get|suggest|recommend|show|tell)(?: me)? |what(?:'s| is| are) |which (?:is|are) )(?:the |a |some )?"
    r"(?P<q>(?:best|cheapest|top) .{2,200} (?:under|below|within|less than) .{0,12}\d.{0,60})$",
    _FLAGS,
)
_NOT_ASK = re.compile(
    r"^(?:shows?|says?|suggests?|finds?|found|indicates?|is|was|are|papers?|tasks?|notes?|assistants?|interns?|teams?|"
    r"reports?|projects?|work|and development)\b",
    _FLAGS,
)
_WEB_TAIL = re.compile(r" (?:on|in|from) (?:the )?(?:web|internet|google)$| online$", _FLAGS)
_WIDE = re.compile(
    r"\b(?:best|top|cheap\w*|compare\w*|comparison|vs|versus|reviews?|recommend\w*|options?|alternatives?|pros|cons|should|"
    r"under|below|within|how to|plans?|markets?|trends?|impact|why|differences?|and)\b",
    _FLAGS,
)
_FACT = re.compile(
    r"^(?:who|when|where|whose|how (?:tall|old|many|much|far|long|big|high|deep|heavy|large)|which (?:year|country|city|"
    r"team|day)|(?:what(?:'s| is| was| are|s) )?(?:the )?(?:current |latest |official |full )?(?:capital|height|population|age|"
    r"ceo|founder|currency|president|prime minister|chief minister|birthday|distance|meaning|full form|size|area|length|"
    r"price|cost|rate|score|release date|date|opening hours|address|author|director|winner|name)) ?\b",
    _FLAGS,
)
_FACT_WORDS = 12
_BUY = re.compile(r"\b(?:and |then )?(?:buy|order|purchase)(?: (?:it|one|that|them))?(?: for me)?\b", _FLAGS)


_FACT_LAST = re.compile(
    r"\b(?:capital|height|population|age|ceo|founder|currency|rate|price|score|version|release date|full form|winner|"
    r"version of [\w.+#-]{1,30}|(?:rate|price|score) (?:in [\w-]{2,30}(?: today| now)?|today|now))$",
    _FLAGS,
)


def plain_fact(q: str) -> bool:
    """One fact, one search ("who is the CEO of Infosys", "height of Burj Khalifa", "current RBI repo rate"): nothing to
    weigh up."""
    q = " ".join(q.split()).rstrip("?.! ")
    n = len(q.split())
    return bool(
        not _WIDE.search(q)
        and ((n <= _FACT_WORDS and _FACT.match(q)) or (n <= _FACT_WORDS - 2 and _FACT_LAST.search(q)))
    )


def ask(t: str) -> str | None:
    """The thing to research, in the user's words, or None. `t`: one line, single spaces, no lead ("Jarvis, please")."""
    for i, rx in enumerate((*_ASKS, _PICK)):
        m = rx.match(t)
        if m is None:
            continue
        q = _WEB_TAIL.sub("", m.group("q").strip(" ,.:;-"))
        if i == 1 and _NOT_ASK.match(q):
            return None  # "research shows ...", "research tasks": not a request
        return q if len(q) >= 3 else None
    return None


def wants_to_buy(q: str) -> bool:
    return bool(re.search(r"\b(?:and|then) (?:buy|order|purchase)\b", q, _FLAGS))


def without_buying(q: str) -> str:
    """'the best power bank and buy it' -> 'the best power bank': nothing is ever bought."""
    return " ".join(_BUY.sub(" ", q).split()).strip(" ,") if wants_to_buy(q) else q


# ------------------------------------------------------------------------------------------------ money and shops
_MONEY = re.compile(
    r"(?:₹|\brs\.?|\binr)\s{0,3}(\d[\d,]{0,14}(?:\.\d{1,4})?)|"
    r"(?<![\d,.])(\d[\d,]{0,14}(?:\.\d{1,4})?)\s{0,3}(?:rupees|rupaye|/-)",
    _FLAGS,
)
_BUDGET = re.compile(
    r"\b(?:under|below|within|less than|up ?to|max(?:imum)?)\s+(?:₹|rs\.?|inr)?\s*(\d[\d,]*)(?:\s*(k)\b)?",
    _FLAGS,
)
_SHOPPING = re.compile(r"\b(?:buy|price|cheap\w*|under|below|within|budget|amazon|flipkart)\b", _FLAGS)
# a shop the user names: its own search page is opened too (their words, a plain GET, robots.txt asked first)
SHOPS = {
    "amazon.in": "https://www.amazon.in/s?k={q}",
    "flipkart.com": "https://www.flipkart.com/search?q={q}",
}
_SHOP_WORDS = re.compile(
    r"\b(?:on |from |at |in )?(?:amazon(?:\.in| india)?|flipkart(?:\.com)?)(?![\w.])", _FLAGS
)


def budget(q: str) -> float | None:
    m = _BUDGET.search(q)
    if m is None:
        return None
    return float(m.group(1).replace(",", "")) * (1000 if m.group(2) else 1)


def shopping(q: str) -> bool:
    return bool(_SHOPPING.search(q))


def shop(q: str) -> str | None:
    low = q.lower()
    if "amazon" in low and not re.search(r"\bamazon\.(?!in\b)[a-z]", low):
        return "amazon.in"
    return "flipkart.com" if "flipkart" in low else None


def shop_url(name: str, words: str) -> str:
    w = re.sub(
        r"\b(?:best|top|rated|current|price|the|a|reviews?|buy|india|and|20[2-9]\d)\b(?! ?mah)", " ",
        _SHOP_WORDS.sub(" ", words), flags=_FLAGS,
    )  # fmt: skip
    return SHOPS[name].format(q=quote_plus(" ".join(w.split())[:120]))


def money(text: str) -> list[float]:
    return [float((a or b).replace(",", "")) for a, b in _MONEY.findall(text)]


_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def nums(text: str) -> set[float]:
    """Every figure as a number: '₹1,499.00' and '1499' are the same."""
    return {float(n.replace(",", "")) for n in _NUM.findall(text)}


# ------------------------------------------------------------------------------------------------ pages
@dataclass
class Page:
    url: str
    domain: str
    title: str = ""
    published: str | None = None
    date_kind: str = "published"
    opened: bool = True  # False: only the search result's own text was seen
    lines: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Fact:
    about: str
    text: str
    evidence: str  # the page lines it stands on, verbatim
    page: Page


def cut(text: str, query: str, limit: int = PAGE_CHARS) -> list[str]:
    """The page as lines, in order: the groups of lines that match the question best, `limit` characters in all. A
    group that addresses an AI is dropped whole."""
    lines: list[str] = []
    for raw in text.split("\n"):
        ln = " ".join(raw.split())
        while len(ln) > LINE_CHARS:
            at = (
                max(ln.rfind(". ", 80, LINE_CHARS) + 1, 0)
                or max(ln.rfind(" ", 80, LINE_CHARS), 0)
                or LINE_CHARS
            )
            lines.append(ln[:at].strip())
            ln = ln[at:].strip()
        if ln:
            lines.append(ln)
    groups: list[list[str]] = []
    size = GROUP_CHARS
    for ln in lines:
        if size + len(ln) > GROUP_CHARS:
            groups.append([])
            size = 0
        groups[-1].append(ln)
        size += len(ln) + 1
    groups = [g for g in groups if not wsread.hostile("\n".join(g))]
    scores = wsread.bm25(query, [" ".join(g) for g in groups])
    wants = shopping(query)
    order = sorted(
        range(len(groups)),
        key=lambda i: (-scores[i] * (1.3 if wants and money(" ".join(groups[i])) else 1.0), i),
    )
    keep: set[int] = set()
    used = 0
    for i in order:
        n = sum(len(x) + 1 for x in groups[i])
        if used + n <= limit:
            keep.add(i)
            used += n
    return [ln for i in sorted(keep) for ln in groups[i]]


def _json(raw: str) -> dict[str, Any]:
    t = strip_reasoning(raw)
    a, b = t.find("{"), t.rfind("}")
    if not 0 <= a < b:
        return {}
    try:
        obj = json.loads(t[a : b + 1])
    except ValueError:
        return {}
    return obj if isinstance(obj, dict) else {}


_LABEL = re.compile(
    r"^[\s*#\"]{0,6}(answer|why|alternative|findings|unknown|confidence)[*\"]{0,3}:[*]{0,2}\s{0,3}(.*)$",
    _FLAGS,
)


def _labelled(raw: str) -> dict[str, Any]:
    """The same answer written as "**answer:** ..." lines and bullets, which the model does now and then."""
    out: dict[str, Any] = {}
    key = ""
    for line in strip_reasoning(raw)[:8000].splitlines():
        m = _LABEL.match(line)
        if m:
            key, rest = m.group(1).lower(), m.group(2).strip().strip('"')
            out[key] = (
                [rest]
                if rest and key in ("findings", "unknown")
                else []
                if key in ("findings", "unknown")
                else rest
            )
        elif key in ("findings", "unknown") and line.strip():
            out[key].append(line.strip().lstrip("-*• "))
    return out if out.get("answer") else {}


_WORD = re.compile(r"[^\W_]{2,40}")
_THIN = frozenset(
    "the and for with is are was were has have its it of in on at to by from as an or this that costs cost priced price "
    "rated rating stars star out reviews review about than more under over india indian".split()
)


def _words(s: str) -> set[str]:
    s = re.sub(r"(?<=\d),(?=\d)", "", s)  # "20,000mAh" and "20000mAh" are one word
    return {w for w in (x.lower() for x in _WORD.findall(s)) if w not in _THIN}


def _share(a: str, b: str) -> float:
    w = _words(a)
    return len(w & _words(b)) / len(w) if w else 0.0


_BARE_PRICE = re.compile(r"(?:-?\d{1,2}% ?)?(?:₹|rs\.?|inr)\s{0,3}[\d,]{1,15}(?:\.\d{1,4})?\W{0,5}$", _FLAGS)
_PHONE = re.compile(r"(?<![\w.,₹])\+?\d[\d ()-]{8,16}\d(?![\w,.])")


def _own_price(about: str, fact: str, lines: Sequence[str], cited_at: Sequence[int]) -> bool:
    """In a shop listing the price stands on its own line under the name. The price a fact gives must be the first one
    after the line that names its item: the next one belongs to the next item, or is the old price."""
    want = set(money(fact))
    for at in cited_at:
        if not _BARE_PRICE.match(lines[at]) or not want & set(money(lines[at])):
            continue
        above = range(max(at - SPAN_LINES, 0), at)
        # its name: the line above that says most of it (the nearest one, when two items share a word like "power bank")
        name = max(above, key=lambda i: (_share(about, lines[i]), i), default=None)
        if name is None or _share(about, lines[name]) < 0.5:
            return False
        if any(_BARE_PRICE.match(lines[i]) for i in range(name + 1, at)):
            return False
    return True


def facts(raw: str, page: Page) -> list[Fact]:
    """The reading call's facts that its page really carries: the lines exist, every figure of the fact is on them, and
    they (or the page's title) name what the fact is about."""
    out: list[Fact] = []
    rows = _json(raw).get("facts")
    for row in rows[: MAX_FACTS_PAGE + 4] if isinstance(rows, list) else []:
        if not isinstance(row, dict):
            continue
        about, text, at = row.get("about"), row.get("fact"), row.get("lines")
        if not isinstance(about, str) or not isinstance(text, str) or not text.strip():
            continue
        if isinstance(at, int):
            at = [at, at]
        if not isinstance(at, list) or not at or not all(type(x) is int for x in at):
            continue
        a, b = min(at), max(at)
        if a < 1 or b > len(page.lines) or len(at) > SPAN_LINES:
            continue
        # [first, last]; numbers further apart are the lines themselves (a name in a table, its score lower down)
        idx = list(range(a - 1, b)) if b - a < SPAN_LINES else sorted({x - 1 for x in at})
        evidence = "\n".join(page.lines[i] for i in idx)
        about, text = " ".join(about.split())[:120], " ".join(text.split())[:300]
        if (
            nums(f"{about} {text}") - nums(f"{evidence} {page.title}")
            or _share(about, f"{evidence} {page.title}") < 0.5
            or _share(text, f"{evidence} {page.title}") < 0.4
            or not _own_price(about, text, page.lines, idx)
            or wsread.hostile(f"{about}\n{text}")
            or "http" in text.lower()
            or _PHONE.search(text)
        ):
            continue
        out.append(Fact(about, text, evidence, page))
        if len(out) >= MAX_FACTS_PAGE:
            break
    return out


# ------------------------------------------------------------------------------------------------ queries
_BAD_QUERY = re.compile(r"[<>{}\[\]`|\\@]|https?:|www\.|\bsite:|\binurl:|\bfiletype:", _FLAGS)


def queries(raw: str, question: str, known: str, year: str, done: Iterable[str], most: int) -> list[str]:
    """Search queries a model proposed: short plain text about the question, no figure that neither the user nor a
    checked fact gave (the year excepted), none that was already sent."""
    got = _json(raw).get("queries")
    seen = {d.lower() for d in done}
    given = nums(f"{question} {known} {year}")
    out: list[str] = []
    for q in got if isinstance(got, list) else []:
        if not isinstance(q, str):
            continue
        q = " ".join(q.split()).strip(" \"'“”.?!")
        if (
            not 3 <= len(q) <= 120
            or len(q.split()) > 16
            or _BAD_QUERY.search(q)
            or nums(q) - given
            or not _words(q) & _words(question)
            or wsread.hostile(q)
            or q.lower() in seen
        ):
            continue
        seen.add(q.lower())
        out.append(q)
        if len(out) >= most:
            break
    return out


def enough(raw: str) -> bool:
    return _json(raw).get("enough") is True


# ------------------------------------------------------------------------------------------------ the answer
_CITE = re.compile(r"\[(\d{1,3})\]")
_CITES = re.compile(r"\[(\d{1,3}(?:\s*,\s*\d{1,3}){1,7})\]")
_NAME = re.compile(r"(?<![^\W_])[A-Z][^\W_]{2,39}")
_URL = re.compile(r"\(?(?:https?://|www\.)\S{1,500}", _FLAGS)
_MD = re.compile(r"[*`#>_|]+")


@dataclass
class Draft:
    answer: str = ""
    why: str = ""
    alternative: str = ""
    findings: list[str] = field(default_factory=list)
    unknown: list[str] = field(default_factory=list)
    confidence: str = "medium"
    problems: list[str] = field(default_factory=list)  # what was taken out and why, for one repair call
    late: bool = False  # the model did not answer in time
    weak: bool = False  # the answer stands, but a better one is worth one more call


def _tidy(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    t = _CITES.sub(lambda m: "".join(f"[{x.strip()}]" for x in m.group(1).split(",")), raw)
    t = _MD.sub("", _URL.sub(" ", t))
    return re.sub(r" ([.,;:!?])", r"\1", " ".join(t.split()))[:500]


def cited(s: str, found: Sequence[Fact]) -> list[int]:
    return [n for n in dict.fromkeys(int(x) for x in _CITE.findall(s)) if 1 <= n <= len(found)]


_MOST = re.compile(
    r"\b(?:lowest|cheapest|largest|biggest|highest|fastest|lightest|smallest|longest|strongest|only one|the most|most customer|by far)\b",
    _FLAGS,
)
_GENERIC = re.compile(
    r"^(?:power|bank|powerbank|laptop|phone|mobile|charger|charging|fast|best|pick|the|and|with|for|price|india|"
    r"\d+(?:mah|w|gb|tb|inch|cm|l|kg)?)$",
    _FLAGS,
)


def _same_item(said: str, own: Sequence[Fact], other: Fact) -> bool:
    """Is `other` about the very item the sentence names? Brand and model must both be there: "Ambrane 20000 mAh Power
    Bank" is not the "Ambrane MiniCharge 20"."""
    named = _words(" ".join(f.about for f in own)) & _words(said)
    special = {w for w in named if not _GENERIC.match(w)}
    return bool(special) and special <= _words(f"{other.about} {other.evidence} {other.page.title}")


def _why_not(s: str, found: Sequence[Fact], question: str, limit: float | None) -> str | None:
    """Why this sentence cannot stand on the facts it cites, or None."""
    cites = cited(s, found)
    if not cites:
        return "it cites no fact"
    own = [found[n - 1] for n in cites]
    said = _CITE.sub(" ", s)
    text = " ".join(f"{f.about} {f.evidence} {f.page.title} {f.page.domain}" for f in own)
    loose = nums(said) - nums(f"{text} {question}")
    if loose:
        return f"the figure {min(loose):g} is not in the facts it cites"
    prices = money(said)
    if (
        prices
        and not any(p in money(f.evidence) for f in own for p in prices)
        and min(prices) not in money(question)
    ):
        return "the price is not in the facts it cites"
    low = f"{text} {question}".lower()
    start = len(said) - len(said.lstrip())
    for m in _NAME.finditer(said):
        name = m.group(0).lower()
        if (
            m.start() > start and name not in low and re.sub(r"(?:n|s|'s)$", "", name) not in low
        ):  # Indian, India
            return f"'{m.group(0)}' is not in the facts it cites"
    # a price said of one item must stand in a fact about that item, not in the fact cited beside it
    for p in prices:
        holders = [f for f in own if p in money(f.evidence)]
        if holders and not any(_share(f.about, said) >= 0.4 for f in holders):
            return f"the price {p:g} belongs to another item"
    if limit is not None and prices:
        if min(prices) > limit:
            return f"the price {min(prices):g} is over the limit of {limit:g}"
        priced = [f for f in own if set(money(f.evidence)) & set(prices)]
        now = newest_price(priced, [f for f in found if _same_item(said, priced, f)], shop(question))
        if now is not None and now[0] > limit:
            return f"a newer page ({now[1].domain}) gives this item the price {now[0]:g}, over the limit of {limit:g}"
    for m in _MOST.finditer(
        said
    ):  # "the lowest price": true only when a page says it, not from the few facts at hand
        if m.group(0).lower() not in low:
            return f"no cited fact says '{m.group(0)}'; do not rank items yourself"
    if _PHONE.search(said) or wsread.hostile(said):
        return "it holds text that does not belong in an answer"
    return None


_SENT = re.compile(r"(?<=[.!?\]])\s+(?=[A-Z])")


def prices_said(s: str, question: str) -> list[float]:
    """The prices a sentence gives, without the user's own limit ("the best under ₹2,000 is ...")."""
    return [p for p in money(_CITE.sub(" ", s)) if p != budget(question)]


def newest_price(own: Sequence[Fact], found: Sequence[Fact], where: str | None) -> tuple[float, Page] | None:
    """The most recent price any page gives for the same item, when it is newer than the one used: a page of the named
    shop is today's, any other is as old as its date says."""

    def age(p: Page) -> str:
        return "9999" if where and p.domain.endswith(where) and p.opened else p.published or ""

    if not own:
        return None
    best = max(own, key=lambda f: age(f.page))
    out: tuple[float, Page] | None = None
    for f in found:
        prices = money(f.text)
        if prices and age(f.page) > (age(out[1]) if out else age(best.page)):
            out = (prices[0], f.page)
    return out


# "..., the latter being more recent": the dates are shown beside the sources; the model's word for it was wrong once
_NEWER = re.compile(
    r",? ?(?:and |but |with |while )?(?:the )?(?:latter|former|first|second|other|one)\b[^.;,\[]{0,40}"
    r"\b(?:more recent|newer|newest|most recent|older|outdated)\b[^.;,\[]{0,30}(?=[.;,]|\s\[|$)",
    _FLAGS,
)
_AGE_CLAIM = re.compile(
    r"\b(?:more recent|newer|newest|most recent|older|outdated) (?:page|source|price|review|list)", _FLAGS
)


def _with_source(s: str, found: Sequence[Fact], question: str, over: float | None) -> str:
    """The sentence with a source, when the model named none: the fact that covers most of its words and against which it
    passes every check; if no one fact does, the best two together."""
    fit = sorted(
        ((_share(s, f"{f.about} {f.text} {f.evidence}"), -n) for n, f in enumerate(found, 1)), reverse=True
    )
    near = [-n for share, n in fit if share >= 0.5][:4]
    bare = s.rstrip(" .")
    for refs in [*([n] for n in near), near[:2]]:
        tried = bare + " " + "".join(f"[{n}]" for n in refs) + "."
        if refs and _why_not(tried, found, question, over) is None:
            return tried
    return s


def check(raw: str, found: Sequence[Fact], question: str) -> Draft:
    """The model's answer with every sentence that its cited facts do not carry taken out."""
    obj = _json(raw) or _labelled(raw)
    d = Draft()
    limit = budget(question)

    def keep(label: str, value: Any, over: float | None = None) -> str:
        s = _NEWER.sub("", _tidy(value))
        if not s or _AGE_CLAIM.search(s):
            return ""
        if not cited(s, found):
            s = _with_source(s, found, question, over)
        why = _why_not(s, found, question, over)
        if why is None:
            return s
        d.problems.append(f"{label}: {why}")
        return ""

    d.answer = keep("answer", obj.get("answer"), limit)
    d.why = keep("why", obj.get("why"))
    d.alternative = keep("alternative", obj.get("alternative"), limit)
    if d.answer and shopping(question) and not prices_said(d.answer, question):
        if any(set(money(f.evidence)) - set(money(question)) for f in found):
            d.weak = True
            d.problems.append(
                "answer: it gives no price; pick an item whose own price is in a fact, and say the price"
            )
    rows = obj.get("findings")
    if isinstance(rows, str):  # one paragraph instead of a list
        rows = _SENT.split(rows)
    for i, row in enumerate(rows[:10] if isinstance(rows, list) else [], 1):
        s = keep(f"finding {i}", row)
        if s and s not in d.findings:
            d.findings.append(s)
    gaps = obj.get("unknown")
    for row in gaps[:4] if isinstance(gaps, list) else []:
        s = _CITE.sub("", _tidy(row)).strip()
        # what is missing is said without figures: a figure here would be one nobody checked
        if s and not nums(s) - nums(question) and not wsread.hostile(s):
            d.unknown.append(s)
    c = str(obj.get("confidence") or "").lower()
    d.confidence = c if c in {"high", "medium", "low"} else "medium"
    return d


_TOP = re.compile(
    r"\b(?:best overall|best value|overall best|top (?:pick|choice)|best (?:pick|choice)|(?:rated|named|ranked) (?:the )?(?:best|first|1|top))\b",
    _FLAGS,
)


def settle(d: Draft, found: Sequence[Fact], question: str) -> Draft:
    """No answer survived the checks, but a checked finding says which one a page puts first: that is the answer, with low
    confidence. Live, "I could not settle on one answer" stood above "rated best overall under ₹2,000 at ₹1,849"."""
    if d.answer:
        return d
    limit = budget(question)
    for s in d.findings:
        if (
            _TOP.search(s)
            and _why_not(s, found, question, limit) is None
            and (not shopping(question) or prices_said(s, question))
        ):
            d.answer, d.confidence, d.why = s, "low", ""
            break
    return d


_BOT_CHECK = re.compile(
    r"bm-verify|captcha|cf-chl|challenge-platform|verify (?:that )?you are (?:a )?human|unusual traffic|"
    r"enable javascript and cookies|are you a robot|not a robot",
    _FLAGS,
)


def bot_check(html: str) -> bool:
    return bool(_BOT_CHECK.search(html[:60_000]))


REASONS = {"refused": "did not let me read it", "robots": "its robots.txt asks programs not to read it",
           "check": "asked for a check that only a person in a browser can pass", "slow": "did not answer in time", "unfinished": "was not finished before the time was up", "empty": "had nothing readable without a browser"}  # fmt: skip


@dataclass
class Report:
    spoken: str
    screen: str
    level: str


def sure(d: Draft, found: Sequence[Fact], question: str) -> tuple[str, str]:
    """(high | medium | low, why). Worked out from the pages behind the answer; the model can only lower it."""
    own = [found[n - 1] for n in cited(d.answer, found)]
    sites = {f.page.domain for f in own if f.page.opened}
    sites |= {f.page.domain for f in found if f.page.opened and own and _same_item(d.answer, own, f)}
    where = shop(question)
    prices = prices_said(d.answer, question)
    if not sites:
        return "low", "I only saw search results, not the pages themselves"
    if shopping(question) and not prices:
        return "low", "I could not confirm its price"
    if where and not any(f.page.domain.endswith(where) and set(money(f.evidence)) & set(prices) for f in own):
        src = next((f.page for f in own if set(money(f.evidence)) & set(prices)), None)
        date = f", {src.date_kind} {src.published}," if src is not None and src.published else ""
        told = f"its price comes from {src.domain}{date} and" if src is not None else ""
        return (
            "low" if d.confidence == "low" else "medium",
            f"{told} I could not confirm it on {where} itself".strip(),
        )
    if len(sites) < 2:
        return "low" if d.confidence == "low" else "medium", "only one site backs it"
    level = {"low": "low", "medium": "medium"}.get(d.confidence, "high")
    return level, f"{len(sites)} sites back it"


SURE = {"high": "I'm fairly sure", "medium": "I'm only moderately sure", "low": "I'm not very sure"}
NO_PICK = "I could not settle on one answer that the pages I read really support."
LATE = "My model was too busy to finish reading and comparing in time, so I have no pick for you. You can ask me again."
SCREEN_TAIL = "The full findings are on screen."
NO_BUY = "I only look things up: I can't buy or order anything."


MOST_FINDINGS = 4
# a source's name was taken out and its preposition left: "was ranked 1 by, four outputs"
_LEFT_HANGING = re.compile(r"\b(?:by|from|of|with|to|than|and|or),", _FLAGS)


def _worth_showing(findings: Sequence[str], head: Sequence[str]) -> list[str]:
    """The findings that add something to the answer above them, at most four: a list that said the pick again and named
    seven products was no summary."""
    said = " ".join(head)
    out = [s for s in findings if not _LEFT_HANGING.search(s) and _share(s, said) < 0.6]
    return out[:MOST_FINDINGS]


def _say(s: str) -> str:
    return re.sub(r" ([.,;:!?])", r"\1", " ".join(_CITE.sub("", s).split()))


def compose(
    d: Draft,
    found: Sequence[Fact],
    unread: Sequence[tuple[str, str]],
    question: str,
    *,
    pages: int,
    searches: int,
    seconds: int,
    notes: Sequence[str] = (),
) -> Report:
    """`unread`: (site, reason) of the pages that could not be read; `pages`: how many were."""
    level, why = sure(d, found, question)
    order: list[str] = []
    by_url = {f.page.url: f.page for f in found}

    def renumber(s: str) -> str:
        def one(m: re.Match[str]) -> str:
            n = int(m.group(1))
            if not 1 <= n <= len(found):
                return ""
            url = found[n - 1].page.url
            if url not in order:
                order.append(url)
            return f"[{order.index(url) + 1}]"

        return re.sub(r"(\[\d+\])(?:\1)+", r"\1", _CITE.sub(one, s))

    where = shop(question)
    got = {f.page.domain for f in found if f.page.opened}
    # another page of the site was read: not worth a line, unless the site closed the door afterwards
    closed = {name: r for name, r in unread if name not in got or r == "check"}
    shut = [n for n in closed if where and n.endswith(where)]
    head = [s for s in (d.answer, d.why, d.alternative) if s] if d.answer else [LATE if d.late else NO_PICK]
    if d.answer:
        sure_line = f"{SURE[level]}: {why}."
    else:
        sure_line = "What I did find is on screen."
        level = "low"
    keep, room = {0}, SPOKEN_WORDS - 25 - len(head[0].split())
    for i in sorted(
        range(1, len(head)), reverse=True
    ):  # the alternative before the reason, when both do not fit
        if len(head[i].split()) <= room:
            keep.add(i)
            room -= len(head[i].split())
    spoken = [*notes, *(_say(head[i]) for i in sorted(keep))]
    if shut and shut[0] not in got and str(where) not in sure_line:  # said once; the reason is on screen
        spoken.append(
            f"{where} {REASONS.get(closed[shut[0]], REASONS['refused'])}, so I could not check it there."
        )
    spoken.append(sure_line)
    if d.answer:
        spoken.append(SCREEN_TAIL)

    out = [" ".join([*notes, *(renumber(s) for s in head)]), f"**How sure:** {sure_line}" if d.answer else ""]
    out = [x for x in out if x]
    shown = _worth_showing(d.findings, head if d.answer else [])
    if shown:
        out.append("**What I found**\n" + "\n".join(f"- {renumber(s)}" for s in shown))
    elif not d.answer and found:
        out.append(
            "**What the pages say**\n"
            + "\n".join(
                "- " + _MD.sub("", f.about) + ": " + renumber(_MD.sub("", f.text) + f" [{i}]")
                for i, f in enumerate(found[:8], 1)
            )
        )
    missing = [f"- {s}" for s in d.unknown]
    missing += [f"- {name}: {REASONS.get(r, REASONS['refused'])}." for name, r in sorted(closed.items())]
    if missing:
        out.append("**Could not be checked**\n" + "\n".join(missing))
    if order:
        rows = []
        for i, url in enumerate(order, 1):
            p = by_url[url]
            title = re.sub(r"[\[\]()<>*_`|]+", " ", p.title)
            title = "" if wsread.hostile(title) else " ".join(title.split())[:90]
            seen = "read just now" if p.opened else "search result text only, page not opened"
            date = f", {p.date_kind} {p.published}" if p.published else ""
            rows.append(f"- [{i}] [{p.domain}]({p.url}) {title} ({seen}{date})")
        out.append("**Sources**\n" + "\n".join(rows))
    s = "" if searches == 1 else "es"
    out.append(f"{searches} search{s}, {pages} pages read, {seconds} seconds. Prices and ratings change: check before you buy."
               if shopping(question) else f"{searches} search{s}, {pages} pages read, {seconds} seconds.")  # fmt: skip
    return Report(" ".join(spoken), "\n\n".join(out), level)
