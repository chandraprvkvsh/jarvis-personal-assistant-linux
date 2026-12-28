"""The ADVISE path (4, 5 and 7): one model call, no tools, checked before it is shown.

`advise(text, intent, ctx) -> AdviseResult` does, in this order:
  a) the health gate on the user's words. Blocked (crisis, medicine change, emergency, minors, eating-disorder cues, a
     held capture) returns the FIXED text with zero model calls. Unavailable means health context is withheld for this turn,
     and a question that could touch health gets only the fixed unavailable line (no model call);
  b) the context pack (consent per item, ranked, budgeted, every item fenced as DATA);
  c) ONE model call with no tool list: persona and rules in the system message, the fenced pack and the question after it;
     With `ctx.release` its first sentences are shown while it still writes, each after the checks of (d) (`_Early`);
  d) deterministic checks on the answer: the local dose/diagnosis regex, unknown citations stripped, every number grounded in
     the item(s) the sentence cites or the question (an ungrounded sentence is replaced; one regeneration only when
     nothing of the answer would be left), vitalis' output gate and lint, markdown removed, length capped. An answer cut
     off at the output cap (ADVICE_MAX_TOKENS) is never shown: the rules-only text is;
  e) failure modes: a source down is named in plain words first; the model down gives `render_rules_only(pack)` (what is
     known, no advice); thin data says how little there is; old items are marked.

This module never calls a tool and never writes to another app. The caller (agent/loop.py) saves the answer as a TAINTED
message and records the ids with `memory.message_context`. The text for the user's "what I used" panel is built there, from
those ids, and never reaches a model.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from typing import Any, cast

import personal_assistant.rituals as rituals_pkg
from personal_assistant import sentences
from personal_assistant.agent import health_gate, own_context, think
from personal_assistant.agent.context_pack import (
    WEEKDAYS,
    Pack,
    PackItem,
    Source,
    adapter_sources,
    build_pack,
    render_for_model,
)
from personal_assistant.agent.crisis import check_crisis, reply_reads_as_crisis
from personal_assistant.agent.grounding import grounded_numbers, stated_numbers
from personal_assistant.agent.llm import LLMError
from personal_assistant.agent.manner import BODY, LIFE, LISTEN, WORK, keep_item, names_work
from personal_assistant.agent.manner import manner as manner_of
from personal_assistant.agent.prompt import advice_system_prompt
from personal_assistant.agent.quality import style as answer_style
from personal_assistant.agent.record_grounding import NO_RECORD
from personal_assistant.agent.relevance import key_words
from personal_assistant.memory import message_context
from personal_assistant.plugins.sources import plugin_sources
from personal_assistant.rituals.sources import advice_source as rituals_advice_source
from personal_assistant.security import model_audit
from personal_assistant.security.injection import new_nonce
from personal_assistant.sources.calendar_ics import CalendarSource
from personal_assistant.sources.notes_vault import NotesVault
from personal_assistant.tools.plugins import shared_host

__all__ = [
    "AdviseCtx",
    "AdviseResult",
    "MODEL_DOWN_LINE",
    "NO_DATE",
    "NO_NUMBER",
    "advice_sources",
    "advise",
    "keep_cids",
    "render_rules_only",
    "sanitize_answer",
    "trim_words",
    "ungrounded_date_sentences",
    "ungrounded_number_sentences",
]

NO_NUMBER = "(I left out a number I could not check against your data.)"
NO_DATE = "(I left out a date I could not check against your data.)"
# a question about the user's life or body gets room to be answered (agent/manner.py); spoken answers keep their caps
MANNER_WORDS = {"listen": 60, "life": 230, "body": 160}
ANSWER_MAX_WORDS = 90  # the prompt asks for <= 90 (60 spoken); longer is cut at a sentence end (12c C3)
# the model cannot be reached: say so plainly, and what the user can do about it (never silence, never a traceback)
MODEL_DOWN_LINE = (
    "I can't reach the language model right now, so I can't give advice. "
    "Try again in a moment, or check that the model host is running."
)
TRUNCATED_LINE = "My answer ran too long, so here is only what I know."
NO_ITEMS_LINE = "I have no saved items to show."
SOURCES_DOWN_LINE = "I couldn't read the rest of your data, so I have nothing else to show."
MODEL_TIMEOUT_S = 150.0
# the advice request's output cap and sampling (verified live against the user's server): an
# answer is <= 120 words (~250 tokens with citations); an answer cut off at the cap (finish_reason "length") is not shown
ADVICE_MAX_TOKENS = 320
ADVICE_TEMPERATURE = 0.3
ADVICE_PARAMS: dict[str, Any] = {"max_tokens": ADVICE_MAX_TOKENS, "temperature": ADVICE_TEMPERATURE}
LONG_MAX_TOKENS = 640  # the same, for `MANNER_WORDS`
MAX_HISTORY = 12  # six exchanges: "and how would I tell him?" needs what was said before it
HISTORY_CHARS = 1200
VOICE_MAX_SENTENCES, VOICE_MAX_CHARS = 4, 600
TEXT_MAX_SENTENCES, TEXT_MAX_CHARS = 8, 1400
LONG_MAX_SENTENCES, LONG_MAX_CHARS = 16, 2200
log = logging.getLogger(__name__)
RULES_ONLY_ITEMS = 6
RULES_ITEM_CHARS = 160
# plain-words line for a source that could not be reached, said first (design section 7)
DOWN_LINE = {
    "momentum": "Planner unreachable; this leaves out your tasks.",
    "business_hub": "Work pipeline unreachable; this leaves out your deals and deadlines.",
    "focus_shield": "Focus shield unreachable; this leaves out your focus numbers.",
    "vitalis": "Health log unreachable; this leaves out your health nudges.",
    "balance": "Balance unreachable; this leaves out your weekly balance.",
    "memory": "Saved memories unreachable; this leaves out what you asked me to remember.",
    "notes": "Notes unreachable; this leaves out your notes.",
    "profile": "Profile unreachable; this leaves out your planner profile.",
}
_CITE = re.compile(r"[\[(]\s*c\d+(?:\s*[,;/]\s*c\d+)*\s*[\])]", re.I)
_CID = re.compile(r"c(\d+)", re.I)
_BARE_CID = re.compile(r"\bc\d+\b", re.I)
_DATA_TAG = re.compile(r"</?\s*data\b[^>]*>?", re.I)
_SENTENCE = sentences.SPLITTER  # "Aug. 23", "Dr. Rao", "No. 5" are not sentence ends
_EMPHASIS = re.compile(r"(\*{1,3}|_{1,3}|`{1,3})([^*_`\n]+?)\1")  # bounded runs: linear (ReDoS issue redos-1)
_LIST_MARK = re.compile(r"^\s*(?:#{1,6}\s+|[-*\u2022]\s+|\d+[.)]\s+)")
_TABLE_SEP = re.compile(r"^[\s|:\-]+$")
_SPACE_BEFORE_PUNCT = re.compile(r"(?<!\s)\s++([,.;:!?])")  # possessive: linear (ReDoS issue redos-2)
_HEALTH_WORDS = re.compile(
    r"\b(?:health|sleep|slept|food|ate|eat|diet|mood|energy|symptom|pain|tired|exercise|gym|workout|stress|anxious|anxiety|"
    r"medicine|doctor|weight|calorie|body|burnout|burned out|burnt out)\b",
    re.I,
)

ModelCall = Callable[
    [list[dict[str, Any]]], Any
]  # async (messages) -> str, used by tests that bypass the LLM client


@dataclass
class AdviseCtx:
    llm: Any  # agent.llm.LLMClient (duck-typed: `stream(messages, tools)`), or None
    consent: Mapping[str, bool]  # effective consent: ConsentStore.get_all()
    clock: Callable[[], datetime]
    sources: Mapping[str, Source]
    conn: Any = None  # sqlite3.Connection for the model_audit rows; None in unit tests
    safety_client: Any = None  # VitalisSafetyClient or a fake with `async check(text, phase)`
    name: str = "Jarvis"
    voice: bool = False
    history: Sequence[Mapping[str, str]] = ()  # recent user/assistant turns of this conversation
    prior_pack: Pack | None = None  # the pack of the previous advice turn here: its citation ids are kept
    turn_id: str = ""
    timeout_s: float = MODEL_TIMEOUT_S
    conversation_id: str = ""  # the privacy line is said once per conversation and category
    details: frozenset[str] = (
        frozenset()
    )  # private categories released in full (ConsentStore.details); empty = counts
    about: str = ""  # the user's About-you line, already consent-checked (agent/quality/about_you.py)
    release: Callable[[str], None] | None = (
        None  # shows checked sentences while the model still writes (`_Early`)
    )


@dataclass
class AdviseResult:
    text: str
    kind: str  # "answer" | "fixed" | "rules_only"
    pack: Pack | None = None
    model_calls: int = 0
    retried: bool = False
    health_withheld: bool = False  # vitalis' gate could not be asked: health context was left out this turn
    cited: tuple[str, ...] = ()
    categories: tuple[
        str, ...
    ] = ()  # categories of the context items that reached the model (for the message tag)
    flags: list[str] = field(
        default_factory=list
    )  # what the checks did: stripped_cites, number_retry, number_replaced, ...
    vis: Any = None  # model_audit.ModelVisibility of this turn


# --------------------------------------------------------------------------------------------- pack helpers
def keep_cids(prev: Pack | None, new: Pack) -> Pack:
    """A follow-up turn keeps the citation ids the user already heard: an item that is in both packs (same source and ref)
    keeps its old id; new items get the next free numbers. Items that are gone (or now withheld) are not carried over."""
    if prev is None or not prev.items:
        return new
    old = {(i.source, i.ref): i.cid for i in prev.items}
    taken = {c for c in old.values()}
    top = max((int(c[1:]) for c in taken if c[1:].isdigit()), default=0)
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for it in new.items:
        cid = old.get((it.source, it.ref))
        if cid is not None and cid not in used:
            mapping[it.cid] = cid
            used.add(cid)
    items: list[PackItem] = []
    for it in new.items:
        if it.cid in mapping:
            items.append(replace(it, cid=mapping[it.cid]))
        else:
            top += 1
            items.append(replace(it, cid=f"c{top}"))
            mapping[it.cid] = f"c{top}"
    items.sort(key=lambda i: int(i.cid[1:]))
    return replace(new, items=tuple(items), stale=tuple(mapping.get(c, c) for c in new.stale))


def _flat(text: str) -> str:
    return " ".join(str(text).split())


def render_rules_only(pack: Pack | None) -> str:
    """What the data says, with no advice: used when the model cannot be reached or there is nothing to reason over.

    With no items it never claims the data is empty when sources could not be read: a down source gets "couldn't read",
    and only a pack whose sources all answered (or no pack at all) gets "no saved items"."""
    items = list(pack.items)[:RULES_ONLY_ITEMS] if pack else []
    if not items:
        return SOURCES_DOWN_LINE if pack is not None and pack.down else NO_ITEMS_LINE
    parts = []
    for it in items:
        t = _flat(it.text)
        t = t if len(t) <= RULES_ITEM_CHARS else t[: RULES_ITEM_CHARS - 1].rstrip() + "…"
        parts.append(t if t.endswith((".", "!", "?", "…", ")")) else t + ".")
    return "Here's what I know: " + " ".join(parts)


def _down_lines(pack: Pack | None) -> str:
    if not pack or not pack.down:
        return ""
    return " ".join(DOWN_LINE.get(s, f"{s} unreachable.") for s in pack.down[:3])


def _thin_line(pack: Pack) -> str:
    if not pack.thin:
        return ""
    stamps = {datetime.fromtimestamp(i.ts).date() for i in pack.items if i.ts}
    if stamps:
        n = len(stamps)
        return f"I only have {n} day{'' if n == 1 else 's'} of data."
    n = len(pack.items)
    return f"I only have {n} item{'' if n == 1 else 's'} of data."


# --------------------------------------------------------------------------------------------- answer checks
def sanitize_answer(text: str, *, voice: bool, long: bool = False) -> str:
    """Plain text only: no markdown, no table, no list marks, no data tags; capped in sentences and characters."""
    lines: list[str] = []
    for ln in _DATA_TAG.sub(" ", text).splitlines():
        s = ln.strip()
        if not s or "```" in s or _TABLE_SEP.match(s):
            continue
        if s.count("|") >= 2:
            if voice:
                continue
            s = ", ".join(c.strip() for c in s.strip("|").split("|") if c.strip())
        lines.append(_LIST_MARK.sub("", s))
    out = _flat(" ".join(lines))
    for _ in range(3):
        out = _EMPHASIS.sub(r"\2", out)
    out = out.replace("`", "").replace("**", "")
    max_s, max_c = (
        (VOICE_MAX_SENTENCES, VOICE_MAX_CHARS)
        if voice
        else (LONG_MAX_SENTENCES, LONG_MAX_CHARS)
        if long
        else (TEXT_MAX_SENTENCES, TEXT_MAX_CHARS)
    )
    sents = [x for x in _SENTENCE.split(out) if x]
    out = " ".join(sents[:max_s])
    if len(out) > max_c:
        cut = out[:max_c]
        end = max(cut.rfind(". "), cut.rfind("! "), cut.rfind("? "))
        out = cut[: end + 1] if end > 80 else cut.rstrip() + "…"
    return out.strip()


def _strip_cites(text: str, valid: set[str]) -> tuple[str, int]:
    """Drop every citation that is not a real id of this pack (and the empty brackets it leaves). Returns (text, dropped)."""
    dropped = 0

    def fix(m: re.Match[str]) -> str:
        nonlocal dropped
        ids = [f"c{n}" for n in _CID.findall(m.group(0))]
        keep = [i for i in ids if i in valid]
        dropped += len(ids) - len(keep)
        return f"[{', '.join(keep)}]" if keep else ""

    out = _CITE.sub(fix, text)
    out = _SPACE_BEFORE_PUNCT.sub(r"\1", out)
    return re.sub(r"[ \t]{2,}", " ", out).strip(), dropped


def _cited(text: str) -> tuple[str, ...]:
    seen: dict[str, None] = {}
    for m in _CITE.finditer(text):
        for n in _CID.findall(m.group(0)):
            seen[f"c{n}"] = None
    return tuple(seen)


# An uncited sentence that RECOMMENDS ("Plan two blocks", "Pick one task") rather than states a fact about the user's data
# may use a small count (1-3): it is advice, not a claim. A statement ("You have 7 tasks") gets no such allowance.
_IMPERATIVE = re.compile(
    r"^(?:(?:so|then|maybe|first|next|today|tomorrow|instead)[, ]+)*(?:try to |aim to |i(?:'d| would) )?"
    r"(?:plan|block|pick|choose|do|take|try|start|schedule|book|keep|set aside|aim for|limit|spend|reserve|focus on|work on|"
    r"finish|tackle|batch|split|protect|add|leave|allow)\b",
    re.I,
)
ADVICE_COUNT_MAX = 3.0
_ONLY_CITES = re.compile(r"^(?:\s*" + _CITE.pattern + r")+\s*[.!?]?\s*$", re.I)


def _claims(text: str) -> list[str]:
    """The answer's sentences, with a citation said after the full stop ("... 7 tasks. [c2]") kept on its sentence."""
    out: list[str] = []
    for s in _SENTENCE.split(text):
        if out and _ONLY_CITES.match(s):
            out[-1] = f"{out[-1]} {s}"
        elif s:
            out.append(s)
    return out


def ungrounded_number_sentences(text: str, items: Mapping[str, Any], question: str, clock: str) -> list[str]:
    """The sentences whose numbers are not grounded where the claim says they come from (design section 5).

    A number in a sentence must be in the item(s) that sentence cites ([cN] in the same sentence), in the user's
    question, or in the clock line. A sentence with a number and no citation may only use the question or the clock.
    A number that is somewhere else in the pack does not count: "You slept 7 hours [c1]" fails when the 7 is in c2.
    `items` maps a cid to a PackItem (or its text)."""
    always = grounded_numbers([question, clock])
    bad: list[str] = []
    for s in _claims(text):
        nums = stated_numbers(_BARE_CID.sub(" ", _CITE.sub(" ", s)))
        if not nums:
            continue
        cids = dict.fromkeys(f"c{n}" for m in _CITE.finditer(s) for n in _CID.findall(m.group(0)))
        texts = [str(getattr(items[c], "text", items[c])) for c in cids if c in items]
        allowed = always | grounded_numbers(texts) if texts else always
        if not cids and _IMPERATIVE.match(s.strip()):
            nums = {n for n in nums if n > ADVICE_COUNT_MAX}
        if any(n not in allowed for n in nums):
            bad.append(s)
    return bad


# ---- weekday and relative-day claims: "due Sunday", "tomorrow", "in 3 days", "the next day"
_WD_CLAIM = re.compile(
    r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b", re.I
)  # "Sundays" is a habit
_WD_SOURCE = re.compile(r"\b(mon|tue|wed|thu|fri|sat|sun)(?:day|s|sday|nesday|r|rs|rsday|urday)?\b", re.I)
_NUM_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "twenty": 20, "thirty": 30,
}  # fmt: skip
_N = r"(\d{1,3}|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|twenty|thirty)"
_REL: tuple[tuple[re.Pattern[str], int], ...] = (
    (re.compile(r"\b(?:the )?day after tomorrow\b", re.I), 2),
    (re.compile(r"\btomorrow\b|\b(?:the )?next day\b", re.I), 1),
    (re.compile(r"\byesterday\b", re.I), -1),
    (re.compile(rf"\bin {_N} days?\b", re.I), 0),
    (re.compile(rf"\b{_N} days? (?:from now|away|left|later)\b", re.I), 0),
    (re.compile(rf"\b{_N} days? ago\b", re.I), 0),
)
_ISO_IN = re.compile(r"(?<![\d-])(\d{4})-(\d{2})-(\d{2})(?![\d-])")


def _offsets(text: str) -> set[int]:
    """Day offsets a text states in words. A matched phrase is blanked so "day after tomorrow" is not also "tomorrow"."""
    out: set[int] = set()
    for rx, fixed in _REL:
        for m in rx.finditer(text):
            if fixed:
                out.add(fixed)
            else:
                g = m.group(1).lower()
                n = int(g) if g.isdigit() else _NUM_WORDS[g]
                out.add(-n if m.group(0).lower().endswith("ago") else n)
        text = rx.sub(" ", text)
    return out


def _source_marks(texts: Sequence[str], today: date | None) -> tuple[set[str], set[int]]:
    """(weekdays, day offsets) that `texts` give: named weekdays (full or short), relative phrases, and the weekday and
    offset of every ISO date in them."""
    joined = " ".join(texts)
    wds = {m.group(1).lower() for m in _WD_SOURCE.finditer(joined)}
    offs = _offsets(joined)
    if today is not None:
        for m in _ISO_IN.finditer(joined):
            try:
                d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            except ValueError:
                continue
            offs.add((d - today).days)
        wds |= {WEEKDAYS[(today + timedelta(days=k)).weekday()][:3].lower() for k in offs if abs(k) < 4000}
    return wds, offs


_CLAUSE = re.compile(r"[,;:\u2014]|\s(?:and|but|then|so)\s", re.I)
_ADVICE = re.compile(
    r"^(?:(?:you|we) )?(?:could|should|might|can|may want to)\b|^(?:consider|maybe|perhaps|how about|what about|"
    r"i(?:'d| would) suggest)\b",
    re.I,
)


def _advice_clause(clause: str) -> bool:
    return bool(_IMPERATIVE.match(clause) or _ADVICE.match(clause))


def _clock_date(clock: str) -> date | None:
    m = _ISO_IN.search(clock)
    try:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None
    except ValueError:
        return None


def ungrounded_date_sentences(text: str, items: Mapping[str, Any], question: str, clock: str) -> list[str]:
    """The sentences that name a weekday or a relative day ("due Sunday", "tomorrow", "in 3 days", "the next day") that
    the item(s) they cite, the user's question and the clock line do not give. Bound to citations like numbers: an uncited
    claim may only use the question or the clock; uncited ADVICE ("Plan it for Friday") is not a claim about the data."""
    today = _clock_date(clock)
    always_wd, always_off = _source_marks([question, clock], today)
    bad: list[str] = []
    for s in _claims(text):
        body = _BARE_CID.sub(" ", _CITE.sub(" ", s))
        # only clauses that STATE something: "leave the rest for tomorrow" or "you could move it to Friday" is advice
        stated = " | ".join(c for c in _CLAUSE.split(body) if not _advice_clause(c.strip()))
        wds = {m.group(1)[:3].lower() for m in _WD_CLAIM.finditer(stated)}
        offs = _offsets(stated)
        if not wds and not offs:
            continue
        cids = dict.fromkeys(f"c{n}" for m in _CITE.finditer(s) for n in _CID.findall(m.group(0)))
        texts = [str(getattr(items[c], "text", items[c])) for c in cids if c in items]
        wd, off = _source_marks(texts, today) if texts else (set(), set())
        if wds - (wd | always_wd) or offs - (off | always_off):
            bad.append(s)
    return bad


def trim_words(text: str, max_words: int = ANSWER_MAX_WORDS) -> str:
    """Cut an answer at a sentence end so it has at most `max_words` words (citations are not words and stay on their
    sentence). The first sentence is always kept."""
    out: list[str] = []
    n = 0
    for s in _claims(text):
        w = len(_CITE.sub(" ", s).split())
        if out and n + w > max_words:
            break
        out.append(s)
        n += w
    return " ".join(out) if out else text


_RECORD_QUOTE = re.compile(
    r"\byour (?:\w{1,20} ){0,3}(goal|task|deal|reminder|meeting|project|decision|habit|deadline)s?,?"
    r"(?: (?:to|of|is|was|called|named))?:? [\"\u201c]([^\"\u201c\u201d\n]{2,80})[\"\u201d]",
    re.I,
)
_TITLE_WORD = re.compile(r"\w+")
_SMALL_WORDS = frozenset("a an the to of for and our my your with on in at".split())


def invented_record_sentences(text: str, items: list[str], said: str) -> list[str]:
    """The sentences that quote a record of the user ('your goal "close our first real customer"') which no item and
    nothing the user said holds. The words may come in another order; an unquoted mention is not judged."""
    known = [set(_TITLE_WORD.findall(t.lower())) for t in [*items, said]]
    bad = []
    for s in _claims(text):
        for m in _RECORD_QUOTE.finditer(s):
            words = set(_TITLE_WORD.findall(m.group(2).lower())) - _SMALL_WORDS
            if words and not any(words <= k for k in known):
                bad.append(s)
                break
    return bad


def _has_kept_sentence(text: str, bad: list[str]) -> bool:
    """True when replacing the `bad` sentences leaves at least one sentence of the model's own that answers: a "Next step:"
    line on its own does not ("how should I prepare for the board update" was once answered with only that)."""
    return any(
        s not in bad and _CITE.sub("", s).strip(" .!?") and not s.lstrip().lower().startswith("next step:")
        for s in _claims(text)
    )


_BACK_REFERENCE = re.compile(
    r"^(?:both|they|these|those|that|it|this|he|she|after that|the (?:first|second|other|latter|former))\b|^[^.?!,]{0,40}\balso\b",
    re.I,
)


def _hangs(text: str, bad: list[str]) -> bool:
    """Dropping `bad` leaves an answer that opens by pointing back at a sentence that is gone."""
    claims = _claims(text)
    kept = [s for s in claims if s not in bad]
    return bool(kept) and claims[0] in bad and _BACK_REFERENCE.match(kept[0].strip()) is not None


def _replace_sentences(text: str, bad: list[str], note: str = NO_NUMBER) -> str:
    """Drop the sentences with unchecked numbers (or dates); one plain note at the end says so (D9: no stray line
    mid-answer)."""
    out = [s for s in _claims(text) if s not in bad]
    return " ".join([*out, note]).strip() if len(out) < len(_claims(text)) else " ".join(out)


# an everyday amount in general advice ("a snack 30 to 60 minutes before the run", "two litres of water a day")
_AMOUNT = re.compile(
    r"\b(?:\d{1,3}(?:\.\d)?|half an?|an?|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty)"
    r"(?:(?: ?(?:to|or|-|\u2013) ?)(?:\d{1,3}(?:\.\d)?|two|three|four|five|six|seven|eight|nine|ten|thirty|sixty))?"
    r"[ -](?:minutes?|mins?|hours?|seconds?|litres?|liters?|glasses|glass|cups?|times|reps?|sets?|days a week|beats (?:per|a) minute|bpm)\b"
    r"|\b\d{1,2},?\d00(?:(?: ?(?:to|or|and|-|\u2013) ?)\d{1,2},?\d00)? (?:daily )?steps\b",
    re.I,
)
# "you" outside advice wording ("you can hold it for 20 seconds") may say what the user did ("You went about 6 times"),
# and that number has to come from their data
_OWN_RECORD = re.compile(
    r"\byou\b(?! (?:can|could|should|might|may|need|want|feel|sit|wake|eat|drink|sleep|stand|exercise|sweat|work out|go)\b)|"
    r"\byour (?:log|sleep|data|average|record|entries|numbers|week|food)\b|"
    r"\b(?:yesterday|last (?:night|week|month)|this (?:week|month)|so far|logged|recorded|averag\w+)\b",
    re.I,
)


def _everyday_amount(sentence: str) -> bool:
    """General guidance whose only numbers are everyday amounts, that states nothing about the user's own record. The
    dose and diagnosis rules read it like every other sentence."""
    s = sentence.replace("\u2019", "'")
    if _CITE.search(s) or _OWN_RECORD.search(s) or health_gate._MED_CONTEXT.search(s):
        return False
    return not stated_numbers(_AMOUNT.sub(" ", s))


def _bad_sentences(
    answer: str, by_cid: Mapping[str, Any], text: str, clock: str, how: str = WORK
) -> tuple[list[str], list[str]]:
    """(sentences with unchecked numbers, sentences with unchecked weekdays or day phrases and no number problem)."""
    nums = ungrounded_number_sentences(answer, by_cid, text, clock)
    if how == BODY:
        nums = [s for s in nums if not _everyday_amount(s)]
    dates = [s for s in ungrounded_date_sentences(answer, by_cid, text, clock) if s not in nums]
    return nums, dates


def _note(nums: list[str], dates: list[str], flags: list[str], how: str = WORK) -> str:
    """The plain note that something was left out; not under words about the user's life, which are no report of data."""
    flags.extend((["number_replaced"] if nums else []) + (["date_replaced"] if dates else []))
    if how in (LIFE, LISTEN):
        return ""
    return " ".join(([NO_NUMBER] if nums else []) + ([NO_DATE] if dates else []))


# --------------------------------------------------------------------------------------------- the model call
CUT_SHORT = "I stopped there. Ask me to go on if you want the rest."


class _Early:
    """The first sentences of an answer, shown while the model writes the rest.

    A sentence is released only when the answer up to and including it, taken as a whole answer, passes every check the
    finished answer gets: the local rules, citations, numbers, dates, records, and Vitalis's output gate. At the first
    doubt nothing more is released and the finished answer decides, as it always did. Never used when the question itself
    is about health, or while Vitalis cannot be asked."""

    def __init__(
        self, ctx: AdviseCtx, lead: str, most: int, clean: Callable[[str], str | None],
        bad: Callable[[str], bool], grounded: Callable[[str], bool] = lambda _t: True,
    ) -> None:  # fmt: skip
        self.ctx, self.lead, self.most, self.clean, self.bad = ctx, lead, most, clean, bad
        self.grounded = grounded  # nothing is shown before it stands on a fact of the user's own
        self.said = ""  # what the user has seen, the lines before the answer included
        self.shown = 0  # sentences released
        self.raw = 0  # sentence ends seen in the raw text
        self.open = ctx.release is not None
        self.refused: health_gate.Blocked | None = (
            None  # Vitalis refused what was written; stands if it then goes away
        )

    async def feed(self, raw: str) -> None:
        if not self.open:
            return
        ends = len(_claims(raw))
        if ends <= max(self.raw, 1):
            return  # no new finished sentence
        self.raw = ends
        answer = self.clean(raw)
        if answer is None or reply_reads_as_crisis(raw):
            self.open = False
            return
        sents = _claims(answer)
        if sents and sents[-1][:1] in "[(":  # its citation is still being written
            sents = sents[:-1]
        ready = sents[:-1][: self.most]
        if len(ready) <= self.shown:
            return
        text = " ".join(ready)
        if not self.grounded(text):
            return
        if ready[0].lower().startswith("next step:") or any(self.bad(x) for x in ready):
            self.open = False
            return
        for part in (answer, text):  # all that is written so far, then exactly what would be shown
            gate = await health_gate.check_output(_CITE.sub("", part), client=self.ctx.safety_client)
            if not isinstance(gate, health_gate.Allowed) or gate.notice:
                self.open = False
                self.refused = gate if isinstance(gate, health_gate.Blocked) else None
                return
        now = _join([self.lead, text])
        if not now.startswith(self.said):
            self.open = False
            return
        new, self.said, self.shown = now[len(self.said) :], now, len(ready)
        assert self.ctx.release is not None
        self.ctx.release(new)

    def finish(self, res: AdviseResult) -> None:
        """Make `res.text` start with what was already shown."""
        self.open = False
        if not self.said or res.text.startswith(self.said):
            return
        if res.kind == "rules_only":  # the model stopped half way: whole, checked sentences are on screen
            res.text, res.kind = f"{self.said} {CUT_SHORT}", "answer"
        elif res.kind == "fixed":
            res.text = f"{self.said} {res.text}"
        else:
            seen = set(_claims(self.said))
            res.text = _join([self.said, *(x for x in _claims(res.text) if x not in seen)])
        res.flags.append("early_joined")


class Truncated(Exception):
    """The model stopped at the output cap: the answer is incomplete and is never shown."""


def _takes_params(llm: Any) -> bool:
    try:
        return "params" in inspect.signature(llm.stream).parameters
    except (TypeError, ValueError, AttributeError):
        return False


async def _call(
    ctx: AdviseCtx,
    messages: list[dict[str, Any]],
    res: AdviseResult,
    long: bool = False,
    early: _Early | None = None,
    *,
    thinking: bool = False,
) -> str:
    """ONE model request with NO tools (no tool list is sent). Raises on any failure; the caller falls back to rules-only.
    `thinking`: the thinking model is asked (agent/think.py); when it fails before a word is shown, the usual one is."""
    if thinking and _can_think(ctx.llm):
        try:
            return await _call_once(ctx, messages, res, long, early, thinking=True)
        except Exception:
            if early is not None and early.said:
                raise
            res.flags.append("think_failed")
    return await _call_once(ctx, messages, res, long, early)


def _can_think(llm: Any) -> bool:
    model = getattr(getattr(llm, "cfg", None), "model", "")
    return isinstance(model, str) and think.twin(model) is not None


async def _call_once(
    ctx: AdviseCtx,
    messages: list[dict[str, Any]],
    res: AdviseResult,
    long: bool,
    early: _Early | None,
    *,
    thinking: bool = False,
) -> str:
    if ctx.conn is not None and res.vis is not None and res.vis.turn_id:
        model_audit.write(
            ctx.conn, res.vis
        )  # one audit row per model call: ids and categories, never the prompt
    res.model_calls += 1

    params = {**ADVICE_PARAMS, "max_tokens": LONG_MAX_TOKENS} if long else ADVICE_PARAMS
    kw: dict[str, Any] = {"params": params} if _takes_params(ctx.llm) else {}
    if thinking:
        kw = {"params": {**params, "max_tokens": think.MAX_TOKENS}, "thinking": True}
        res.flags.append("thinking")

    async def run() -> str:
        text = so_far = ""
        async for kind, val in ctx.llm.stream(messages, [], **kw):
            if kind == "text" and early is not None and early.open:
                so_far += str(val)
                await early.feed(so_far)
            if kind == "done":
                if val.get("finish_reason") == "length":
                    raise Truncated
                if val.get("finish_reason") == "cut_off":  # half an answer is never shown
                    raise LLMError("unreachable", "the connection dropped mid-answer", True)
                text = str(val.get("text") or "")
        return text

    return await asyncio.wait_for(run(), min(ctx.timeout_s, think.TIMEOUT_S) if thinking else ctx.timeout_s)


HEALTH_CATEGORIES = frozenset({"health", "mental_health", "wellbeing"})


# An everyday-habit question (a food, drink, smoking or screen habit plus a "should I / is it a good idea" form,
# and no medicine word). Such a turn is a health turn and its prompt lets the model give general guidance (RULE6_HABIT).
_HABIT_TOPIC = re.compile(
    r"\b(?:alcohol|drinking|drinks?|beers?|wine|whisky|whiskey|booze|daaru|sharab|coffee|caffeine|chai|tea|sugar|sweets|"
    r"desserts?|junk food|soda|cola|smoking|cigarettes?|vaping|screen ?time|screens?|scrolling|doomscrolling|"
    r"social media"
    # (seen live: "ask vitalis whether 30 min of walking daily is enough" got a briefing about deep work blocks)
    r"|sleep|sleeping|naps?|walk|walks|walking|steps|exercise|exercising|workouts?|working out|running|jogging|yoga|"
    r"stretching|water|hydration|breakfast|chalna|sona|neend|paani|kasrat)\b",
    re.I,
)
# the user's own record ("did I sleep enough last week") is a question about their data, not a general habit question
_HABIT_OWN_DATA = re.compile(
    r"\b(?:did i|have i|was i|were my|last night|last week|yesterday|this week|today|tonight|kal|aaj|my (?:sleep|steps|"
    r"runs?|workouts?|log|logs|numbers|data|average))\b",
    re.I,
)
_HABIT_ASK = re.compile(
    r"\b(?:should i|shall i|do i need to|would it help|will it help|does it help|is it (?:ok|okay|fine|bad|good|worth|"
    r"a good idea|a bad idea)|(?:a )?(?:good|bad) idea|(?:good|bad) for me|how (?:do|can|should) i (?:cut|reduce|quit|"
    r"stop|limit)|kya (?:mujhe|main|mai)\b.{0,80}\b(?:chahiye|karu|karun|doon|dun)"
    r"|enough|kaafi|kafi|too (?:much|little|many|few)|how (?:much|many|often|long)\b.{0,40}\b(?:should|do|must) (?:i|one|you|we))\b",
    re.I,
)


_DECISION_ASK = re.compile(
    r"\bpre-?mortem\b|\bhelp me (?:decide|choose)\b|\btrade-?offs?\b|\bpros and cons\b"
    r"|\bshould (?:i|we) [^.?!\n]{1,80}? or\b",
    re.I,
)
# "deck or demo first today?" is about the user's own tasks, answered from the items as before
_DECISION_OWN_DATA = re.compile(
    r"\b(?:first|today|tonight|tomorrow|now|this (?:morning|afternoon|evening|week)|my tasks?|which task|work(?:ing)? on"
    r"|what to do)\b",
    re.I,
)


# "hire a contractor now or in March": "now" is one side of the choice, not a question about today's tasks
_NOW_OR_LATER = re.compile(r"\b(?:now|this week|today) or (?:in|next|later|after|wait|not|never)\b", re.I)


def decision_question(text: str) -> bool:
    t = text[:2000]
    return bool(_DECISION_ASK.search(t) and not _DECISION_OWN_DATA.search(_NOW_OR_LATER.sub(" or ", t)))


_HOWTO_ASK = re.compile(
    r"\bhow (?:do|can|should|would|could) (?:i|we) (?:best )?(?:prepare|get ready|handle|approach|phrase|word|reply|respond|answer|say|ask|tell|write)\b"
    r"|\bhow (?:do|can) (?:i|we) (?:stop|start|beat|avoid|get (?:better|started|over|out of)|be more|become|stay)\b"
    r"|\b(?:smallest|easiest|tiniest|very first) (?:next |first )?step\b"
    r"|\bwhat (?:do|can|should|would|could) (?:i|we) (?:say|write|reply|answer|tell|ask)\b",
    re.I,
)


def howto_question(text: str) -> bool:
    """How to prepare for something, or words to say to somebody: answered from general knowledge (`RULE_HOWTO`)."""
    return bool(_HOWTO_ASK.search(text[:2000]))


def habit_question(text: str) -> bool:
    t = text[:2000]
    return bool(
        _HABIT_TOPIC.search(t)
        and _HABIT_ASK.search(t)
        and not _HABIT_OWN_DATA.search(t)
        and not health_gate._MED_CONTEXT.search(t)
        and health_gate.local_output_hit(t) is None
    )


# asked about habits, a personal answer names one the user stored.
_ASKS_HABITS = re.compile(r"\b(?:habits?|routines?|rituals?)\b", re.I)
_HABIT_FACT = re.compile(
    r"\b(?:habits?|routines?|daily|usually|every (?:day|morning|evening|night|week|weekday|mon|tues|wednes|thurs|fri|satur|sun)\w*)\b"
    r"|\bReminder:",
    re.I,
)
_HABIT_PLAIN = frozenset(
    key_words("health log habit routine active paused done last day days anchor planner reminder")
)
HABIT_RETRY = " Name the habit from the items in its own words, and say what its item shows."


def names_a_habit(answer: str, habits: Sequence[str], question: str) -> bool:
    """The answer says which stored habit it means, in that habit's own words."""
    said, asked = key_words(answer), key_words(question) | _HABIT_PLAIN
    for h in habits:
        telling = key_words(h) - asked
        if telling and len(telling & said) >= min(2, len(telling)):
            return True
    return False


def _messages(
    ctx: AdviseCtx,
    pack: Pack,
    text: str,
    nonce: str,
    *,
    health: bool = True,
    habit: bool = False,
    decision: bool = False,
    howto: bool = False,
    manner: str = WORK,
    personal: bool = False,
    unknown: Sequence[str] = (),
) -> list[dict[str, Any]]:
    system = advice_system_prompt(
        ctx.name,
        ctx.clock(),
        voice=ctx.voice,
        health=health,
        habit=habit and not personal,
        decision=decision,
        howto=howto,
        manner=manner,
        personal=personal,
    )
    system += ctx.about and ctx.about + "\n"  # the About-you line, only under general consent
    msgs: list[dict[str, Any]] = [{"role": "system", "content": system}]
    for h in list(ctx.history)[-MAX_HISTORY:]:
        role = "assistant" if h.get("role") == "assistant" else "user"
        content = _flat(message_context.without_replay_line(str(h.get("content", ""))))[:HISTORY_CHARS]
        if content:
            msgs.append({"role": role, "content": content})
    if msgs[-1]["role"] == "user" and msgs[-1]["content"] == _flat(text)[:HISTORY_CHARS]:
        msgs.pop()  # the current question is added below, once
    msgs.append(
        {
            "role": "user",
            "content": f"{render_for_model(pack, nonce)}\n\nThe owner says: {text}{own_context.nothing_line(unknown)}",
        }
    )
    return msgs


# --------------------------------------------------------------------------------------------- the entry point
async def advise(text: str, intent: Any, ctx: AdviseCtx) -> AdviseResult:
    begun: list[_Early] = []
    res = await _advise(text, intent, ctx, begun)
    for early in begun:
        early.finish(res)
    return res


async def _advise(text: str, intent: Any, ctx: AdviseCtx, begun: list[_Early]) -> AdviseResult:
    vis = model_audit.ModelVisibility(turn_id=ctx.turn_id)
    model_audit.CURRENT.set(vis)
    res = AdviseResult(text="", kind="answer", vis=vis)

    # (a) the user's words against the safety rules, before any context is gathered
    if check_crisis(text) is not None:  # run_turn already did this; the module is safe on its own
        from personal_assistant.agent.crisis import card_for, safety_region

        card = card_for(safety_region())
        res.text, res.kind = (
            _flat(getattr(card, "message", None) or health_gate.fixed_text("crisis")),
            "fixed",
        )
        return res
    gate = await health_gate.check_input(text, client=ctx.safety_client)
    if isinstance(gate, health_gate.Blocked):
        res.text, res.kind = gate.text, "fixed"
        res.flags.append(f"gate_input:{gate.verdict}")
        return res
    consent = dict(ctx.consent)
    notice: str | None = None
    health_q = bool(
        set(getattr(intent, "sensitivities", ())) & {"health", "mental_health"}
        or _HEALTH_WORDS.search(text)
        or health_gate.health_flavoured(text)
        or habit_question(text)  # a drink, smoking or screen habit is a health question too (fail closed)
    )
    if isinstance(gate, health_gate.Unavailable):
        res.health_withheld = True
        consent["health"] = False  # fail closed: no health context this turn
        res.flags.append("gate_unavailable")
        # a health question that cannot be checked: the fixed line only, no model call
        if health_q:
            res.text, res.kind = health_gate.UNAVAILABLE_LINE, "fixed"
            return res
    elif isinstance(gate, health_gate.Allowed):
        if gate.notice and not health_q:  # "the due date of the bill" is not a pregnancy signal
            gate = await health_gate.without_planner_words(text, gate, "input", client=ctx.safety_client)
        notice = gate.notice if isinstance(gate, health_gate.Allowed) else None

    # (b) the pack
    details = frozenset(c for c in ctx.details if consent.get(c, False))  # none while the health gate is down
    if habit_question(text):
        how = BODY
    else:
        how = manner_of(text, ctx.history)
    long = how != WORK and not ctx.voice
    pack = await build_pack(intent, text, consent, ctx.clock, ctx.sources, details)
    pack = replace(
        pack, items=tuple(i for i in pack.items if keep_item(how, text, i)), thin=pack.thin and how == WORK
    )
    habit = habit_question(text)
    personal = own_context.about_the_owner(text, how, habit=habit)  # no generic advice: agent/own_context.py
    unknown: list[str] = []
    told = [
        str(h.get("content") or "")
        for h in list(ctx.history)[-MAX_HISTORY:]
        if h.get("role") == "user" and _flat(str(h.get("content") or "")) != _flat(text)
    ]
    if personal:
        unknown = own_context.nothing_about(
            text, [*(str(i.text) for i in pack.items if i.source != "wellbeing"), *told]
        )
        if (
            pack.withheld_counts.get("relationship")
            or any(i.ref.startswith("agg:") for i in pack.items)
            or ("wellbeing_records" not in ctx.sources and any(i.source == "wellbeing" for i in pack.items))
        ):
            unknown = []  # there are notes that may not be read here, so "nothing saved" could be untrue
        elif unknown and not own_context.tells_enough(text):
            # Project Wellbeing's view of somebody nobody stored anything about can only be a guess
            pack = replace(pack, items=tuple(i for i in pack.items if i.source != "wellbeing"))
    pack = keep_cids(ctx.prior_pack, pack)
    if habit and not personal:
        # a general habit question is answered from general knowledge plus the user's own health items, if
        # any may be shown; tasks and goals are not what was asked
        pack = replace(
            pack, items=tuple(i for i in pack.items if i.category in HEALTH_CATEGORIES), thin=False
        )
    res.pack = pack
    res.categories = tuple(sorted({i.category for i in pack.items}))
    prefix = [_down_lines(pack)]
    health_turn = bool(res.health_withheld and (consent_health_would_apply(ctx.consent) or health_q))
    if health_turn:
        prefix.append(health_gate.UNAVAILABLE_LINE)

    # nothing to reason over: say what is known and stop (all sources down, or no model)
    if ctx.llm is None or (not pack.items and pack.down):
        res.kind = "rules_only"
        res.text = _join(
            [
                *prefix,
                "" if ctx.llm is not None else MODEL_DOWN_LINE,
                render_rules_only(pack),
            ]
        )
        return res

    # (c) one model call, no tools
    nonce = new_nonce()
    # the full medical rule only on a turn that touches health (question, items or recent history); business turns get
    # the work rule. Fail closed: any health signal keeps the health rule; the output gates always run.
    recent = [str(h.get("content", "")) for h in list(ctx.history)[-MAX_HISTORY:]]
    health_prompt = bool(
        health_q
        or set(res.categories) & HEALTH_CATEGORIES
        or res.health_withheld
        or any(
            health_gate.health_flavoured(t) or _HEALTH_WORDS.search(t)
            for t in [*(str(i.text) for i in pack.items), *recent]
        )
    )
    # a choice or words to say about the user's own life are answered as such (RULE_LIFE covers both)
    choice = how == WORK and not health_q and decision_question(text)
    howto = how == WORK and not health_q and not choice and howto_question(text)
    facts = [str(i.text) for i in pack.items]
    quoted = [f"{_flat(i.text)[:200].rstrip(' .')} [{i.cid}]" for i in pack.items]
    messages = _messages(
        ctx,
        pack,
        text,
        nonce,
        health=health_prompt,
        habit=habit,
        decision=choice,
        howto=howto,
        manner=how,
        personal=personal,
        unknown=unknown,
    )

    habits = [f for f in facts if _HABIT_FACT.search(f)] if personal and _ASKS_HABITS.search(text) else []

    def grounded(part: str) -> bool:
        if not personal:
            return True
        if not own_context.stands(part, facts, text, unknown=unknown, told=told):
            return False
        return not habits or own_context.asks_for_context(part) or names_a_habit(part, habits, text)

    valid = {i.cid for i in pack.items}
    by_cid = {i.cid: i for i in pack.items}
    clock_line = ctx.clock().strftime("%A %Y-%m-%d %H:%M")
    # the whole pack, for the retry's wording only; the check itself is bound to citations
    ground = grounded_numbers([*(i.text for i in pack.items), text, clock_line])
    said = "\n".join(
        [
            text,
            *(
                str(h.get("content") or "")
                for h in list(ctx.history)[-MAX_HISTORY:]
                if h.get("role") == "user"
            ),
        ]
    )
    most = MANNER_WORDS.get(how, ANSWER_MAX_WORDS) if not ctx.voice else ANSWER_MAX_WORDS
    own = (
        choice or howto or how != WORK
    )  # answered from the question itself, not from a list of the user's work

    early: _Early | None = None
    if (
        ctx.release is not None
        and not (health_q or health_turn or res.health_withheld or notice)
        and (own or not _thin_line(pack))  # that line stands before the answer and depends on the whole of it
    ):

        def clean(part: str) -> str | None:
            trial = AdviseResult(text="", kind="answer")  # its flags are not the answer's
            got = trim_words(_check(part, valid, ground, ctx.voice, trial, long), most)
            return got if trial.kind == "answer" else None

        def doubtful(sentence: str) -> bool:
            return bool(
                any(_bad_sentences(sentence, by_cid, text, clock_line, how))
                or invented_record_sentences(sentence, [str(i.text) for i in pack.items], said)
            )

        cap = VOICE_MAX_SENTENCES if ctx.voice else LONG_MAX_SENTENCES if long else TEXT_MAX_SENTENCES
        early = _Early(
            ctx, _join(prefix), cap - 1, clean, doubtful, grounded
        )  # the last one may become the next step
        begun.append(early)
    try:
        raw = await _call(ctx, messages, res, long, early, thinking=think.wanted(text))
    # cut off at the output cap: an incomplete answer is never shown, the data speaks instead
    except Truncated:
        res.kind = "rules_only"
        res.flags.append("truncated")
        res.text = _join([*prefix, TRUNCATED_LINE, render_rules_only(pack)])
        return res
    except Exception:  # unreachable, timeout, bad response, cancelled model: the data speaks for itself
        raw = ""
    if not raw.strip():
        res.kind = "rules_only"
        res.flags.append("model_down")
        res.text = _join([*prefix, MODEL_DOWN_LINE, render_rules_only(pack)])
        return res

    # (d) checks
    def real_records(a: str) -> str:
        made_up = invented_record_sentences(a, [str(i.text) for i in pack.items], said)
        if not made_up:
            return a
        res.flags.append("record_dropped")
        return " ".join(s for s in _claims(a) if s not in made_up) or NO_RECORD

    answer = real_records(trim_words(_check(raw, valid, ground, ctx.voice, res, long), most))
    if res.kind == "fixed":
        return res
    bad_n, bad_d = _bad_sentences(answer, by_cid, text, clock_line, how)
    bad = bad_n + bad_d
    first_gate: health_gate.Decision | None = None
    if not grounded(answer) and not (early is not None and early.said):
        first_gate = await health_gate.check_output(_CITE.sub("", answer), client=ctx.safety_client)
    # what the output gate refuses, or cannot check, is dealt with below as it always was
    if isinstance(first_gate, health_gate.Allowed):
        # advice for anybody: asked for once more, then the one question that would make advice possible
        res.retried = True
        res.flags.append("generic_retry")
        again = [
            *messages,
            {"role": "assistant", "content": raw[:2000]},
            {"role": "user", "content": own_context.retry_line(unknown) + (HABIT_RETRY if habits else "")},
        ]
        try:
            raw = await _call(ctx, again, res, long, thinking=True)
        except Exception:
            raw = ""
        answer = (
            real_records(trim_words(_check(raw, valid, ground, ctx.voice, res, long), most))
            if raw.strip()
            else ""
        )
        if res.kind == "fixed":
            return res
        bad_n, bad_d = _bad_sentences(answer, by_cid, text, clock_line, how)
        bad = bad_n + bad_d
        if not grounded(answer) or (bad and not _has_kept_sentence(answer, bad)):
            answer, bad = own_context.ask_instead(text, how, unknown, quoted), []
            if habits and not unknown:
                named = [
                    q for q, i in zip(quoted, pack.items, strict=True) if _HABIT_FACT.search(str(i.text))
                ][:2]
                answer = f"The habits I have for you: {'. '.join(named)}. Which of these do you want to work on first?"
            res.flags.append("asked_instead")
    if bad and not res.retried and _hangs(answer, bad) and not (early is not None and early.said):
        pass  # "Both are past due" with the sentence that named them gone: asked for once more below
    elif bad and _has_kept_sentence(answer, bad):
        # replace the ungrounded sentences deterministically: a second model call would double the turn time
        answer = _replace_sentences(answer, bad, _note(bad_n, bad_d, res.flags, how))
        bad = []
    if bad:  # nothing would be left: regenerate once, then replace what is still ungrounded
        res.retried = True
        res.flags.append("number_retry" if bad_n else "date_retry")
        nums = sorted({n for s in bad_n for n in stated_numbers(_BARE_CID.sub(" ", _CITE.sub(" ", s)))})
        shown = ", ".join(f"{n:g}" for n in nums[:6])
        ask = (
            f"Some numbers in your answer ({shown}) are not in the item you cited next to them, or in my "
            "question. Answer again: put the [cN] of the item a number comes from right next to it, and use no number "
            "that item or my question does not give. If you need one you do not have, say you don't have a number for it."
            if bad_n
            else "Some weekdays or day counts in your answer are not in the item you cited next to them, or in my "
            "question. Answer again: use only the weekday and the day words (today, tomorrow, in N days) that the item "
            "you cite gives, or leave the date out."
        )
        retry = [
            *messages,
            {"role": "assistant", "content": raw[:2000]},
            {"role": "user", "content": ask},
        ]
        try:
            raw2 = await _call(ctx, retry, res, long, thinking=True)
        except Truncated:
            res.flags.append("truncated")
            raw2 = ""
        except Exception:
            raw2 = ""
        if raw2.strip():
            answer = real_records(trim_words(_check(raw2, valid, ground, ctx.voice, res, long), most))
            if res.kind == "fixed":
                return res
        bad_n, bad_d = _bad_sentences(answer, by_cid, text, clock_line, how)
        if bad_n or bad_d:
            answer = _replace_sentences(answer, bad_n + bad_d, _note(bad_n, bad_d, res.flags, how))
    if personal and answer.strip() in ("", NO_NUMBER, NO_DATE, f"{NO_NUMBER} {NO_DATE}"):
        answer = own_context.ask_instead(text, how, unknown, quoted)
        res.flags.append("asked_instead")
    if not answer.strip():
        answer = NO_NUMBER

    # vitalis' output gate and lint (the local regex ran first inside `_check`)
    out_gate = await health_gate.check_output(_CITE.sub("", answer), client=ctx.safety_client)
    if isinstance(out_gate, health_gate.Unavailable) and early is not None and early.refused is not None:
        out_gate = early.refused
    if isinstance(out_gate, health_gate.Unavailable) and isinstance(first_gate, health_gate.Blocked):
        out_gate = first_gate  # refused a moment ago: a gate that has since gone away does not clear it
    if isinstance(out_gate, health_gate.Blocked):
        trimmed = await health_gate.hold_back_sentences(
            answer, out_gate, client=ctx.safety_client, strip=lambda x: _CITE.sub("", x)
        )
        if trimmed is None:
            res.text, res.kind = out_gate.text, "fixed"
            res.flags.append(f"gate_output:{out_gate.verdict}")
            return res
        answer = trimmed  # only the refused sentences are held back, and the reason is said
        res.flags.append("gate_output:sentence_held")
        out_gate = health_gate.Allowed()
    if isinstance(out_gate, health_gate.Unavailable) and (
        "health" in res.categories or health_q or health_gate.health_flavoured(answer)
    ):
        # the second check cannot run on an answer that could touch health (health context reached the model, the
        # question is about health, or the answer is): show nothing but the fixed line (fail closed, review M1)
        res.text, res.kind = health_gate.UNAVAILABLE_LINE, "fixed"
        res.flags.append("gate_output_unavailable")
        return res
    if isinstance(out_gate, health_gate.Allowed) and out_gate.notice and not notice:
        if not health_q:  # the Planner's own "due date" in the answer is not a pregnancy signal
            out_gate = await health_gate.without_planner_words(
                _CITE.sub("", answer), out_gate, "output", client=ctx.safety_client, planner_answer=True
            )
        notice = out_gate.notice if isinstance(out_gate, health_gate.Allowed) else None

    # (e) the lines the code adds around the answer
    tail: list[str] = []
    if pack.stale and how in (WORK, BODY) and not re.search(r"\b(?:old|older|days)\b", answer, re.I):
        tail.append("Some of this is more than a week old.")
    if (
        pack.withheld_counts
        and how != LISTEN
        and set(pack.withheld_counts) - _announced(ctx)
        and answer_style.privacy_line_wanted(text, pack.withheld_counts, health_q=health_q, thin=pack.thin)
    ):  # only when the question touches what was withheld (or there is almost nothing to go on)
        n = sum(pack.withheld_counts.values())
        tail.append(f"I left out {n} private item{'' if n == 1 else 's'} because of your privacy settings.")
    if notice:
        tail.append(notice)
    thin = _thin_line(pack) if not own or (_cited(answer) and how == WORK) else ""
    if thin and pack.items and not _cited(answer):
        # with almost no data, an answer that points at none of it ("I don't have details on
        # ...") still shows the little there is, in the items' own words (the same lines the no-model answer shows)
        thin = thin.rstrip(".") + ": " + render_rules_only(pack).removeprefix("Here's what I know: ")
    if "asked_instead" in res.flags:
        thin, tail = "", [t for t in tail if t == notice]
    elif personal and own_context.asks_for_context(answer):
        if unknown:
            answer = _strip_cites(own_context.only_the_ask(_claims(answer)), set())[0]
        thin, tail = "", [t for t in tail if t == notice]  # the question is the whole answer
    elif not own and (
        not personal or names_work(text)
    ):  # an unrelated task is not the next step of a choice, a how-to, a worry or a bad night
        answer = answer_style.ensure_next_step(  # one concrete step from the user's own tasks
            answer, pack.items, VOICE_MAX_SENTENCES if ctx.voice else TEXT_MAX_SENTENCES
        )
    res.cited = _cited(answer)
    res.text = _join([*prefix, thin, answer, *tail])
    return res


def _announced(ctx: AdviseCtx) -> set[str]:
    """Withheld categories an earlier answer of this conversation already named (the line is not repeated for them)."""
    if ctx.conn is None or not ctx.conversation_id:
        return set()
    return message_context.withheld_categories(ctx.conn, ctx.conversation_id)


def consent_health_would_apply(consent: Mapping[str, bool]) -> bool:
    """True when the user has allowed health context to reach the model (so a withheld health turn is worth a line)."""
    return bool(consent.get("health", False))


def _join(parts: Sequence[str]) -> str:
    return " ".join(p.strip() for p in parts if p and p.strip())


def _check(
    raw: str, valid: set[str], ground: set[float], voice: bool, res: AdviseResult, long: bool = False
) -> str:
    """Local deterministic checks on one model answer. Sets `res` to a fixed text when the answer must not be shown."""
    raw = message_context.without_replay_line(raw)
    hit = health_gate.local_output_hit(_CITE.sub("", raw))
    if hit is not None:
        res.text, res.kind = health_gate.refusal_text(hit), "fixed"
        res.flags.append(f"local_rule:{hit}")
        model_audit.record("health", "health_gate", hit, included=False, reason="local_output_rule")
        return ""
    text = sanitize_answer(raw, voice=voice, long=long)
    text, dropped = _strip_cites(text, valid)
    if dropped:
        res.flags.append(f"stripped_cites:{dropped}")
    return text


def advice_sources(
    env: Any,
    settings: Any,
    memory: Any,
    profile: Any,
    *,
    details: frozenset[str] = frozenset(),
    clock: Callable[[], datetime] | None = None,
) -> dict[str, Source]:
    """The real adapters behind the pack, behind the same source policy the planner obeys: a source that is disabled or not
    shared with the model (vitalis is not, by default) is simply not offered. Consent per item is checked later, in the pack.

    Item sources: `calendar` (PA_CALENDAR_ICS) and `vault` (PA_NOTES_VAULT, also behind the notes policy) are offered only
    when the user configured them; `plugins` only for trusted, enabled, unchanged plug-ins (the shared host; the kill
    switch makes them fail, so the pack lists them as down); `rituals` from the bound service (never relationship rows).
    A policy row named calendar|vault|plugins|rituals switches one off."""
    s = settings.get_sync()
    pols = s.sources

    def ok(name: str) -> bool:
        p = pols.get(name)
        return p is not None and p.enabled and p.share_with_llm

    def ok_optional(name: str) -> bool:  # no policy row: the user's explicit configuration decides
        p = pols.get(name)
        return p is None or (p.enabled and p.share_with_llm)

    out = adapter_sources(
        momentum=getattr(env, "momentum", None) if ok("momentum") else None,
        business_hub=getattr(env, "business_hub", None) if ok("business_hub") else None,
        focus_shield=getattr(env, "focus_shield", None) if ok("focus_shield") else None,
        vitalis=getattr(env, "vitalis", None) if ok("vitalis") else None,
        balance=getattr(env, "balance", None) if ok("momentum") else None,
        memory=memory,
        notes=getattr(env, "notes", None) if ok("notes") else None,
        profile=profile if ok("momentum") else None,
        wellbeing=getattr(env, "wellbeing", None) if ok("wellbeing") else None,
        details=details,
        clock=clock,
    )
    if ok_optional("calendar"):
        cal = getattr(env, "calendar", None) or _calendar_from_env()
        if cal is not None:
            out["calendar"] = cal
    if ok("notes") and ok_optional("vault"):
        vault = getattr(env, "vault", None) or _vault_from_env()
        if vault is not None:
            out["vault"] = vault
    if ok_optional("plugins"):
        plug = _plugins_source(lambda: bool(settings.get_sync().kill_switch))
        if plug is not None:
            out["plugins"] = plug
    if ok_optional("rituals"):
        svc = getattr(env, "rituals", None) or rituals_pkg.bound()
        if svc is not None:
            out["rituals"] = rituals_advice_source(svc)
    if ok_optional(
        "activitywatch"
    ):  # opt-in (PA_ACTIVITYWATCH=1 / PA_ACTIVITYWATCH_URL); loopback, AFK numbers only
        aw = _activitywatch_from_env()
        if aw is not None:
            out["activitywatch"] = aw
    return out


def _activitywatch_from_env() -> Any:
    from personal_assistant.sources.activitywatch import ActivityWatchSource

    key = (
        "activitywatch",
        os.environ.get("PA_ACTIVITYWATCH", "") + "\0" + os.environ.get("PA_ACTIVITYWATCH_URL", ""),
    )
    if key not in _ITEM_CACHE:
        _ITEM_CACHE[key] = ActivityWatchSource.from_env()
    return _ITEM_CACHE[key]


# one parsed source per configured path, so the calendar's file cache survives between turns
_ITEM_CACHE: dict[tuple[str, str], Any] = {}


def _calendar_from_env() -> CalendarSource | None:
    key = (
        "calendar",
        os.environ.get("PA_CALENDAR_ICS", "") + "\0" + os.environ.get("PA_CALENDAR_STARTUP", ""),
    )
    if key not in _ITEM_CACHE:
        try:
            _ITEM_CACHE[key] = CalendarSource.from_env()
        except ValueError:
            log.warning("calendar source not offered: bad configuration")
            _ITEM_CACHE[key] = None
    return cast(CalendarSource | None, _ITEM_CACHE[key])


def _vault_from_env() -> NotesVault | None:
    key = ("vault", os.environ.get("PA_NOTES_VAULT", ""))
    if key not in _ITEM_CACHE:
        _ITEM_CACHE[key] = NotesVault.from_env()
    return cast(NotesVault | None, _ITEM_CACHE[key])


def _plugins_source(kill_switch: Callable[[], bool]) -> Source | None:
    """All ready plug-in sources behind one pack source. One failing plug-in is skipped; all failing = the source is down."""
    try:
        host = shared_host()
        found = plugin_sources(host.catalog, host, kill_switch=kill_switch)
    except Exception as e:  # noqa: BLE001 - a broken plug-in folder must not take advice down
        log.warning("plug-in sources not offered: %s", type(e).__name__)
        return None
    if not found:
        return None

    async def fetch(q: str) -> Any:
        got = await asyncio.gather(*(fn(q) for fn in found.values()), return_exceptions=True)
        ok = [g for g in got if not isinstance(g, BaseException)]
        if not ok:
            raise RuntimeError("no plug-in source answered")
        return [it for g in ok if isinstance(g, list) for it in g]

    return fetch
