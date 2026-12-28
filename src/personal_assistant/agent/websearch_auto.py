"""Web answers for questions that do not say "search the web", and for follow-ups to a web answer.

Found by a live end-to-end run with web search ON: "sensex today", "news today", "price of gold today" and "find me a
good dentist near Indiranagar" got "I can't pull live data"; general questions were handed to wellbeing.research; and
"what about Mumbai?" after a real weather answer got a weather report the planner made up, with a made-up source line.

Two additions, both on top of agent/websearch.py and under all of its rules (switch, kill switch, privacy question,
health gate, dose refusal, rate limit, grounding, sources):

1. `web.lookup`, a planner tool with NO arguments. The planner decides only WHETHER the question needs the web; the
   query is the user's own message (the rule "the model never writes a web query" still holds). It is offered
   only when web search is on, the kill switch is off, and the message is not a command, not about the user's own
   things ("my ...") and not a health question. agent/loop.py hands the turn to `run` when the planner calls it.
2. Follow-ups. Right after a web answer in the same conversation, a short elliptical question ("what about Mumbai?",
   "and tomorrow?", "when did it last change?") is searched with the earlier question's words in front of it. Weather
   follow-ups go back to Open-Meteo with the new place or day. No model decides this and no model writes the query.

`PA_WEB_AUTO=0` turns both off (explicit "search the web for ..." is not affected).
"""

from __future__ import annotations

import dataclasses
import os
import re
import time
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
from uuid import UUID

from personal_assistant.adapters import open_sources
from personal_assistant.adapters.web_search import WebResult
from personal_assistant.agent import crisis_history, router, websearch
from personal_assistant.agent.routing.classify import language_followup
from personal_assistant.agent.websearch import SearchIntent
from personal_assistant.contracts.events import ChatEvent

if TYPE_CHECKING:
    from personal_assistant.agent.loop import Assistant

LOOKUP_TOOL = "web.lookup"
LOOKUP_DESCRIPTION = (
    "Look the user's question up on the public web: prices, rates, markets, scores, news, 'latest' or 'today' facts, "
    "opening hours, places near somewhere, official how-to steps. No arguments: the user's own message is searched. "
    "Never for the user's own tasks, notes, health or data."
)
FOLLOWUP_WINDOW_S = 600.0
FOLLOWUP_MAX_WORDS = 10
CONTINUATION_MAX_WORDS = 6
_FLAGS = re.IGNORECASE
# Every pattern is anchored or a bounded alternation over single spaces (the text is collapsed first): linear on any input.
_DAY = r"(?:today|tonight|tomorrow|right now|now|this weekend|this week|aaj|kal|abhi)"
_START = r"^(?:and |aur |ok |okay |so |but ){0,2}"
_ABOUT = re.compile(_START + r"(?:what|how) about (?P<x>.{1,80})$", _FLAGS)
_AND = re.compile(r"^(?:and|aur) (?:in |for |at )?(?P<x>.{1,80})$", _FLAGS)
_DAY_ONLY = re.compile(rf"^(?:and |aur |what about |how about |for |on ){{0,2}}{_DAY}$", _FLAGS)
_DAY_TAIL = re.compile(rf" (?:for |on )?{_DAY}$", _FLAGS)
_HI_IN = re.compile(r" (?:mein|me|main)$", _FLAGS)
_PLACE = re.compile(
    r"^(?:in |for |at )?(?P<p>[^\W\d_][^\W\d_ .'-]{0,30}(?: [^\W\d_][^\W\d_.'-]{0,20}){0,3})$", _FLAGS
)
_WX_ASK = re.compile(
    r"\b(?:rain|raining|rainy|umbrella|raincoat|jacket|sweater|cold|hot|humid|sunny|windy|snow|baarish|barish|garmi|"
    r"thand|sardi)\b",
    _FLAGS,
)
_QWORD = re.compile(
    _START
    + r"(?:what|when|where|who|whom|whose|which|why|how|is|are|was|were|does|do|did|will|has|have|kab|kahan|"
    r"kaun|kitna|kitne|kitni|kya|kyun|kyu)\b",
    _FLAGS,
)
_PRON = re.compile(
    r"\b(?:it|its|that|this|they|their|them|he|his|him|she|her|there|those|these|the same|iska|uska|iski|uski|"
    r"wahan)\b",
    _FLAGS,
)
# "what time is it", "is it Friday today": the "it" points at nothing that was searched
_NOT_ABOUT_IT = re.compile(
    r"\b(?:time|day|date|month|year) is it\b|\bis it (?:\w+ )?(?:today|tomorrow|now)\b", _FLAGS
)
_SELF = re.compile(
    r"\b(?:i|me|my|mine|we|our|us|you|your|mujhe|mera|meri|mere|main|hum|tum|aap|apna|apni|apne)\b", _FLAGS
)


def auto_enabled(env: Mapping[str, str] | None = None) -> bool:
    return (os.environ if env is None else env).get("PA_WEB_AUTO", "1").strip().lower() not in {
        "0",
        "off",
        "false",
        "no",
    }


# "explain in detail how a transistor works" searched as written found dictionary entries for "explain"
_EXPLAIN = re.compile(
    r"^(?:please )?(?:explain|describe|tell me)(?: to me)?(?: (?:in (?:more |some |great )?detail|briefly|in simple (?:words|terms)))?"
    r"(?: to me)? (?=(?:how|why|what)\b)",
    re.IGNORECASE,
)


def _clean(text: str) -> str:
    t = " ".join(text.split())[:4000].rstrip("?.! ")
    return _EXPLAIN.sub("", websearch._LEAD.sub("", t, count=1).strip(), count=1)


OWN_WORDS = (
    "owner_words"  # audit reason: the message says "my ..." or "our ...", so it is sent only after a yes
)
# not "us": it is also the country
_PLURAL = re.compile(r"\b(?:we|we'(?:re|ve|ll|d)|our|ours|ourselves|hamara|hamare|hamari)\b", _FLAGS)


def intent_for(text: str) -> SearchIntent | None:
    """The search a planner-asked lookup would run for this message: the user's words, or None when the message is a
    command, is about the user's own data ("my notes", "my tasks", ...) or is a health question (those keep the paths
    they had). "how do I renew my passport" is allowed: `_go` asks for a yes before anything is sent."""
    t = _clean(text)
    if (
        not t
        or websearch._NOT_WEB.match(t)
        or websearch._PRIVATE_TARGET.search(t)
        or (websearch.health_query(t) and not websearch.local_provider(t))  # "a dentist near me" is a place
        or websearch.dose_question(t)
        or websearch._AND_COMMAND.search(
            t
        )  # "weather in Mumbai and add a task ...": a lookup would drop the task
    ):
        return None
    return websearch._intent(t, explicit=False)


# ------------------------------------------------------------------------------------------------ follow-ups
@dataclass(frozen=True)
class _Last:
    base: str  # the first question's query: follow-ups add to this, so a chain never grows without bound
    weather: bool
    umid: int
    at: float
    kept: tuple[str, list[WebResult]] | None = None  # after research: the answer given and what it stood on


def _mono() -> float:
    return time.monotonic()


def _last(asst: Assistant) -> dict[str, _Last]:
    d = getattr(asst, "_web_last", None)
    if d is None:
        d = {}
        asst._web_last = d  # type: ignore[attr-defined]
    return d


def _remember(asst: Assistant, cid: str, it: SearchIntent, umid: int, base: str | None = None) -> None:
    """Only a search that was really sent and answered can be followed up: a web answer is the one reply saved as
    tainted. A privacy question ("Say yes to send it"), a refusal or "web search is off" leaves nothing to follow."""
    row = asst.conn.execute(
        "SELECT role, tainted FROM messages WHERE conversation_id=? AND id>? ORDER BY id DESC LIMIT 1",
        (cid, umid),
    ).fetchone()
    if row is not None and row["role"] == "assistant" and row["tainted"]:
        kept = getattr(asst, "_research_kept", None) if it.research else None
        _last(asst)[cid] = _Last(base or it.query, it.weather, umid, _mono(), kept)
    else:
        _last(asst).pop(cid, None)


def weather_followup(prev_query: str, t: str) -> str | None:
    """'what about Mumbai' / 'and tomorrow' / 'should I carry an umbrella there tomorrow' after a weather answer."""
    if len(t) > 200:
        return None
    place = open_sources.place_of(prev_query)
    tomorrow = bool(open_sources.TOMORROW.search(t))
    m = _ABOUT.match(t) or _AND.match(t)
    if _DAY_ONLY.match(t):
        pass  # the same place, another day
    elif m:
        x = _HI_IN.sub("", _DAY_TAIL.sub("", m.group("x").strip()))  # "aur Chennai mein" -> Chennai
        p = _PLACE.match(x)
        if p is None or _SELF.search(x) or websearch._PRIVATE_TARGET.search(x):
            return None
        place = p.group("p")
    elif not _WX_ASK.search(t):
        return None
    if len(place) < 2:
        return None
    return f"weather in {place}" + (" tomorrow" if tomorrow else "")


def plain_followup(prev_query: str, t: str, *, loose: bool = False) -> str | None:
    """'when did it last change' / 'and what about the reverse repo rate' after a web answer. `loose` (the planner asked
    for the lookup itself): a question about the user ("should I ...") also counts."""
    if len(t) > 400 or len(t.split()) > FOLLOWUP_MAX_WORDS:
        return None
    if websearch._PRIVATE_TARGET.search(t) or websearch._OWNER.search(t):
        return None
    m = _ABOUT.match(t)
    if m:
        return None if _SELF.search(m.group("x")) else f"{prev_query} {m.group('x').strip()}"
    if _NOT_ABOUT_IT.search(t):
        return None
    if _PRON.search(t) and (loose or (_QWORD.match(t) and not _SELF.search(t))):
        return f"{prev_query} {t}"
    m = _AND.match(t)
    if m and len(t.split()) <= CONTINUATION_MAX_WORDS and not _SELF.search(t):
        # "and the year before?" right after a web answer: alone the words mean nothing (and the planner made up an
        # answer with a "Sources: [3]" line), so the earlier question is searched with them. "and what is 2+2" is a new
        # question and "and thanks" is not one.
        x = m.group("x").strip()
        if (
            not _QWORD.match(x)
            and not _NOT_A_CITY.intersection(x.lower().split())
            and not websearch._NOT_WEB.match(x)  # "and add a task ...", "and delete all tasks": a command
            and not _COMMAND.match(x)
        ):
            return f"{prev_query} {x}"
    return None


def followup(
    asst: Assistant, cid: str, text: str, umid: int, *, loose: bool = False
) -> tuple[SearchIntent, str] | None:
    """(intent, base query) when this message follows up the web answer given to the message right before it."""
    last = _last(asst).get(cid)
    if (
        last is None
        or websearch._prev_user_id(asst, cid, umid) != last.umid
        or _mono() - last.at > FOLLOWUP_WINDOW_S
    ):
        return None
    t = _clean(text)
    if not t or websearch._NOT_WEB.match(t):
        return None
    if language_followup(t) is not None:
        return None  # "aur Tamil mein?" asks for the answer in another language, not for a search
    now = asst.clock()
    if (
        router.route(text, today=now.date(), now=now) is not None
    ):  # a fast command or a fixed answer keeps its path
        return None
    if last.weather:
        q = weather_followup(last.base, t)
        it = websearch._intent(q, explicit=False, weather=True) if q else None
        return (it, it.query) if it else None  # the new place is the base of the next follow-up
    q = plain_followup(last.base, t, loose=loose)
    it = websearch._intent(q, explicit=False) if q else None
    if it is not None:
        it = dataclasses.replace(it, follows=(last.base, t))
    return (it, last.base) if it else None


_ABOUT_ANSWER = re.compile(
    r"\b(?:it|its|that|this|they|them|those|these|ones?|first|second|third|other|others|alternatives?|cheaper|cheapest|"
    r"costs?|prices?|sources?|pick)\b|^why\b",
    _FLAGS,
)
RESEARCH_WINDOW_S = 1800.0
RESEARCH_MAX_WORDS = 30


def _about_research(asst: Assistant, cid: str, text: str, umid: int) -> _Last | None:
    """The research this message asks about, when it came right before it. Nothing is sent to the web for this, so
    "which of those could I put off?" may speak of the user."""
    last = _last(asst).get(cid)
    if (
        last is None
        or last.kept is None
        or websearch._prev_user_id(asst, cid, umid) != last.umid
        or _mono() - last.at > RESEARCH_WINDOW_S
    ):
        return None
    t = _clean(text)
    now = asst.clock()
    if (
        not 1 < len(t.split()) <= RESEARCH_MAX_WORDS
        or not (_QWORD.match(t) or text.rstrip().endswith("?"))
        or not _ABOUT_ANSWER.search(t)
        or _NOT_ABOUT_IT.search(t)
        or _COMMAND.match(t)
        or websearch._NOT_WEB.match(t)
        or websearch._PRIVATE_TARGET.search(t)
        or language_followup(t) is not None
        or router.route(text, today=now.date(), now=now) is not None
    ):
        return None
    return last


async def _from_research(
    asst: Assistant, turn_id: UUID, cid: str, text: str, last: _Last, umid: int
) -> AsyncIterator[ChatEvent]:
    """The follow-up answered from what the research found; nothing at all when that does not hold the answer, so the
    usual paths take the message."""
    given, items = last.kept or ("", [])
    if not items:
        return
    t = _clean(text)
    answer, outcome = await websearch._summarise(
        asst, turn_id, t, items, asst.clock().strftime("%A %Y-%m-%d %H:%M"), follows=(last.base, t), given=given
    )  # fmt: skip
    if outcome != "answered" or not websearch._CITE_N.search(answer):
        return
    body, how = await websearch._gate(asst, answer, websearch.health_query(f"{last.base} {t}"))
    if how == "answered":
        body = f"{body}\n\n{websearch.sources_line(answer, items)}"
    for ev in websearch._reply(asst, turn_id, cid, body, tainted=True):
        yield ev
    if how == "answered":
        _last(asst)[cid] = dataclasses.replace(last, umid=umid, at=_mono())


async def _go(
    asst: Assistant,
    turn_id: UUID,
    cid: str,
    it: SearchIntent,
    base: str,
    source: str,
    umid: int,
    tts_recent: bool,
) -> AsyncIterator[ChatEvent]:
    async for ev in websearch._search(
        asst,
        turn_id,
        cid,
        it,
        source,
        confirmed=False,
        health=websearch.health_query(it.query),
        echo=tts_recent,
        ask=OWN_WORDS  # "my ...", "our ...": nothing leaves before a yes
        if websearch._OWNER.search(it.query) or _PLURAL.search(it.query)
        else None,
    ):
        yield ev
    _remember(asst, cid, it, umid, base)


async def turn(
    asst: Assistant, turn_id: UUID, cid: str, text: str, source: str, tts_recent: bool = False
) -> AsyncIterator[ChatEvent]:
    """agent/websearch.turn, then (when that was not a search turn) a follow-up to the web answer just before."""
    umid = int(asst._turn_umid.get(cid, 0))
    it = websearch.detect(text)
    n = 0
    async for ev in websearch.turn(asst, turn_id, cid, text, source, tts_recent):
        n += 1
        yield ev
    if n:
        if it is not None:
            _remember(asst, cid, it, umid)
        return
    if not auto_enabled() or not websearch.enabled(asst.conn):
        return
    research = _about_research(asst, cid, text, umid)
    if research is not None:
        async for ev in _from_research(asst, turn_id, cid, text, research, umid):
            n += 1
            yield ev
        if n:
            return
    fu = followup(asst, cid, text, umid)
    if fu is None:
        offer = accepted_offer(asst, cid, text, umid) or city_answer(asst, cid, text, umid)
        fu = (offer, offer.query) if offer else None
    if fu is None:
        return
    async for ev in _go(asst, turn_id, cid, fu[0], fu[1], source, umid, tts_recent):
        yield ev


_OFFER = re.compile(
    r"\b(?:search (?:the web|the internet|online)|web search|look (?:it|that|this) up|search for (?:it|that|this)|"
    r"check (?:the web|online))\b[^?\n]{0,120}\?",
    _FLAGS,
)


def _word(text: str) -> str:
    return " ".join(re.sub(r"[.!,]+", " ", text[:200].lower()).split())


def accepted_offer(asst: Assistant, cid: str, text: str, umid: int) -> SearchIntent | None:
    """A bare "yes" right after the assistant's own "Would you like me to search the web for it?": the question that is
    searched is the user's previous message (their words), never the word "yes" and never the assistant's text."""
    if not websearch._YES.match(_word(text)):
        return None
    rows = asst.conn.execute(
        "SELECT role, content, tainted, categories FROM messages WHERE conversation_id=? AND id<? "
        "AND role IN ('user','assistant') ORDER BY id DESC LIMIT 2",
        (cid, umid),
    ).fetchall()
    if len(rows) != 2 or rows[0]["role"] != "assistant" or rows[1]["role"] != "user" or rows[0]["tainted"]:
        return None
    if any(crisis_history.CRISIS in str(r["categories"] or "") for r in rows):
        return None  # a turn handled by the crisis card is never read back, searched or sent anywhere
    if not _OFFER.search(str(rows[0]["content"])[-600:]):
        return None
    return intent_for(str(rows[1]["content"]))


_COMMAND = re.compile(
    r"^(?:please )?(?:add|remind|create|set|make|log|note|tell|send|start|stop|pause|resume|schedule|book|mark|put|save|"
    r"open|show|list|delete|remove|cancel|undo|approve|reject|play|call|email|text)\b",
    _FLAGS,
)
_NOT_A_CITY = frozenset(
    "thanks thank ok okay nothing none skip cancel stop leave forget never nevermind later hello hi hey bye help "
    "nahi nahin haan rehne chhodo".split()
)


def city_answer(asst: Assistant, cid: str, text: str, umid: int) -> SearchIntent | None:
    """A bare place name right after the assistant's own "Which city? ..." (websearch.NO_HOME): the weather question
    just asked, for that place. The day comes from that question, the place from this message, nothing from a model."""
    t = _clean(text)
    p = _PLACE.match(t)
    if (
        p is None
        or len(t) > 60
        or _SELF.search(t)
        or websearch._YES.match(_word(t))
        or websearch._NO.match(_word(t))
    ):
        return None
    place = p.group("p")
    if len(place) < 2 or _NOT_A_CITY.intersection(place.lower().split()) or _DAY_ONLY.match(t):
        return None
    now = asst.clock()
    if router.route(text, today=now.date(), now=now) is not None:
        return None
    rows = asst.conn.execute(
        "SELECT role, content, tainted, categories FROM messages WHERE conversation_id=? AND id<? "
        "AND role IN ('user','assistant') ORDER BY id DESC LIMIT 2",
        (cid, umid),
    ).fetchall()
    if len(rows) != 2 or rows[0]["role"] != "assistant" or rows[1]["role"] != "user":
        return None
    if any(crisis_history.CRISIS in str(r["categories"] or "") for r in rows):
        return None
    if str(rows[0]["content"]).strip() != websearch.NO_HOME:
        return None
    asked_it = websearch.detect(str(rows[1]["content"]))
    if asked_it is None or not asked_it.weather:
        return None
    day = " tomorrow" if open_sources.TOMORROW.search(asked_it.query) else ""
    return websearch._intent(f"weather in {place}{day}", explicit=False, weather=True)


# ------------------------------------------------------------------------------------------------ the planner's tool
def offered(asst: Assistant, text: str) -> bool:
    """May the planner be offered web.lookup for this message?"""
    w = _word(text)
    if websearch._YES.match(w) or websearch._NO.match(w):
        return False  # a bare yes or no is never a search
    return (
        auto_enabled()
        and websearch.enabled(asst.conn)
        and not websearch.kill_switch_on(asst)
        and intent_for(text) is not None
    )


def asked(calls: list[dict[str, Any]], allowed: set[str]) -> bool:
    """Did the planner call web.lookup (and was it offered)? Its arguments are never read."""
    return LOOKUP_TOOL in allowed and any(
        str(c.get("name", "")).replace("__", ".") == LOOKUP_TOOL for c in calls
    )


def _marks(asst: Assistant) -> set[UUID]:
    m = getattr(asst, "_web_asked", None)
    if m is None:
        m = set()
        asst._web_asked = m  # type: ignore[attr-defined]
    return m


def mark(asst: Assistant, turn_id: UUID) -> None:
    """The planner asked for a lookup in this turn. The search runs after the planner's model lock is released."""
    _marks(asst).add(turn_id)


def take(asst: Assistant, turn_id: UUID) -> bool:
    m = _marks(asst)
    if turn_id in m:
        m.discard(turn_id)
        return True
    return False


async def run(
    asst: Assistant, turn_id: UUID, cid: str, text: str, source: str, tts_recent: bool = False
) -> AsyncIterator[ChatEvent]:
    """The whole rest of the turn after the planner asked for a lookup: the user's words are searched and answered."""
    umid = int(asst._turn_umid.get(cid, 0))
    fu = followup(asst, cid, text, umid, loose=True)
    it = fu[0] if fu else intent_for(text)
    if (
        it is None
    ):  # `offered` said yes for this text, so this cannot happen; never search something unchecked
        for ev in websearch._reply(asst, turn_id, cid, websearch.NOTHING_CLEAR):
            yield ev
        return
    async for ev in _go(asst, turn_id, cid, it, fu[1] if fu else it.query, source, umid, tts_recent):
        yield ev
