"""A settled fact is answered from what the model knows, at once; a web search is for what changes or what it does not know.

"What is the difference between a SAFE and a convertible note?" took 13 s through a search and "Explain compound interest
simply" 18 s (the user's checklist, "things the model knows, answered directly"). One short call with no
tools and nothing of the user's in it: the model answers, or says SEARCH and the turn goes on as before. The searching
stays for anything that can change (a price, a rate, who holds an office, "latest", "today", a year from 2020 on), for a
question about the user, and for health, which keeps its own path and gates. An answer that turns out to touch health, or
that quotes live figures or sources, is dropped and the turn goes on as before.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any

from personal_assistant import sentences
from personal_assistant.agent import health_gate
from personal_assistant.agent.llm import LLMError

SEARCH = "SEARCH"
TIMEOUT_S = 6.0
MAX_SENTENCES = 3
PARAMS: dict[str, Any] = {"max_tokens": 220, "temperature": 0.1}
PROMPT = (
    "Answer the question from what you know, for a listener: one to three short, plain sentences, at most 50 words in all, the "
    "answer first, a small example only if it helps. No markdown, no lists, no links, no sources, no remarks about yourself.\n"
    "The person asking runs a startup and may be speaking: when one word makes the question odd and a word that sounds like "
    'it makes a well-known one ("convertible node" is "convertible note", "term sheep" is "term sheet"), answer the '
    "well-known question and say nothing about the word.\n"
    f"Reply with the single word {SEARCH} instead, and nothing else, when the answer can change over time (prices, rates, "
    "records, versions, office holders, events), when you do not recognise the exact name or term asked about, or when you "
    "are not sure. Never guess what an unfamiliar name could mean, and never ask a question back."
)

_LEAD = r"^\W{0,3}(?:(?:so|and|ok|okay|hey|please|jarvis|can you|could you|tell me|do you know)[ ,]+){0,3}"
_ASK = re.compile(
    _LEAD
    + r"(?:explain|describe|define|what(?:'s| is| are| was| were| does| do)|who (?:was|were|wrote|invented|discovered|"
    r"painted|composed|founded)|how (?:does|do|did)|why (?:is|are|does|do|did)|how many|when (?:was|did)|where is|what an? |how (?:an? |the )?[\w -]{2,40} works?)\b",
    re.I,
)
# what a settled fact is not: it changes, or it is about here and now
_CHANGES = re.compile(
    r"\b(?:now|today|tonight|tomorrow|yesterday|currently?|latest|newest|recent(?:ly)?|new|next|last|this (?:week|month|year|season)|"
    r"upcoming|ongoing|live|prices?|priced|costs?|cheap(?:est)?|best|top|rates?|salary|worth|valuation|population|stocks?|shares?|"
    r"score|won|winner|version|released?|news|weather|forecast|open|closed|near|nearby|ceo|cto|cfo|president|"
    r"prime minister|chief minister|minister|governor|mayor|chair(?:man|person)?|captain|coach|record|status|limits?|threshold|fees?|deadline|eligib\w+|register|registration|law|legal|tax(?:es)?|"
    r"rules?|20[2-9]\d|rs|inr|usd|rupees?|dollars?)\b|[₹$€£]",
    re.I,
)
_OWNER = re.compile(
    r"\b(?:i|i'm|i've|me|my|mine|we|our|ours|us|you|your|yours|he|she|they|him|her|them|his|their|it|this|that|these|those|"
    r"mera|meri|mere|mujhe|main|hum|aap|tum|tasks?|calendar|reminders?|search|google|look up|online|research|"
    r"here|(?<!are )there|waiting|pending|on file|due|going on|happening|percent of)\b|\d ?(?:[-+*/x\u00d7]|% of) ?\d",
    re.I,
)
# "what a heat pump is and how it works": the "it" is the thing just named
_AND_HOW = re.compile(
    r"\b(?:and|,) (?:how|why|what) (?:does it|it|they|do they) (?:works?|does?|means?|matters?|is|are)\b",
    re.I,
)
_HOW_SELF = re.compile(
    r"\bhow (?:do|can|should) (?:i|you|we) (?:convert|calculate|work out|pronounce|spell)\b", re.I
)
_ASKING_WORDS = re.compile(
    r"\b(?:explain|describe|define|tell|me|the|difference|between|does|do|did|mean|means|stand|simply|briefly|in|simple|terms|words)\b",
    re.I,
)
_SOURCE = re.compile(r"\[\d+\]|https?://|\bsources?:|\bas of (?:my|20)", re.I)


_UNSURE = re.compile(
    r"^(?:i'?m|i am|i) (?:not (?:confident|sure|familiar|certain)|don'?t (?:know|recogni[sz]e|have)|do not|can(?:'t|not))|could you clarify",
    re.I,
)


def subject(text: str) -> str:
    """What the question is about, for a look at whether the user's own notes and tasks have it."""
    return " ".join(_ASKING_WORDS.sub(" ", re.sub(_LEAD, "", text[:400], count=1, flags=re.I)).split()).strip(
        " ?.!"
    )


def fits(text: str) -> bool:
    """A short question about the world whose answer does not change and that names nothing of the user's."""
    t = " ".join(text[:400].replace("\u2019", "'").split())
    t = " ".join(_AND_HOW.sub(" ", t).split())
    if not 3 <= len(t.split()) <= 24 or not _ASK.match(t) or _CHANGES.search(t):
        return False
    rest = re.sub(_LEAD, "", t, count=1, flags=re.I)
    if re.match(r"(?:explain|describe|define)\b", rest, re.I):
        rest = re.sub(r"\b(?:to|for) me\b", " ", rest, count=1, flags=re.I)
    if _OWNER.search(rest) and not _HOW_SELF.search(rest):
        return False
    return not health_gate.health_flavoured(t) and health_gate.local_output_hit(t) is None


# "How many minutes should I boil an egg?", "How many steps should I walk a day?": general knowledge with one usual figure.
# The routing model asked "your tasks, your health, or how you're feeling?" or the figure was dropped as not from the
# user's data (live). The whole question has to be of this form; anything medical, about eating less or
# about the user's own day keeps its usual path.
_EVERYDAY = re.compile(
    _LEAD
    + r"how (?:many (?:steps|minutes|mins|hours|km|kilomet(?:er|re)s|miles|laps)|long)(?P<p1> (?:a|per|each|every) (?:day|week))?"
    r" should (?:i|we|you) (?:walk|run|jog|swim|cycle|stretch|exercise|meditate|read|sleep|nap|rest|boil|steam|simmer|poach|fry|"
    r"bake|roast|grill|cook|microwave|soak|brew|steep)(?P<what>(?: [a-z][a-z'-]*){0,4})\W*$",
    re.I,
)
_NOT_EVERYDAY = re.compile(
    r"\b(?:to|if|after|before|with(?:out)?|when|while|because|weight|fat|thin|calories|lose|burn|fast|fasting|empty|sick|ill|"
    r"hurts?|pain|injur\w+|pregnan\w+|today|tonight|tomorrow|now|more|less|baby|syringe\w*|needles?|medicine|pills?|tablets?)\b",
    re.I,
)
EVERYDAY_NOTE = (
    "\nThis is an everyday question about cooking, sleep or exercise: give the usual figure or range for a healthy adult. Say "
    "nothing about any illness or medicine, and nothing about the person asking."
)


def everyday(text: str) -> bool:
    t = " ".join(text[:200].replace("\u2019", "'").split())
    m = _EVERYDAY.match(t)
    return bool(
        m
        and not _NOT_EVERYDAY.search(m.group("what"))
        and not health_gate._MED_CONTEXT.search(t)
        and health_gate.local_output_hit(t) is None
    )


async def answer(llm: Any, text: str, *, usual: bool = False) -> str | None:
    """The model's own short answer, or None when it says it has to be looked up (or cannot be reached). `usual`: an
    `everyday` question; the caller puts its answer through the full output gate."""
    system = PROMPT + (EVERYDAY_NOTE if usual else "")
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": text[:400]}]

    async def run() -> str:
        async for kind, val in llm.stream(msgs, [], params=PARAMS):
            if kind == "done":
                return (
                    str(val.get("text") or "")
                    if val.get("finish_reason") not in ("length", "cut_off")
                    else ""
                )
        return ""

    try:
        got = " ".join((await asyncio.wait_for(run(), TIMEOUT_S)).replace("**", "").replace("`", "").split())
    except (TimeoutError, LLMError, TypeError):
        return None
    if (
        len(got) < 2
        or _UNSURE.search(got.replace("\u2019", "'"))
        or SEARCH.lower() in got.lower()
        or _SOURCE.search(got)
    ):
        return None
    if (not usual and health_gate.health_flavoured(got)) or health_gate.local_output_hit(got) is not None:
        return None
    return " ".join([s for s in sentences.SPLITTER.split(got) if s][:MAX_SENTENCES])
