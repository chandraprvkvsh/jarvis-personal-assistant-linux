"""Catalogue rows WRK-08, WRK-10 and WRK-14: three work requests that had no path of their own.

"log a call with Northwind: they want a pilot" ended as "nothing to log", an email draft request came back as talk about
logging a call, and "help me prepare for the investor call" only asked which call. Whole sentences only, rules only, no
model. The draft and the preparation points are fixed words that state nothing about any person or firm. The call log
always shows an approval card first, naming the deal it matched. It runs after the crisis card and the injection guard
(agent/loop.py).
"""

from __future__ import annotations

import re
from typing import Any

from personal_assistant.agent import health_gate
from personal_assistant.agent.app_reads import MAX_CHARS, clean, norm
from personal_assistant.agent.router import Match
from personal_assistant.security import content_category

INVESTOR_PREP = (
    "Practical points for an investor call. 1: decide the one thing you want from it. "
    "2: rehearse a two-minute summary of the problem, the product and why now. "
    "3: have your real numbers to hand, and say so when you don't know one. "
    "4: be clear on how much you are raising and what it pays for. "
    "5: prepare answers on competitors and the biggest risk. 6: write down two questions for them, "
    "and agree the next step before you hang up."
)

_PREP = re.compile(
    r"^(?:help me )?(?:prepare|prep|get ready) for (?:the |my |an? |our )?(?:investor|vc) (?:call|meeting|pitch)"
    r"(?: today| tomorrow)?$"
)
# a closed list of business topics: an email about anything else (something personal) keeps its old path
_DRAFT = re.compile(
    r"^(?:please )?(?:draft|write|compose)(?: me)? (?:an? )?e-?mail to (?!(?:my|him|her|them|me)\b)"
    r"([\w&.' -]{2,40}?) about (?:the |our |a )?(pilot|demo|proposal|pricing|contract|partnership|follow[- ]up|meeting)\.?$",
    re.IGNORECASE,
)
_LOG = re.compile(
    r"^(?:please )?log (?:a |the )?(call|meeting) with (?:the )?([\w&.' -]{2,40}?)(?: deal)?\s*:\s*(\S.{1,500})$",
    re.IGNORECASE,
)
_SECOND = re.compile(
    r"\b(?:remind me|add (?:a |an |another )?(?:task|follow[- ]?up|reminder)|(?:and|also|then) (?:log|add|send|email|draft|move|mark))\b",
    re.IGNORECASE,
)
MAX_LOG_CHARS = 600
# "email Rahul that I'll be late" was asked "do you mean your tasks, your health, or how you're feeling?"
NO_CONTACT = (
    'I can\'t send messages or make calls from here. I can remind you to do it: say, for example, "remind me in ten minutes" '
    "and what to do."
)
_CONTACT = re.compile(
    r"^(?:please |can you |could you )?(?:(?:send|shoot|drop) (?:an? )?(?:e-?mail|text|message|whatsapp|sms) to|e-?mail|text|message|"
    r"whatsapp|call|phone|ring|dm) (?:my (?:mom|mum|dad|wife|husband|partner|brother|sister|boss|cofounder|team)|mom|mum|dad|"
    r"(?-i:[A-Z])[\w'-]{1,30})(?: (?:that|to say|saying|and say|now|right now|please)\b.{0,200})?[.?!]?$",
    re.IGNORECASE,
)


def fixed(text: str) -> str | None:
    """The fixed words for an email draft or investor call preparation, or None."""
    if not text or len(text) > MAX_CHARS:
        return None
    if (
        _CONTACT.match(text.strip())
        and not _SECOND.search(text)
        and not re.search(r"\b(?:and|then)\b", text, re.I)
    ):
        return NO_CONTACT
    if _PREP.match(norm(text)):
        return INVESTOR_PREP
    m = _DRAFT.match(text.strip())
    if m is None or re.search(r"\b(?:and|then|also)\b", m.group(1), re.IGNORECASE):
        return None
    name, topic = clean(m.group(1), 40), m.group(2).lower()
    return (
        "Here is a draft. I have not sent it: I can't send email from here.\n\n"
        f"Subject: {topic.capitalize()}\n\nHi {name},\n\nI'm writing about the {topic}. "
        "Could we find 30 minutes this week to agree on the next steps?\n\nThanks"
    )


async def call_log(a: Any, text: str) -> Match | str | None:
    """A Match that logs on the one deal that was named (card first), a fixed line when several match, or None: not this
    sentence, no such deal, Business Hub off or down, or private words (the paths that owned those keep them)."""
    m = _LOG.match(text.strip()) if len(text) <= MAX_LOG_CHARS else None
    if m is None:
        return None
    kind, name, note = m.group(1).lower(), m.group(2).strip(), m.group(3).strip()
    if re.search(r"\b(?:and|or)\b", name, re.IGNORECASE) or _SECOND.search(note):
        return None
    if content_category.classify(text) is not None or health_gate.health_flavoured(text):
        return None
    if a.registry.get("business_hub.log_interaction") is None or getattr(a.env, "business_hub", None) is None:
        return None
    pol = a.settings.get_sync().sources.get("business_hub")
    if pol is not None and not pol.enabled:
        return None
    from personal_assistant.tools.coverage import find_deals

    try:
        found = find_deals(name, await a.env.business_hub.deals(None, 50))
    except Exception:  # noqa: BLE001 - the app is down: the other paths say so
        return None
    found = [d for d in found if isinstance(d.get("id"), int)]
    if not found:
        return None
    if len(found) > 1:
        names = "; ".join(clean(d.get("title") or d.get("org_name"), 50) for d in found)
        return f"More than one Business Hub deal matches that: {names}. Nothing was saved. Say the deal's full name."
    deal = found[0]
    label = clean(deal.get("title") or deal.get("org_name"), 50)
    args = {"deal_id": deal["id"], "kind": kind, "summary": f"{kind.capitalize()} on {label}: {note}"[:1000]}
    # "title": the reply quotes the deal's name, so _run_router saves it tainted
    return Match("business_hub.log_interaction", args, "work_call_log", extra={"card": True, "title": label})
