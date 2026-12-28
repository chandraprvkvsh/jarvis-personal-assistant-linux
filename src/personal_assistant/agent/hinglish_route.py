"""Typed Hinglish and Hindi commands as the English request the rules already answer.

Before: "aaj mera kya plan hai", "abhi kitne baje hain", "meri pipeline kaisi hai", "mere tasks batao" and every command
in Devanagari went to the model (one or two calls, 5 to 12 s each on the shared LAN model); "ek task add karo, rent
bharna hai" was offered as a note; "kal 9 baje meeting ka reminder set karo" was answered with the reminder list.

`english_request(text)` returns the English sentence for a WHOLE command of a known shape, or None:

    aaj mera kya plan hai                      -> what is on my plate today
    ek task add karo, rent bharna hai          -> add a task to rent bharna hai
    kal 9 baje meeting ka reminder set karo    -> remind me to meeting tomorrow at 9
    कल सुबह नौ बजे जिम जाने का रिमाइंडर लगा दो    -> remind me to जिम जाने tomorrow at 9 am
    मेरे रिमाइंडर्स बताओ                         -> what reminders do I have

The shapes are those of voice/hinglish_commands.py (one list for speech and typing). Devanagari is read through
agent/hindi_norm.py `translit`, which this module only calls: the crisis normalisation there is not touched. The
user's own words stay as the title, in the script they were typed in.

`for_turn` is what the turn calls: it leaves alone every sentence an existing rule already reads (see there).

What this never does: it returns None for any text the crisis gate or the gentle check answers (the caller has run both
already; checked again here), it maps no approval word (a "haan" is not a command), and a reminder with no time it could
read stays with the paths that ask "when?". The result is run by the same rules as the English sentence typed by hand,
so the write, its approval tier and its wording are those of the plain command.
"""

from __future__ import annotations

import re
from typing import Any

from personal_assistant.agent import hindi_norm
from personal_assistant.agent.crisis import check_crisis, check_gentle
from personal_assistant.voice.hinglish_commands import _TOKEN, to_english

MAX_CHARS = 240
_DEVANAGARI = re.compile(r"[\u0900-\u097f]")
_LATIN = re.compile(r"[A-Za-z]")
_EDGE = " \t,.;:!?\u0964\u0965\"'()[]"
# words only a Hinglish or Hindi sentence has: a cheap gate so plain English never reaches the patterns
_MARKERS = re.compile(
    r"\b(?:aa?j|kal|mer[aei]|mujhe|muje|karo|kar ?do|kar ?lo|bana ?o|bana ?do|batao|bata ?do|dikhao|dikha ?do|sunao|"
    r"baje|kitne|ya+d|rakhna|rakho|laga ?do|daal ?do|dal ?do|likh ?(?:do|lo)|kaisi|kaisa|kaise|kya|hai|hain|"
    r"baa?ki|agla|agli|tarikh|tareekh|hata ?do|hatao|kar ?dena|kar ?lena)\b",
    re.I,
)
_CASED = re.compile(_TOKEN.pattern, re.I)
# English loan words as `translit` writes them from Devanagari, where the Latin spelling is another word ("नोट" -> "not")
_LOAN = {"not": "note", "ad": "add", "aid": "add", "set": "set", "list": "list", "kol": "call"}
_LOAN_RX = re.compile(r"\b(?:" + "|".join(_LOAN) + r")\b", re.I)
_STATED = re.compile(r"\bho (?:gaya|gya|chuka)\b", re.I)
_TIMED = re.compile(r"\b(?:at \d|in \d+ (?:hour|minute)s?)\b")


def _roman(text: str) -> tuple[str, list[str] | None]:
    """Mixed or Devanagari text as Latin words, and for each Latin token the word to show in a title."""
    if not _DEVANAGARI.search(text):
        return text, _CASED.findall(text)  # typed Latin: the title keeps its capitals ("Priya")
    parts: list[str] = []
    shown: list[str] = []
    for chunk in text.split():
        latin = hindi_norm.translit(chunk)
        if _DEVANAGARI.search(chunk):
            latin = _LOAN_RX.sub(lambda m: _LOAN[m.group(0).lower()], latin)
        tokens = _TOKEN.findall(latin.lower())
        if not tokens:
            continue
        parts.append(latin)
        # one word in, one word out: show the word as typed; anything else (a digit run glued to a word) as romanised
        shown.extend([chunk.strip(_EDGE)] if len(tokens) == 1 else tokens)
    return " ".join(parts), shown


def english_request(text: str) -> str | None:
    """The English request for a whole typed Hinglish / Hindi command, or None. Never raises."""
    t = " ".join((text or "").split())
    if not 3 <= len(t) <= MAX_CHARS:
        return None
    try:
        if check_crisis(t) is not None or check_gentle(t) is not None:
            return None
        latin, shown = _roman(t)
        if latin == t and not _MARKERS.search(latin):
            return None
        if latin != t and (check_crisis(latin) is not None or check_gentle(latin) is not None):
            return None  # the romanised words, before the rewrite, which drops words such as "khatam"
        english = to_english(latin, shown)
        if english is None:
            return None
        if english.startswith("mark the ") and _STATED.search(latin):
            # "X wala task ho gaya hai" states it, it does not order it: the done-statement rule offers a card.
            # With a "?" it asks (the rewrite would lose the mark). The rewritten sentence goes through the checks below.
            if "?" in t:
                return None
            english = english.removeprefix("mark the ").removesuffix(" done") + " ho gaya"
        if english.startswith("remind me to ") and not _TIMED.search(english):
            return None  # no time read: the existing paths ask "when?" (and never make it a task)
        if check_crisis(english) is not None or check_gentle(english) is not None:
            return None
        return english
    except Exception:  # noqa: BLE001 - a reading aid: on any error the sentence is handled as typed
        return None


def for_turn(text: str, now: Any = None) -> str | None:
    """`english_request`, but only for a sentence no existing rule reads: nothing that was read before this module
    existed is read differently. Left exactly as typed:

    - what the fast router matches as typed ("kal subah nau baje gym jaane ka reminder laga do", "mere goals dikhao");
      one exception, "note kar lo ki X", which it saved as the note "kar lo ki X";
    - what the reminder flow reads ("... yaad dila do", "... yaad dilana ki ..."): its question, title and card stay;
    - what the day planner answers ("aaj ka plan batao").
    """
    english = english_request(text)
    if english is None:
        return _romanised_command(text, now)
    try:
        from personal_assistant.agent import intent, nl_when, router
        from personal_assistant.agent.assist import intents as assist_intents

        today = now.date() if now is not None else None
        got = router.route(nl_when.canon_question(text), today=today, now=now)
        if got is not None and not (
            english.startswith("note that ")
            and isinstance(got, router.Match)
            and got.tool == "notes.quick_note"
        ):
            return None
        if not english.startswith("cancel the ") and intent.decide_rules(text).kind == "REMIND":
            return None
        if assist_intents.detect(text, followups=False) is not None:
            return None
    except Exception:  # noqa: BLE001 - when in doubt the sentence stays as typed
        return None
    return english


def _romanised_command(text: str, now: Any = None) -> str | None:
    """A Devanagari sentence of a shape `to_english` does not know ("परसों सुबह 9 बजे बैंक
    जाना याद दिलाना", "रोज़ सुबह 7 बजे दवा याद दिलाना", "बिजली का बिल शुक्रवार तक भरना है, टास्क बना दो") is read as the
    Roman Hinglish the rules already know (agent/routing/hindi.py `romanise`), but ONLY when that form is a reminder or
    a task for those rules: then it is handled exactly like the same sentence typed in Latin letters (same question for
    "parso", same card, same tier). The title is then in Latin letters. Any other Hindi sentence stays as typed."""
    t = " ".join((text or "").split())
    if not 3 <= len(t) <= MAX_CHARS or not _DEVANAGARI.search(t):
        return None
    try:
        from personal_assistant.agent import intent, router
        from personal_assistant.agent.routing import hindi

        rom = hindi.romanise(t)
        if _DEVANAGARI.search(rom) or check_crisis(rom) is not None or check_gentle(rom) is not None:
            return None
        if intent.decide_rules(rom).kind == "REMIND":
            return rom
        today = now.date() if now is not None else None
        got = router.route(rom, today=today, now=now)
        if isinstance(got, router.Match) and got.tool in ("momentum.add_task", "momentum.add_reminder"):
            return rom
        if isinstance(got, router.Reply) and got.pending_title:
            return rom  # a reminder whose time needs one question
    except Exception:  # noqa: BLE001 - a reading aid: on any error the sentence is handled as typed
        return None
    return None
