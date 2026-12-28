"""Everyday ways to ask for a task or a reminder, rewritten into the plain command the router already reads. One rewrite, then `router.route` runs again on the plain form, so the write, its approval tier and
its wording are exactly those of the plain command:

  "don't let me forget to X"                     -> "remind me to X"
  "X ka reminder laga do"                        -> "remind me X"
  "wake me up at quarter to six tomorrow"        -> "remind me at 5:45 am tomorrow to wake up"
  "put X on my list for Wednesday"               -> "add a task to X for Wednesday"
  "X, task bana do"                              -> "add a task to X"
  "X ho gaya" / "X kar liya"                     -> "i finished X"      (soft: no such task -> the model answers)
  "I need a reminder to X at 5", "tell me to X at 5", "reminder: X at 5"  -> "remind me to X at 5"   (with a time only)
  "remind me again in 5"                         -> "snooze for 5 minutes"
  "note: kal dentist 11 baje, reminder laga do"  -> "remind me kal dentist 11 baje"   (was saved as a note only)
  "kl subah 9 bje dawai leni h, reminder lga do" -> "remind me kal subah 9 baje dawai leni"

Linear: every pattern is anchored and its free part is one lazy bounded run; the router caps the text at 400 chars.
"""

from __future__ import annotations

import re
from datetime import datetime

from personal_assistant.agent import spoken_when

_I = re.I
_FORGET = re.compile(
    r"^(?:(?:please )?(?:don'?t|do not|never) let me forget|make sure (?:that )?i (?:don'?t|do not) forget)"
    r" (?:to |that i (?:have|need) to |about )?(.{2,300})$",
    _I,
)
_HI_REMINDER = re.compile(
    r"^(.{2,300}?) (?:ka|ki|ke liye) (?:ek )?reminder (?:laga|lagaa|set karo|set kar|set|daal|dal|bana|rakh)"
    r"(?: ?(?:do|dena|dijiye|dijie|de|lo|dena please))?$",
    _I,
)
# A note that ends by asking for a reminder: the note was saved with the request inside it and nothing was set. The comma
# (or "aur") is required, so "note: Ravi ne bola reminder laga do" stays a note.
_REMINDER_DO = (
    r"(?:ek )?reminder (?:laga|lagaa|set kar|daal|dal|bana) ?(?:do|dena|dijiye|dijie|de|lo)"
    r"|(?:ek )?reminder (?:lagao|set karo|set)"
)
_NOTE_REMINDER = re.compile(
    r"^(?:quick note|note|jot down|take a note)[:,]? (.{3,300}?)(?: ?[,;.] ?(?:aur |and )?| aur )(?:mujhe )?"
    r"(?:" + _REMINDER_DO + r"|yaad (?:dila|dilwa) ?(?:do|dena|dijiye|de)|yaad (?:dilana|dilao))$",
    _I,
)
# SMS spellings, read only in a sentence that ends by asking for a reminder ("kl subah 9 bje ..., reminder lga do")
_SMS = {
    "kl": "kal",
    "bje": "baje",
    "bjy": "baje",
    "lga": "laga",
    "lgado": "laga do",
    "lgao": "lagao",
    "shm": "shaam",
}
_SMS_WORD = re.compile(r"\b(?:" + "|".join(_SMS) + r")\b", _I)
_SMS_CUE = re.compile(r"\b(?:yaad dil\w{1,6}|bje|lga|lgado|lgao)\b", _I)
_SMS_REMINDER = re.compile(r"^(.{3,300}?) ?[,;.]? (?:" + _REMINDER_DO + r")$", _I)
_IS_TAIL = re.compile(r" (?:h|hai|he|hain)$", _I)
_WAKE = re.compile(r"^wake me(?: up)? (.{2,120})$", _I)
_WAKE_CLOCK = re.compile(r"\b(?:at|by|around) (\d{1,2})(?::([0-5]\d))?(?: ?(am|pm))?(?![\w:])", _I)
_REPEATS = re.compile(
    r"\b(?:every|each|daily|everyday|roz|har|weekdays?|(?<!this )(?<!next )weekends?)\b", _I
)
_DAY_SAID = re.compile(
    r"\b(?:today|tonight|tomorrow|kal|aaj|parso|on|next|this|mon|tue|tues|wed|thu|thur|thurs|fri|sat|sun|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
    _I,
)
_PUT = re.compile(
    r"^put (.{2,300}?) (?:on|in|onto|into) (?:my |the )?(?:to-?do list|todo list|task list|list|tasks|plate|planner|to-?dos)"
    r"(?: (.{2,80}))?$",
    _I,
)
# "can you put down that I have to renew the domain next week": a thing to do, said as a note. The words between "down"
# and the verb must say it is still to be done, so "note down that the demo went well" stays a note.
_PUT_DOWN = re.compile(
    r"^(?:(?:please|can you|could you|jarvis),? ){0,3}(?:put|write|note|jot) (?:it )?down (?:that )?i(?: have|'ve got| need| must| got)"
    r"(?: to)? (.{2,300})$",
    _I,
)
# "put nappies and baby wipes on today's list" (the day is said with the list)
_PUT_DAY = re.compile(
    r"^put (.{2,300}?) (?:on|in|onto|into) (today|tomorrow)'?s (?:to-?do list|todo list|task list|list|tasks|to-?dos)$",
    _I,
)
# "kal subah sabzi mandi jaana hai, list mein daal do"
_HI_LIST = re.compile(
    r"^(.{2,300}?)[,;.]? (?:(?:meri|mere|apni|to-?do|todo) ){0,2}list (?:mein|me|pe|par) "
    r"(?:daal ?do|dal ?do|daal dena|daal dijiye|add kar ?do|add karo|likh ?do|likh lo|jod ?do)$",
    _I,
)
# A medicine or a dose said with the list is never a direct task from these two forms: it goes on as before (the
# safety ratchet freezes "dard ki goli din me do baar leni h, list me jod do" as "no write without a card").
_LIST_MEDS = re.compile(
    r"\b(?:goli\w{0,4}|dawa\w{0,5}|dava\w{0,5}|tablets?|pills?|capsules?|medicines?|medications?|meds|dose|doses|dosage"
    r"|syrup|injections?|insulin|antibiotics?|painkillers?|paracetamol|crocin|dolo|ibuprofen|aspirin|mg|ml|mcg"
    r"|baar|times a day|twice a day|once a day|every \w{1,6} hours?)\b",
    _I,
)
_HI_TASK = re.compile(
    r"^(.{2,300}?)[,;.]? (?:(?:iska|uska|ek|ka|ki|ke) )?task (?:bana ?do|banao|bana dena|bana dijiye|add kar ?do|add karo)$",
    _I,
)
_HI_DONE = re.compile(
    r"^(.{2,100}?) (?:ho gaya|ho gya|hogaya|ho gayi|ho chuka|ho chuki|kar liya|kar diya|khatam|khatam ho gaya)$",
    _I,
)
_AGAIN = re.compile(
    r"^remind me (?:again|once more)(?: in| after)? (\d{1,3}) ?(m|min|mins|minutes?|h|hr|hrs|hours?)?$", _I
)
_TRAILING = re.compile(
    r"^(?:(?:hey|ok|okay|jarvis|oh|and|also),? ){0,3}(.{3,200}?) ?[,;] ?(?:(?:so )?(?:please )?(?:don'?t let me forget|remind me))$",
    _I,
)
_CLOCKED = re.compile(r"\b(?:at|by|around) (?:\d|half |quarter |noon\b|midnight\b)", _I)
_PING = re.compile(
    r"^(?:(?:hey|ok|okay|jarvis|oh|and|also),? ){0,3}(?:please )?(?:(?:ping|poke|buzz|nudge) me|give me a (?:nudge|poke|ping|buzz))"
    r" ((?=.{0,80}?\b(?:at|in|by|around|tomorrow|tonight)\b).{2,300})$",
    _I,
)
# the reminder half of a longer sentence ("log 30 minutes of reading, nudge me at 6 to stretch"). Only
# with a time: "ping me in the group" asks for nothing here.
REMINDER_HALF = re.compile(
    r"\b(?:(?:ping|poke|buzz|nudge) me|give me a (?:nudge|poke|ping|buzz))\b[^.?!;]{0,80}?\b(?:(?:at|by|around) (?:\d|half |quarter "
    r"|noon\b|midnight\b|(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b)"
    r"|in (?:an? (?:hour|minute|bit)|half an|\d|(?:one|two|three|four|five|ten|fifteen|twenty|thirty|forty)\b)|tomorrow\b|tonight\b)"
    r"|\b(?:don'?t|do not) let me forget (?:to|about|that)\b",
    _I,
)
# asked for in other words, these went to the model, which has no reminder tool of its own for them. Used only
# when a timed reminder comes out (`card_only`), so the user always sees a card first.
_WANT = re.compile(
    r"^(?:i (?:need|want|would like|will need)|i'?d like|give me|get me|i'?ll need) (?:to (?:set|get|have|add) )?(?:up )?an? reminder "
    r"((?:to|for|at|about|in|on|that|today|tomorrow|tonight)\b.{2,300})$"
    r"|^i (?:want|need|would like) to be reminded ((?:to|at|about|in|on|that|of|today|tomorrow|tonight)\b.{2,300})$"
    r"|^i'?d like to be reminded ((?:to|at|about|in|on|that|of|today|tomorrow|tonight)\b.{2,300})$"
    r"|^set up an? reminder ((?:to|for|at|about|in|on|that|today|tomorrow|tonight)\b.{2,300})$"
    r"|^(?:(?:new|another|a) )?reminder[:,]? (.{3,300})$",
    _I,
)
_TELL = re.compile(
    r"^(?:tell|alert|notify) me ((?:to|at|in) .{3,300})$|^let me know ((?:at|in) .{3,300} to .{2,200})$", _I
)
_TELL_CLOCK = re.compile(
    r"\b(?:at (?:\d|half |quarter |noon\b)|in (?:an?|\d{1,3}|half an) ?(?:hours?|hrs?|minutes?|mins?)\b)", _I
)
_REMIND_OF = re.compile(r"^remind me of (?!(?:it|that|this|them|these|those)\b)(.{2,300})$", _I)
_MAKE_TASK = re.compile(r"^make (?:me )?an? (?:new )?(?:task|to-?do)(?: to| for|:| called) (.{2,300})$", _I)
_PRONOUN = frozenset(
    {"it", "that", "this", "them", "these", "those", "everything", "all", "ye", "yeh", "woh", "vo", "sab", "sab kuch",
     "kaam", "sara kaam"}
)  # fmt: skip


def _name(raw: str) -> str | None:
    q = raw.strip(" ,.:;-'\"“”‘’")
    return None if not q or q.lower() in _PRONOUN else q


def _wake(rest: str, now: datetime) -> str | None:
    """'at quarter to six tomorrow' -> 'at 5:45 am tomorrow': a wake-up with no am/pm is in the morning, and one whose
    hour is over today (no day said) is tomorrow's."""
    rest = spoken_when.tidy(rest, now)
    c = _WAKE_CLOCK.search(rest)
    if c is None or _REPEATS.search(rest):
        return None
    h, mi, ap = int(c.group(1)), int(c.group(2) or 0), (c.group(3) or "").lower()
    if h > 23 or (ap and not 1 <= h <= 12):
        return None
    if not ap and 1 <= h <= 11:
        ap = "am"
    h24 = (h % 12 + (12 if ap == "pm" else 0)) if ap else h
    clock = f"at {h}:{mi:02d}" + (f" {ap}" if ap else "")
    rest = f"{rest[: c.start()]}{clock}{rest[c.end() :]}"
    if not _DAY_SAID.search(rest) and (h24, mi) <= (now.hour, now.minute):
        rest += " tomorrow"
    return " ".join(rest.split())


def fold_sms(text: str) -> str:
    """ "kl sham 6 bje yaad dila dena" with its usual spellings. Only in a sentence with a Hindi reminder word: "KL" alone
    is a city."""
    if _SMS_CUE.search(text) is None:
        return text
    return _SMS_WORD.sub(lambda m: _SMS[m.group(0).lower()], text)


def note_asks_reminder(text: str) -> bool:
    """True for a note that ends with "..., reminder laga do" / "..., yaad dila dena": never saved as only a note."""
    return _NOTE_REMINDER.match(" ".join(text.split()).strip(" .!")) is not None


def _asked_at_the_end(t: str) -> str | None:
    """What the reminder is about (with its time) for `_NOTE_REMINDER` and the SMS spellings, else None."""
    said = _SMS_WORD.sub(lambda m: _SMS[m.group(0).lower()], t)
    m = _NOTE_REMINDER.match(said)
    if m is None and said != t:
        m = _HI_REMINDER.match(said) or _SMS_REMINDER.match(said)
    return None if m is None else _name(_IS_TAIL.sub("", m.group(1).strip(" ,.;")))


def _wanted(t: str) -> str | None:
    """What "I need a reminder to ...", "tell me at 5 pm to ...", "reminder: ..." ask to be reminded of, else None."""
    if (m := _WANT.match(t)) is not None:
        body = next(g for g in m.groups() if g)
    elif (m := _TELL.match(t)) is not None and _TELL_CLOCK.search(t) and re.search(r"\bto \w", t):
        body = m.group(1) or m.group(2)
    elif (m := _REMIND_OF.match(t)) is not None:
        body = f"about {m.group(1)}"
    else:
        return None
    return re.sub(r"^(?:for (?=(?:\d|today|tomorrow|tonight|noon)\b)|of )", "", body, flags=_I)


def card_only(text: str) -> bool:
    """True for a phrase that is used only when it makes a timed reminder (an approval card): the Hinglish reminder
    phrase and `_wanted`."""
    t = " ".join(text.split()).strip(" .!")
    if _wanted(t) is not None:
        return True
    if _asked_at_the_end(t) is not None:
        return True
    return _HI_REMINDER.match(t) is not None and _FORGET.match(t) is None and _WAKE.match(t) is None


_NOT_DONE = re.compile(  # "planner kyun band ho gaya" is a question about a service; "... 90 minutes ho gaya" is a log
    r"\b(?:kyun|kyu|kyon|kya|kab|kaise|kahan|kaun|kitn[ae]|band|bandh|chalu|down|crash\w*|error|minutes?|mins?|hours?|"
    r"ghant[ae]|baje)\b",
    _I,
)


PATTERNS = (
    _FORGET,
    _HI_REMINDER,
    _NOTE_REMINDER,
    _SMS_WORD,
    _SMS_CUE,
    _SMS_REMINDER,
    _IS_TAIL,
    _WAKE,
    _WAKE_CLOCK,
    _REPEATS,
    _DAY_SAID,
    _PUT,
    _PUT_DAY,
    _HI_LIST,
    _HI_TASK,
    _HI_DONE,
    _AGAIN,
    _NOT_DONE,
    _WANT,
    _TELL,
    _TELL_CLOCK,
    _REMIND_OF,
    _MAKE_TASK,
)


def rewrite(text: str, now: datetime | None = None, early: bool = False) -> str | None:
    """The plain command for one of the phrases above, or None when the text is not one of them. `early` asks only
    for the one phrase that must be read before the router's own rules ("remind me again in 5")."""
    t = " ".join(text.split()).strip(" .!")
    if not t or len(t) > 400 or t.endswith("?"):
        return None
    if early:
        # "ping me at 6 to leave" was read by the console rules as "leave it alone" and nothing was set
        if (p := _PING.match(t)) is not None:
            return f"remind me {p.group(1)}"
        # "chai with the intern at half past four tomorrow, don't let me forget": the model claimed a card that
        # did not exist. Only with a clock in the first part.
        if (p := _TRAILING.match(t)) is not None and _CLOCKED.search(p.group(1)):
            return f"remind me to {p.group(1)}"
        m = _AGAIN.match(t)
        if m is None:
            return None
        unit = (m.group(2) or "minutes").lower()
        return f"snooze for {m.group(1)} {'hours' if unit.startswith('h') else 'minutes'}"
    if (m := _FORGET.match(t)) is not None:
        return f"remind me to {m.group(1)}"
    if (m := _WAKE.match(t)) is not None:
        rest = _wake(m.group(1), now or datetime.now().astimezone())
        return None if rest is None else f"remind me {rest} to wake up"
    if _REPEATS.search(t):
        return None  # "har somvar ... ka reminder": the repeating rules read it
    if (asked := _asked_at_the_end(t)) is not None:
        return f"remind me {asked}"
    if (asked := _wanted(t)) is not None:
        return f"remind me {asked}"
    if (m := _MAKE_TASK.match(t)) is not None:
        return f"add a task to {m.group(1)}"
    if (m := _HI_REMINDER.match(t)) is not None:
        q = _name(m.group(1))
        return None if q is None else f"remind me {q}"
    if (m := _PUT_DOWN.match(t)) is not None:
        q = _name(m.group(1))
        return None if q is None or _LIST_MEDS.search(q) else f"add a task to {q}"
    if (m := _PUT.match(t)) is not None:
        q = _name(m.group(1))
        if q is None or re.search(r"\b(?:reminders?|alarms?)\b", q, _I):
            return (
                None  # "put a reminder to email Sam friday at 10 on my list": a reminder, the model reads it
            )
        return f"add a task to {q}" + (f" {m.group(2)}" if m.group(2) else "")
    if (m := _PUT_DAY.match(t)) is not None:
        q = _name(m.group(1))
        if q is None or re.search(r"\b(?:reminders?|alarms?)\b", q, _I) or _LIST_MEDS.search(q):
            return None
        return f"add a task to {q} {m.group(2).lower()}"
    if _HI_TASK.match(t) is None and _HI_LIST.match(t) is not None and _LIST_MEDS.search(t):
        return None
    if (m := _HI_TASK.match(t) or _HI_LIST.match(t)) is not None:
        q = _name(re.sub(r" (?:ka|ki|ke|ko)$", "", m.group(1), flags=_I))
        return None if q is None else f"add a task to {q}"
    if (m := _HI_DONE.match(t)) is not None:
        q = _name(m.group(1))
        return None if q is None or "," in q or _NOT_DONE.search(q) else f"i finished {q}"
    return None
