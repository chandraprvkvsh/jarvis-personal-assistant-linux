"""Rules-first routing for the life logger (daybook/ sections 5.1 and 10). Pure functions, no model.

`classify(text)` says whether an utterance is a life-log statement ("ran 5k, skipped breakfast, worked six hours, felt
low"), a history question ("what days did I run this month?"), a "no" to a pending read-back, or none of these (the
turn goes on as before). `queries(text, now)` maps a question to the closed query structure daybook answers.

Linear-time only: token sets and bounded patterns (the suite's ReDoS policy).
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from typing import Any

from personal_assistant.agent import manner
from personal_assistant.agent.daybook import moodwords

__all__ = [
    "bare_fix", "classify", "command_body", "is_cancel", "is_forget", "listing", "log_command", "measured_statement", "queries",
    "respell", "sleep_question", "words",
]  # fmt: skip

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
MAX_CHARS = 2000

# things a person did, ate, drank, slept or felt (EN + Hinglish + common STT forms)
DOING = frozenset(
    """ran run jogged jog walked walk slept sleep soya soyi soye utha uthi gym jim workout worked meditated meditation
    yoga swam swim cycled cycling read reading had ate eaten drank drink drinks skipped skip coffee coffees chai tea
    beer beers wine whisky whiskies whiskey drinks alcohol breakfast lunch dinner brunch snack snacked scrolled scrolling
    youtube insta instagram netflix reels screens screen shipped sent merged emails meetings meeting calls call deep
    steps km k pizza maggi burger samosa salad dal khichdi food sabzi partner mummy papa parents friends treadmill
    bed woke nap napped rest pomodoros pomodoro outreach demo demos prs kiya ki ho gayi daud dauda khana work email
    spent paid bought kharch kharcha rupees rupaye rs played khela kheli cricket football badminton tennis
    baat doston dost
    mum mom maa mother poti pota grandson granddaughter grandkids grandchildren pranayam pranayama nashte nashta
    paratha parathas poha idli dosa dahi roti rotis
    pilates hiit zumba crossfit boxing cardio aerobics stretching swimming running walking jogging
    journaling journalling journaled journal breathing breathwork dhyan study studied studying padhai padhi
    kitaab daudi bhaaga bhaagi cycle""".split()
)  # lines 2-3 of the last five: (family calls and Hinglish meals fell to the chat); the rest:
FEELING = (
    frozenset("felt feel feeling feels mood low sad tired anxious stressed energy strong".split())
    | moodwords.FEELING_TOKENS  # calm, relaxed, shaant, khush, udaas, thaka ...
)
DURATION = frozenset("hour hours hr hrs minutes minute mins min ghanta ghante k km".split())
# "padhi" ("30 minute kitaab padhi"), "daudi", "bhaaga" are past forms too
PAST = frozenset(
    """ran jogged walked slept soya soyi utha uthi worked meditated swam cycled had ate drank skipped scrolled shipped
    sent merged did went spent got took kiya ki gayi done finished ended woke napped called paid bought played khela
    kheli khaya khayi piya gaya gaye bitaye bitaya padhi daudi dauda bhaaga bhaagi studied journaled chalayi chalai
    chalaya""".split()
)
QUESTION_START = frozenset(
    """what how when why which who whom whose where should could can would will is are am do does did kya kaise kab
    kitna kitne kitni kaun""".split()
)
COMMAND_START = frozenset(
    "add create schedule set remind open start stop delete remove cancel turn show list find search plan book move".split()
)
FUTURE = (
    "i'll", "i will", "going to", "gonna", "want to", "need to", "have to", "plan to", "remind me", "tomorrow i",
    "should i", "can you", "could you", "please", "will you",
    # a wish, not something that happened ("I'd kill for eight hours of sleep" was offered as "slept 8 h")
    "i'd kill for", "i would kill for", "i could kill for", "i'd love", "i would love", "i wish i could",
    "if only i could", "i'd give anything for", "i would give anything for",
)  # fmt: skip
REPORTED = ("said", "says", "told me", "podcast", "according to")
CANCEL = re.compile(
    r"^(?:no|nope|nah|nahi|nahin|cancel|cancel that|cancel it|don'?t log (?:it|that)|drop it|scrap that|na|mat karo)$"
)
# "please log ...", "can you log ...", "okay log ...", "jarvis log ...", "uh log ...": the same command
_POLITE = (
    r"(?:(?:please|pls|kindly|ok|okay|so|hey|hi|yo|jarvis|uh{1,5}|um{1,5}|hm{1,5}|can you|could you|would you|will you)"
    r"[ ,]{1,3}){0,5}"
)  # bounded on purpose: linear on "please please please ..." (tests/redos)
_LOG_LEAD = re.compile(r"^" + _POLITE + r"(?:log|daybook|track|record)\b")
_LOG_VERB = re.compile(r"^" + _POLITE + r"(?:log|logged|daybook|track|record|note|add)\b")
_LOG_TAIL = re.compile(
    r"\b(?:log|note) (?:kar|karo|krna|karna)(?: do| lo| dena)?$|\blikh (?:lo|do|dena|lena)$"
)
_NUM_WORDS = (
    "one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|twenty five|thirty|thirty five|forty|"
    "forty five|fifty|sixty|ninety|half|aadha|adha|ek|do|teen|char|paanch|an|a"
)
_AMOUNT = re.compile(
    r"\b(?:\d{1,4}(?:\.\d)?|" + _NUM_WORDS + r")(?: and a half)?[ -]?"
    r"(?:hours?|hrs?|h|minutes?|mins?|min|ghant[ae]|minat|km|kms|k|kilomet(?:er|re)s?|miles?)\b"
)
_NUM_K = re.compile(r"\b\d+(?:\.\d+)?\s?k\b")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower()[:MAX_CHARS])


def is_cancel(text: str) -> bool:
    return bool(CANCEL.match(" ".join(words(text))))


# Spelling slips in the words a log command names (the life logger's own lexicon, daybook/src/daybook/text.py): a closed
# list, each left side is not a word of its own.
_SPELLING = {
    "pilatis": "pilates", "pilattes": "pilates", "pilatees": "pilates", "piliates": "pilates",
    "meditaton": "meditation", "medtation": "meditation", "meditaion": "meditation", "meditiation": "meditation",
    "jurnaling": "journaling", "journalling": "journaling", "journling": "journaling", "jornaling": "journaling",
    "runing": "running", "swiming": "swimming", "cyclng": "cycling", "cyling": "cycling", "yoag": "yoga",
    "yogaa": "yoga", "minuts": "minutes", "mintues": "minutes", "minuets": "minutes", "minites": "minutes",
    "mintes": "minutes", "deepwork": "deep work",
}  # fmt: skip
_SPELL_RX = re.compile(r"\b(?:" + "|".join(_SPELLING) + r")\b", re.I)


def respell(text: str) -> str:
    return _SPELL_RX.sub(lambda m: _SPELLING[m.group(0).lower()], text[:MAX_CHARS]) + text[MAX_CHARS:]


# the model answered "how did I sleep last night?" with a quality nobody had logged
_SLEPT_HOW = re.compile(
    r"^((?:hey jarvis|jarvis|so|and),? )?how (?:well )?did i sleep( last night| yesterday| this week| last week)?[ ?.!]*$",
    re.I,
)


def sleep_question(text: str) -> str:
    """The question "how did I sleep last night?" asks for the logged hours: put as the question the life log answers."""
    m = _SLEPT_HOW.match(" ".join(text.split())) if len(text) <= 80 else None
    return f"how much did I sleep{m.group(2) or ' last night'}?" if m else text


def log_command(text: str) -> bool:
    """A command to log something measured: a log verb ("log", "record", "track", "note", "add ... to my log", with a
    polite lead or a wake word in front) or a Hinglish tail ("... log kar do"), and a duration or a distance. Such a
    sentence is a write request for the log: never a question for Project Wellbeing or the model ("log 25 minutes of
    meditation" was answered by Wellbeing with "logged", and nothing was written)."""
    low = respell(" ".join(text.lower().split())[:300]).rstrip(" .!")
    if low.endswith("?") or not _AMOUNT.search(low):
        return False
    if _LOG_TAIL.search(low):
        return True
    m = _LOG_VERB.match(low)
    if m is None:
        return False
    if low[: m.end()].endswith("add"):
        # "add 30 minutes of yoga to my log": the amount right after "add" ("add a task to ... and add ..." is a task)
        return bool(
            _AMOUNT.match(low, m.end() + 1) and re.search(r"\b(?:to|in) (?:my|the) (?:life ?)?log$", low)
        )
    return True


_BODY_LEAD = re.compile(
    r"^"
    + _POLITE
    + r"(?:log(?:ged)?|daybook|track|record|note|add)\b(?: that i| that| my| a(?= \d)| an(?! hour))?[ :,-]*",
    re.I,
)
_BODY_TAIL = re.compile(
    r"[ ,]{0,3}(?:\b(?:log|note) (?:kar|karo|krna|karna)(?: do| lo| dena)?|\blikh (?:lo|do|dena|lena)"
    r"|\b(?:to|in) (?:my|the) (?:life ?)?log|\bplease)[ .!]{0,3}$",
    re.I,
)


_JOINED = frozenset("and but because so then aur lekin phir kyunki".split())


def measured_statement(text: str) -> bool:
    """A short plain report of something measured that the user did ("aaj 20 minute meditation kiya", "aaj 5 km
    daudi", "meditated for 20 minutes"): one clause, an amount, an activity word and a past form. Not a question, a
    plan or a longer sentence (those keep their own paths)."""
    low = respell(" ".join(text.lower().split())[:300]).rstrip(" .!")
    toks = words(low)
    if low.endswith("?") or not 2 <= len(toks) <= 9 or toks[0] in QUESTION_START or toks[0] in COMMAND_START:
        return False
    tokset = set(toks)
    if tokset & _JOINED or any(f in low for f in FUTURE) or any(r in low for r in REPORTED):
        return False
    return bool(_AMOUNT.search(low) and tokset & DOING and tokset & PAST and not tokset & FEELING)


def command_body(text: str) -> str:
    """What a log command asks to log ("can you record 40 minutes of swimming" -> "40 minutes of swimming"); the text
    itself when it is not a log command."""
    t = " ".join(text.split())
    if not log_command(t):
        return text
    t = _BODY_LEAD.sub("", t, count=1)
    for _ in range(2):
        t = _BODY_TAIL.sub("", t, count=1)
    return t.strip(" ,.:;-") or text


def asked_to_log(text: str) -> bool:
    """The user said "log ..." / "note ...": when nothing can be read in it, that is said."""
    return bool(_LOG_LEAD.match(" ".join(text.lower().split())[:MAX_CHARS]))


def _query_like(low: str, toks: list[str]) -> bool:
    return bool(queries(low, datetime(2026, 1, 5, 12, 0)))  # the shape only; dates do not matter here


_CORRECTION = re.compile(
    r"^(?:correction|actually|sorry|no,? it was|it was)\b"
    r"|\bnot (?:\d{1,4}|one|two|three|four|five|six|seven|eight|nine|ten|forty five|forty|fifty|thirty)\b"
)


# "no, that was lunch", "nahi, wo dinner tha", "actually it was breakfast not lunch": a meal filed under the wrong slot
_SLOT = r"(?:breakfast|lunch|dinner|brunch|snack|nashta|dopahar ka khana|raat ka khana|subah ka nashta)"
_SLOT_FIX = re.compile(
    r"^(?:(?:no|nahi|nahin|actually|sorry|wait|correction|oops),? )?(?:that|it|wo|woh) (?:was |tha |thi )?"
    + _SLOT
    + r"(?: tha| thi)?(?:,? not "
    + _SLOT
    + r")?$"
)
# "no wait, the cab was 210": a number put right by naming the thing (daybook finds the entry, or asks)
_NAMED_FIX = re.compile(
    r"^(?:no|nahi|sorry|oops),? wait,? (?:the |my )?[a-z]+(?: [a-z]+)? (?:was|were|is) \d{1,6}(?:\.\d)?\b"
)
# "actually it was 1500" right after a read-back: a bare number put right, about what was just logged
_BARE_FIX = re.compile(
    r"^(?:actually|sorry|oops|correction|no|nahi|nahin),? (?:wait,? )?(?:it was|that was|make it|make that) "
    r"(?:rs\.? ?)?\d{1,6}(?:\.\d{1,2})?(?: (?:rupees|rs|minutes|mins|min|hours|hrs|hr|km|k))?"
    r"(?:,? not (?:rs\.? ?)?\d{1,6}(?:\.\d{1,2})?)?$"
)


def bare_fix(text: str) -> bool:
    return bool(_BARE_FIX.match(" ".join(text.lower().split())[:200].rstrip(".! ")))


# a question about the user's own past ("did I", "have I", "maine", "kitna") that names something the log holds
_ASK_SELF = re.compile(r"\b(?:did i|have i|had i|was i|i had|i did|maine|mera|meri|kitna|kitni|kitne|kab)\b")
_ASK_WORDS = frozenset(
    """coffee coffees chai tea beer beers wine alcohol drink drank spend spent kharch kharcha run ran gym workout
    walk walked sleep slept soya soyi neend meditate meditated read work worked kaam deep eat ate khaya khayi
    yoga swim cycle steps exercise exercised workouts pranayam pranayama meditation daud dauda daudi""".split()
)
_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_LIST_EN = re.compile(
    r"^(?:so |and |ok |okay |hey |jarvis,? )?(?:what|which things|what all) (?:did|have|had) i "
    r"(eat|eaten|have|had|drink|drunk|log|logged|do|done)\b(?: for (breakfast|lunch|dinner))?"
)
_LIST_HI = re.compile(r"\b(?:maine )?(?:aaj |kal )?(?:maine )?kya (khaya|khayi|piya|pi|kiya|log kiya)\b")
_LIST_KIND = {"eat": "food", "eaten": "food", "have": "food", "had": "food", "khaya": "food", "khayi": "food",
              "drink": "drink", "drunk": "drink", "piya": "drink", "pi": "drink"}  # fmt: skip


_LIST_SHOW = re.compile(
    r"^(?:please )?(?:show|read|tell|give)(?: me)? (?:my|the|(?:today|yesterday)'?s) (?:life ?)?log\b(?! file| files| in| out)"
    r"|^what(?:'s| is) in (?:my|(?:today|yesterday)'?s) (?:life ?)?log\b|\b(?:aaj|kal) ka log\b|\bmer[ai] (?:aaj|kal) k[ai] log\b"
    # "summarise my logs for today" is the same stored-entries listing, whole sentence only
    r"|^(?:please )?(?:summari[sz]e|sum up|give me a summary of) (?:my|(?:today|yesterday)'?s) (?:life ?)?logs?"
    r"(?: for (?:today|yesterday))?$"
)
# "forget what I told you about my sleep", "delete the last one", "meri sleep ki entries hata do": a request to remove
# log entries. Never a task, reminder, note, email or memory, and never the bare "forget it" (a cancel).
_FORGET_LEAD = re.compile(
    r"^(?:please |can you |could you |jarvis,? )?(?:forget|delete|remove|erase|wipe|clear)\b"
)
_FORGET_TAIL = ("hata do", "mita do", "delete kar do", "delete karo")  # "meri sleep ki entries hata do"
_NOT_LOG_THING = re.compile(r"\b(?:task|tasks|reminder|reminders|remind|todo|note|notes|email|emails|draft|event|"
                            r"meeting|alarm|memory|memories|file|files|message|contact|deal)\b")  # fmt: skip
_LOG_THING = re.compile(
    r"\b(?:log|logs|logged|entry|entries|sleep|food|meal|meals|mood|drinks?|coffee|tea|chai|workouts?|runs?|spend|"
    r"spending)\b"
)
_LAST_ONE = re.compile(r"\blast (?:one|entry)\b")


def is_forget(text: str) -> bool:
    low = " ".join(text.lower().split())[:300].rstrip(" .!")
    if _NOT_LOG_THING.search(low):
        return False
    named = bool(_LOG_THING.search(low))
    if _FORGET_LEAD.match(low):
        return named or bool(_LAST_ONE.search(low))
    return named and low.endswith(_FORGET_TAIL)


def forget_names_the_log(text: str) -> bool:
    """False for "delete the last one": only about the log when a log read-back came just before it."""
    return bool(_LOG_THING.search(" ".join(text.lower().split())[:300]))


def listing(text: str, now: datetime) -> dict[str, Any] | None:
    """{"day", "kind": food | drink | all, "slot"} for "what did I eat on Monday", "aaj maine kya khaya", "what did I
    log yesterday"; None when the sentence is not a question about one day of the user's own log."""
    low = " ".join(text.lower().replace("?", " ").split())[:200]
    m = _LIST_EN.search(low)
    slot = None
    if m is not None:
        verb, slot = m.group(1), m.group(2)
    elif _LIST_SHOW.search(low) or re.match(r"^what have i logged\b", low):
        verb = "log"
    else:
        h = _LIST_HI.search(low)
        if h is None:
            return None
        verb = h.group(1)
    today = _logical_today(now)
    day = today
    if _LAST_N.search(low) or re.search(
        r"\b(?:(?:this|last) (?:week|month)|is hafte|pichhle hafte|is mahine)\b", low
    ):
        if "last month" in low:
            end = today.replace(day=1) - timedelta(days=1)
            first, last = end.replace(day=1).isoformat(), end.isoformat()
        else:
            first, last = _range(low, now, "month")
        return {"day": first, "to": last, "kind": _LIST_KIND.get(verb, "all"), "slot": slot}
    if "yesterday" in low or "last night" in low or re.search(r"\bkal\b", low):
        day = today - timedelta(days=1)
    else:
        for i, name in enumerate(_WEEKDAYS):
            if re.search(r"\b" + name + r"\b", low):
                day = today - timedelta(days=(today.weekday() - i) % 7)
                break
    return {"day": day.isoformat(), "kind": _LIST_KIND.get(verb, "all"), "slot": slot}


# "how many minutes of exercise this week?" and its close forms: a sum over the user's own
# stored entries, by code. Whole sentence only.
_EX = r"(?:exercise|exercising|working out|work ?outs?|training)"
_EX_WHEN = r"(?P<when>today|yesterday|this week|last week)"
_EX_MINUTES = re.compile(
    rf"^(?:so |and |ok |okay |hey |jarvis,? )?(?:how (?:many (?:minutes|mins|hours)|much time|much|long)) "
    rf"(?:(?:of |on )?{_EX}(?: (?:did i (?:do|log|get|get in)|have i (?:done|logged|got)))?"
    rf"|(?:did i|have i) (?:exercised?|work(?:ed)? out|train(?:ed)?|spen[dt] {_EX}))(?: so far)? {_EX_WHEN}(?: so far)?$"
)


def exercise_range(text: str, now: datetime) -> tuple[str, str, str] | None:
    """(from, to, the words for it) when `text` asks for the user's minutes of exercise in one stretch of days."""
    m = _EX_MINUTES.match(" ".join(text.lower().replace("?", " ").split())[:200].rstrip(" ."))
    if m is None:
        return None
    when, today = m.group("when"), _logical_today(now)
    mon = today - timedelta(days=today.weekday())
    a, b = {"today": (today, today), "yesterday": (today - timedelta(days=1),) * 2, "this week": (mon, today),
            "last week": (mon - timedelta(days=7), mon - timedelta(days=1))}[when]  # fmt: skip
    return a.isoformat(), b.isoformat(), when


# "correction: the run was 40 minutes, not 32". daybook has no rule for the length of a
# session logged by distance. Whole sentence, digits only, and it must say it is a correction ("correction", "not 32").
_SESSION = {"run": "exercise.run", "walk": "exercise.walk", "swim": "exercise.swim", "ride": "exercise.cycle",
            "gym": "exercise.gym", "gym session": "exercise.gym", "workout": "exercise.gym"}  # fmt: skip
_MINUTES_FIX = re.compile(
    r"^(?P<lead>(?:(?:correction|actually|sorry|oops|no|wait)[,:]? ){0,2})(?:the|my|that|today's|this morning's) "
    r"(?P<what>gym session|run|walk|swim|ride|gym|workout)(?: today| this morning| this evening)? (?:was|took) "
    r"(?P<new>\d{1,4}) ?(?:minutes|mins|min)(?:,? not (?P<old>\d{1,4})(?: ?(?:minutes|mins|min))?)?$"
)


def minutes_fix(text: str) -> tuple[str, int, int | None] | None:
    """(entry type, the right minutes, the wrong minutes or None) for a session's length put right."""
    m = _MINUTES_FIX.match(" ".join(text.lower().split())[:160].rstrip(" .!"))
    if m is None or not (m.group("lead") or m.group("old")) or not 1 <= int(m.group("new")) <= 1440:
        return None
    return _SESSION[m.group("what")], int(m.group("new")), int(m.group("old")) if m.group("old") else None


_TASK_HALF = re.compile(
    r"\b(?:tasks?|todos?|reminders?) (?:add|daal|dal|laga|bana|set)\w*\b|\b(?:add|create|set|make) (?:a |an |one )?(?:new )?"
    r"(?:task|todo|reminder)\b|\bremind me\b|\byaad dila\w*"
)


def _is_nk(tok: str) -> bool:
    """'8k', '5.5k' (no regex: linear whatever the token)."""
    num = tok[:-1]
    return tok.endswith("k") and 0 < len(num) <= 6 and num.replace(".", "", 1).isdigit()


# "... remind me an hour before": the time hangs off something said earlier in the same sentence
EVENT_REMINDER = re.compile(
    r"\bremind me (?:about (?:it|that) )?(?:an?|half an|a few|\d{1,3}) ?(?:hours?|hrs?|minutes?|mins?|days?) "
    r"(?:before|earlier|ahead|prior)\b"
)


_ASKS_FOR_HELP = re.compile(
    r"(?:^|[.,;!?] )(?:please |so |can you |could you )?(?:give|suggest|recommend) me\b"
)
_ASKS_WHAT_TO_DO = re.compile(
    # "i had a terrible night's sleep and three deadlines today what do i do": a question about the day, not an entry
    r"\bwhat (?:do|should|can) i (?:do|drop|skip|cut|move)\b"
)
# "I feel guilty for not visiting my parents" was logged as "time with family": what did not happen is not an entry
_LONELY = frozenset(
    {"lonely", "akela", "akeli", "akelapan", "loneliness"}
)  # said to be heard, not filed as a mood
_FEELS_NOT_DONE = re.compile(r"\bfeel(?:ing)?\b.{0,40}\b(?:for|about) not [a-z]{2,20}ing\b")


# "kal subah gym jaana hai, ... yaad dila dena": a plan and the reminder for it, one request
HI_PLAN_REMINDER = re.compile(r"\b(?:kal|parso|aaj)\b[^.?!]{0,80}?\bhai\b[^.?!]{0,60}?\byaad (?:dila|dilaa)")
_NUDGE = re.compile(
    r"^(?:(?:hey|ok|okay|jarvis|oh|and|also),? ){0,3}(?:please )?(?:(?:ping|poke|buzz|nudge) me|give me a nudge)\b"
)


def reminder_request(low: str) -> bool:
    return any(p.search(low) for p in (EVENT_REMINDER, HI_PLAN_REMINDER, _NUDGE))


_NOTE_ASKED = re.compile(
    r"^(?:(?:please|can you|could you|jarvis)[ ,]{1,2}){0,2}(?:save|take|make|write) (?:a |the )?(?:quick )?note\b"
)
# a note about something else, not the user's own doing ("note that I did yoga" is still a log)
_NOTE_THAT = re.compile(
    r"^(?:(?:please|can you|could you|jarvis)[ ,]{1,2}){0,2}note that (?!(?:i|i'm|i've|i’m|i’ve|we|maine|my)\b)"
)
_QUARREL = re.compile(r"\b(?:fight|fought|argument|argued|quarrel(?:led|ed)?|jhagda|jhagde|ladai)\b")


def classify(text: str) -> str | None:
    """'log' | 'query' | 'ask' | 'forget' | None. Conservative: when unsure, None (the old paths keep the turn). 'ask' is a
    question about the user's own past that daybook may or may not be able to answer."""
    low = " ".join(text.lower().split())[:MAX_CHARS]
    toks = words(low)
    if not toks:
        return None
    if _NOTE_ASKED.match(low):
        return None  # "save a note that the server bill was 4200 rupees" was logged as an expense
    if _NOTE_THAT.match(low) and not any(c.isdigit() for c in low) and not set(toks) & DURATION:
        return None  # "note that the demo went well" was logged as "demo"
    if _QUARREL.search(low):
        return None  # "I had a fight with my partner" was logged as time together
    if reminder_request(low):
        return (
            None  # "... yaad dila dena", "nudge me ... gym bag", "... remind me an hour before" logged "gym"
        )
    if _query_like(low, toks) or listing(low, datetime(2026, 1, 5, 12, 0)) is not None:
        return "query"
    if exercise_range(low, datetime(2026, 1, 5, 12, 0)) is not None:
        return "query"
    if minutes_fix(low) is not None:
        return "log"
    if _ASKS_FOR_HELP.search(low) and not any(c.isdigit() for c in low):
        return None  # "I've had a rough afternoon, give me one small thing ..." asks; it is not an entry
    if _ASKS_WHAT_TO_DO.search(low) and not log_command(low) and not _LOG_LEAD.match(low):
        return None  # "slept 5 hours and the deck is due today, what should I drop": the question gets the answer
    if (
        (_FEELS_NOT_DONE.search(low) or set(toks) & _LONELY)
        and not log_command(low)
        and not _LOG_LEAD.match(low)
    ):
        return None
    if is_forget(low):
        return "forget"
    if (
        (manner.lets_off_steam(low) or manner.cofounder_trouble(low))
        and not any(c.isdigit() for c in low)
        and not set(toks) & DURATION
        and not log_command(low)
        and not _LOG_LEAD.match(low)
    ):
        return None  # "I just need to vent. The investor meeting went badly" was answered "nothing to log in that"
    from personal_assistant.agent.daybook import moodwords

    if moodwords.read_check(low) is not None:
        return "log"  # "mood check: feeling focused, 4 out of 5"
    from personal_assistant.agent.router import _DECISION  # lazy: router imports this module's helpers

    if _DECISION.match(low.strip()):
        return None  # "log a decision: ..." is the decision log's (rituals), not a life log
    from personal_assistant.agent.task_phrases import REMINDER_HALF

    if _TASK_HALF.search(low) or REMINDER_HALF.search(low):
        # "mummy ko call karne ka task add karo aur 30 minute yoga kiya": a task command rides in the same
        # sentence, so the compound path runs each half on its own (the logger alone dropped the task without a word)
        return None
    if _SLOT_FIX.match(" ".join(toks)) or _NAMED_FIX.match(low) or bare_fix(low):
        return (
            "log"  # a bare number: only right after a read-back (turn.handle), else the chat keeps the turn
        )
    if _LOG_LEAD.match(low) and len(toks) > 1 and toks[1] not in ("in", "out", "off"):
        return "log"
    if log_command(low) and not low.endswith("?"):
        return "log"  # "note 20 minutes of walking", "can you record ...", "add 30 minutes of yoga to my log"
    # "did 30 min yoga" states it; "did I ...", "did you ..." ask
    did_states = (
        toks[0] == "did" and len(toks) > 1 and (toks[1].isdigit() or toks[1] in ("a", "an", "some", "my"))
    )
    if low.rstrip().endswith("?") or (toks[0] in QUESTION_START and not did_states):
        # daybook decides whether it is a history question it can answer; anything else stays with the chat paths
        return "ask" if _ASK_SELF.search(low) and set(toks) & _ASK_WORDS else None
    if toks[0] in COMMAND_START:
        return None
    if any(r in low for r in REPORTED):
        return None
    tokset = set(toks)
    if (
        tokset & {"kitna", "kitni", "kitne", "kab"}
        and tokset & _ASK_WORDS
        and not any(t.isdigit() for t in toks)
    ):
        return "ask"  # "aaj kitna kharch hua": asked without a question mark; daybook decides
    doing = tokset & DOING | ({"k"} if _NUM_K.search(low) or any(_is_nk(t) for t in toks) else set())
    past = tokset & PAST
    has_qty = bool(tokset & DURATION) or bool(_NUM_K.search(low)) or any(t.isdigit() for t in toks)
    if any(f in low for f in FUTURE) and not past:
        return None
    if tokset & {"weight", "weighed", "wajan", "vajan"} and any(t.isdigit() for t in toks):
        return "log"  # "weight 72.5 kg this morning": only with the number
    if not doing:
        return None  # a feeling alone ("felt low") stays with the advice path: it may be a wish to talk
    if past or has_qty or len(doing) >= 2 or (tokset & FEELING and doing - {"work", "email"}):
        return "log"
    if _CORRECTION.search(low):  # "correction on last night, it was three beers not two": a log about a log
        return "log"
    return None


# ---------------------------------------------------------------- queries
_RANGE_WORDS = (
    ("this week", "week"), ("is hafte", "week"), ("last week", "last_week"), ("pichhle hafte", "last_week"),
    ("this month", "month"), ("is mahine", "month"), ("today", "today"), ("aaj", "today"),
)  # fmt: skip
_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november",
           "december")  # fmt: skip
_LAST_N = re.compile(r"\blast (\d{1,3}) days\b")
_TYPE_WORDS = (
    ("deep work", "work.deep"), ("deep walk", "work.deep"), ("gym", "exercise.gym"), ("ran", "exercise.run"),
    ("run", "exercise.run"), ("running", "exercise.run"), ("daud", "exercise.run"), ("kilomet", "exercise.run"),
    ("km", "exercise.run"), ("meditat", "habit.meditation"), ("sleep", "sleep.duration"), ("slept", "sleep.duration"),
    ("drink", "drink.alcohol"), ("pi thi", "drink.alcohol"), ("alcohol", "drink.alcohol"), ("work", "work.*"),
    ("kaam", "work.*"),
)  # fmt: skip


def _logical_today(now: datetime) -> date:
    return now.date() - timedelta(days=1) if now.hour < 4 else now.date()


def _range(low: str, now: datetime, default: str) -> tuple[str, str]:
    today = _logical_today(now)
    mon = today - timedelta(days=today.weekday())
    m = _LAST_N.search(low)
    if m:
        n = max(1, min(int(m.group(1)), 366))
        return (today - timedelta(days=n - 1)).isoformat(), today.isoformat()
    for i, name in enumerate(_MONTHS):
        if f"in {name}" in low:
            year = today.year if i + 1 <= today.month else today.year - 1
            start = date(year, i + 1, 1)
            end = (date(year + (i == 11), (i + 1) % 12 + 1, 1)) - timedelta(days=1)
            return start.isoformat(), min(end, today).isoformat()
    which = default
    for w, k in _RANGE_WORDS:
        if w in low:
            which = k
            break
    if which == "week":
        return mon.isoformat(), today.isoformat()
    if which == "last_week":
        return (mon - timedelta(days=7)).isoformat(), (mon - timedelta(days=1)).isoformat()
    if which == "today":
        return today.isoformat(), today.isoformat()
    return today.replace(day=1).isoformat(), today.isoformat()


def _type_in(low: str) -> str | None:
    """The first type named (by position; the longer word wins a tie, so "deep work" beats the "work" inside it)."""
    best: tuple[int, int, str] | None = None
    for w, t in _TYPE_WORDS:
        m = re.search(r"\b" + re.escape(w), low)
        if m and (best is None or (m.start(), -len(w)) < (best[0], best[1])):
            best = (m.start(), -len(w), t)
    return best[2] if best else None


def queries(text: str, now: datetime) -> list[dict[str, Any]]:
    """The closed query structures asked in `text`, in order (a sentence may ask two things). Empty: not a query."""
    low = " ".join(text.lower().split())[:500]
    out: list[tuple[int, dict[str, Any]]] = []

    def add(pos: int, q: dict[str, Any]) -> None:
        out.append((pos, q))

    if (
        (i := low.find("hitting my rules")) != -1
        or (i := low.find("my scorecard")) != -1
        or (i := low.find("rules ka")) != -1
    ):
        f, t = _range(low, now, "week")
        add(i, {"metric": "scorecard", "from": f, "to": t})
    if (i := low.find("good-food days")) != -1 or (i := low.find("good food days")) != -1:
        f, t = _range(low, now, "month")
        add(i, {"metric": "days", "type": "food.meal", "where": {"quality": "good"}, "from": f, "to": t})
    m = re.search(r"\b(?:which|what) (?:week)?days did i hit (\w+) hours? of deep work", low)
    if m:
        hours = {"two": 2, "three": 3, "four": 4, "five": 5, "six": 6}.get(m.group(1), None)
        if hours is None and m.group(1).isdigit():
            hours = int(m.group(1))
        if hours:
            f, t = _range(low, now, "week")
            add(m.start(), {"metric": "days", "type": "work.deep", "where": {"min_minutes": hours * 60, "weekdays": True},
                            "from": f, "to": t})  # fmt: skip
    m = re.search(r"\bwhat days did i\b|\bwhich days did i\b", low)
    if m and "hit" not in low[m.end() : m.end() + 6]:
        typ = _type_in(low[m.end() :])
        if typ and typ != "work.*":
            f, t = _range(low, now, "month")
            add(m.start(), {"metric": "days", "type": typ, "from": f, "to": t})
    m = re.search(
        r"\bhow much (?:deep work |deep walk )?(?:did i|have i|i)\b|\bhow much deep (?:work|walk)\b|\bkitna kaam\b",
        low,
    )
    if m:
        typ = _type_in(low[m.start() :]) or "work.*"
        if typ in ("work.*", "work.deep"):
            f, t = _range(low, now, "week")
            add(m.start(), {"metric": "sum", "type": typ, "unit": "min", "from": f, "to": t})
    m = re.search(r"\bwhen did i last\b|\blast time kab\b|\bwhen was the last time i\b", low)
    if m:
        typ = _type_in(low[m.start() :]) or "drink.alcohol"
        q: dict[str, Any] = {"metric": "last", "type": typ}
        if "weekday" in low[m.start() :]:
            q["where"] = {"weekday": True}
        add(m.start(), q)
    m = re.search(r"\bhow many times did i\b|\bkitne din\b|\bhow many days did i\b", low)
    if m:
        typ = _type_in(low[m.start() :]) or _type_in(low)
        if typ and typ != "work.*":
            f, t = _range(low, now, "month")
            add(m.start(), {"metric": "count_days", "type": typ, "from": f, "to": t})
    m = re.search(r"\baverage sleep\b|\bavg sleep\b|\bhow much did i sleep\b", low)
    if m:
        f, t = _range(low, now, "week")
        add(m.start(), {"metric": "avg", "type": "sleep.duration", "unit": "min", "from": f, "to": t})
    m = re.search(
        r"\btotal (?:kilometres|kilometers|km) run\b|\bhow (?:many|much) (?:km|kilometres|kilometers) did i run\b",
        low,
    )
    if m:
        f, t = _range(low, now, "month")
        add(m.start(), {"metric": "sum", "type": "exercise.run", "unit": "km", "from": f, "to": t})
    m = re.search(r"\bdid i run more this week or last\b", low)
    if m:
        today = _logical_today(now)
        mon = today - timedelta(days=today.weekday())
        add(m.start(), {"metric": "compare_sum", "type": "exercise.run", "unit": "km",
                        "ranges": [[mon.isoformat(), today.isoformat()],
                                   [(mon - timedelta(days=7)).isoformat(), (mon - timedelta(days=1)).isoformat()]]})  # fmt: skip
    out.sort(key=lambda x: x[0])
    seen: list[dict[str, Any]] = []
    for _p, q in out:
        if q not in seen:
            seen.append(q)
    return seen
