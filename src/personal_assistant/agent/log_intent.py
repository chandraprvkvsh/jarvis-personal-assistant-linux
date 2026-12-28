"""Voice logging proposals (ADVICE-DESIGN section 6): turn "aaj gym gaya" into ONE proposed write, never a write.

`propose_log(text)` returns a `LogProposal` (tool, args, a short read-back sentence, the approval class, and the facts the
integrator needs: the target was chosen by the classifier, never matched by the router, so convenience mode cannot apply
and the action is forced to CONFIRM), a `Clarify` (the one fixed question), or `Unsupported` (a spoken reason).

Targets are real tools only (checked by tests against the registry's argument models):
food, sleep, mood, a measured activity   -> vitalis.quick_log        (HEALTH: physical approval only)
  (structured fields - food meal/items/slot/when, the user's quality word kept in the meal text;
   mood mood/rating 1-5/notes; sleep night_of (last night)/quality/bed/wake/notes)
symptom                                  -> vitalis.log_symptom      (HEALTH)
gym, partner time                        -> focus_shield.log_life     (class A; partner time = stored kind relationship_time,
                                                                       minutes only, no name)
a distraction with minutes               -> focus_shield.log_distraction (class A)
deep work                                -> balance.log              (class A, Planner Balance)
water, a nap                             -> notes.quick_note         (Vitalis has no table for them)
meeting or call with a contact           -> business_hub.log_interaction (class A)
a task                                   -> momentum.add_task        (class B)
anything else, family calls              -> notes.quick_note         (class A)
Free text only ever lands in a text field (note, summary, title); tool names and enums are fixed here.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any

from personal_assistant.agent import intent as _intent
from personal_assistant.agent.crisis import check_crisis
from personal_assistant.agent.policy import VOICE_CLASS
from personal_assistant.agent.router import _DUR as _DUR_RX
from personal_assistant.agent.router import _words_to_digits

MAX_READBACK_WORDS = 25
HEALTH_TOOLS = frozenset({"vitalis.quick_log", "vitalis.log_symptom", "vitalis.capture"})
_AREA = {
    "vitalis.quick_log": "Vitalis",
    "vitalis.log_symptom": "Vitalis",
    "focus_shield.log_life": "Focus",
    "business_hub.log_interaction": "Work",
    "momentum.add_task": "Planner",
    "notes.quick_note": "Notes",
    "balance.log": "Planner Balance",
    "focus_shield.log_distraction": "Focus",
}


@dataclass(frozen=True)
class LogProposal:
    tool: str
    args: dict[str, Any]
    readback: str  # plain words, <= 25 words, ends with a question
    approval_class: str  # "A" | "B" | "HEALTH"
    classifier_chosen: bool = True  # never router-matched: forces CONFIRM, no convenience mode
    idempotency_seed: str = ""  # stable for the same write on the same day; the action id is derived from it


@dataclass(frozen=True)
class Clarify:
    question: str = _intent.CLARIFY_QUESTION


@dataclass(frozen=True)
class Unsupported:
    reason: str  # a sentence that is safe to speak
    code: str = "unsupported"
    notes: tuple[str, ...] = field(default=())


def approval_class_for(tool: str) -> str:
    """ "A", "B", "HEALTH" (health data: physical approval only) or "PHYSICAL" (any other tool outside the voice allowlist)."""
    if tool in HEALTH_TOOLS:
        return "HEALTH"
    vc = VOICE_CLASS.get(tool)
    return vc.value if vc is not None and vc.value in ("A", "B") else "PHYSICAL"


def _seed(tool: str, args: dict[str, Any], today: date) -> str:
    blob = json.dumps([tool, args, today.isoformat()], sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _words(s: str, n: int) -> str:
    w = s.split()
    return " ".join(w[:n]) + ("…" if len(w) > n else "")


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip(" ,.:;-")


# ---- body extraction --------------------------------------------------------------------------------------------
# `(?<![, ])[, ]*+`: a run of commas/spaces is tried once from its start, not from every position in it (50k spaces took
# 21 s before). The leftmost match always started at the run's start anyway, so the result is the same.
_HINGLISH_TAIL = re.compile(
    r"(?<![, ])[, ]*+\b(?:(?:ye |isko |isse |ise )?(?:likh|lik)(?:h)? ?(?:do|lo|dena|lena|de|le|o)|(?:note|log|add|save) (?:kar|karo|krna|karna)(?: do| lo| dena)?)\b[ .!]*$",
    re.I,
)
_LEAD_FILL = re.compile(
    r"^(?:(?:please|pls|hey|ok|okay|yo|assistant|can you|could you|would you)[, ]+)+", re.I
)


def _body(raw: str) -> str:
    from personal_assistant.agent.daybook.route import command_body

    t = _LEAD_FILL.sub("", command_body(_intent.normalize(raw)))  # "can you record ...", "... to my log"
    t = _intent._LOG_CUE_START.sub("", t, count=1)
    t = _HINGLISH_TAIL.sub("", t)
    t = _intent._LOG_CUE_HINGLISH.sub(" ", t)
    t = re.sub(r"(?i)^(?:that|this|ki|ye|yeh)\s+", "", _clean(t))
    return _clean(re.sub(r"(?i)^(?:task|todo|to-do)\b[ :,-]*|^add (?:a )?(?:task|todo)\b[ :,-]*", "", t))


# `(?<!\d)\d++`: a digit run is tried once from its first digit (a 50k run of digits was quadratic)
_DURATION = re.compile(
    r"((?<!\d)\d++(?:\.\d++)? ?(?:hours?|hrs?|h|minutes?|mins?|m)\b|an? hour|half an? hour|one hour)", re.I
)


def _minutes(text: str) -> int | None:
    from personal_assistant.agent.router import parse_duration

    m = _DURATION.search(_hi_hours(text))
    if not m:
        return None
    mins = parse_duration(m.group(1))
    return mins if mins and 1 <= mins <= 1440 else None


# exercise named with minutes ("logged 35 minutes of badminton"): a Vitalis activity, never a distraction
SPORTS = (
    r"badminton|pilates|tennis|squash|cricket|football|basketball|volleyball|stretching|stretches|cardio|weights|lifting|"
    r"strength training|zumba|dance|dancing|hiit|crossfit|skipping|push-?ups|squats|planks?|treadmill|trek|trekking|"
    r"climbing|boxing|rowing|surya namaskar|pranayama|sports?"
)
_RX = {
    "symptom": re.compile(rf"{_intent._W}{_intent._SYMPTOM}\b", re.I),
    "sleep": re.compile(rf"{_intent._W}{_intent._SLEEP}\b", re.I),
    "gym": re.compile(rf"{_intent._W}{_intent._GYM}\b", re.I),
    "move": re.compile(
        rf"{_intent._W}(?:walk|walked|walking|run|ran|running|jog|jogged|jogging|yoga|swim|swam|swimming|cycled|cycling|hike|hiked|hiking|"
        rf"daudi|dauda|daude|bhaaga|bhaagi|cycle chala\w+|{SPORTS})\b",
        re.I,
    ),
    "partner": re.compile(rf"{_intent._W}{_intent._PARTNER}\b", re.I),
    "food": re.compile(rf"{_intent._W}{_intent._FOOD}\b", re.I),
    "mood": re.compile(
        r"(?:^|\b)(?:i(?:'m| am)? )?(?:feeling|felt|feel|mood is|mood was|main .{0,12}feel)\b|\bmy mood\b|^mood\b|\b(?:stressed|anxious|sad|upset|overwhelmed|exhausted|burnt out|burned out|pareshan|udaas|thaka|thaki|khush)\b",
        re.I,
    ),
    "family": re.compile(rf"{_intent._W}{_intent._FAMILY}\b", re.I),
    "contact": re.compile(
        r"\bmeeting (?:hui|hua|thi)\b|\b(?:mila|mili|baat ki|call kiya)\b|\b(?:met|meeting with|meet(?:ing)? |call with|spoke (?:to|with)|follow[- ]?up with|catch[- ]?up with|coffee with|called)\b",
        re.I,
    ),
}
_MEAL = re.compile(r"\b(breakfast|lunch|dinner|snack|brunch)\b", re.I)
_PERSON = re.compile(
    r"\b(?:with|met|called|to|ko|se)\s+([A-Z][a-z]{1,20})\b|\b([A-Z][a-z]{1,20}) (?:se|ko)\b"
)


# ---- structured fields ----------------------------
# Every list below is closed vocabulary: owner text only ever fills a text field (meal, items, mood, notes); a score is
# set only from a number 1-5 the user said ("4 out of 5", "3/5") or from a word in _MOOD_SCORE, never guessed.
_RATING = re.compile(r"(?<!\d)([0-9]|10)\s?(?:/\s?(5|10)|out of (5|10)|outta (5|10))(?!\d)", re.I)
_MOOD_SCORE: tuple[tuple[str, int], ...] = (
    ("very low", 1), ("terrible", 1), ("awful", 1), ("miserable", 1), ("horrible", 1), ("bahut bura", 1),
    ("bahut accha", 5), ("bahut achha", 5), ("great", 5), ("amazing", 5), ("awesome", 5), ("fantastic", 5),
    ("excellent", 5), ("mast", 5),
    ("good", 4), ("happy", 4), ("focused", 4), ("energetic", 4), ("positive", 4), ("calm", 4), ("productive", 4),
    ("accha", 4), ("achha", 4), ("acha", 4), ("khush", 4),
    ("theek thaak", 3), ("thik thak", 3), ("theek", 3), ("thik", 3), ("okay", 3), ("ok", 3), ("fine", 3), ("meh", 3),
    ("alright", 3), ("average", 3), ("neutral", 3), ("so-so", 3),
    ("low", 2), ("tired", 2), ("stressed", 2), ("anxious", 2), ("sad", 2), ("down", 2), ("drained", 2),
    ("exhausted", 2), ("irritable", 2), ("bad", 2), ("udaas", 2), ("pareshan", 2), ("thaka", 2), ("thaki", 2),
)  # fmt: skip
_MOOD_WORD = re.compile(r"\b(" + "|".join(re.escape(w) for w, _ in _MOOD_SCORE) + r")\b", re.I)
_SLEEP_SCORE = {"great": 5, "amazing": 5, "well": 4, "good": 4, "achhi": 4, "acchi": 4, "accha": 4, "achha": 4,
                "badhiya": 4, "okay": 3, "ok": 3, "fine": 3, "theek": 3, "thik": 3, "badly": 2, "bad": 2, "poorly": 2,
                "poor": 2, "restless": 2, "kharab": 2, "buri": 2, "terribly": 1, "terrible": 1, "awful": 1}  # fmt: skip
_SLEEP_WORD = re.compile(r"\b(" + "|".join(_SLEEP_SCORE) + r")\b", re.I)
_MOOD_LEAD = re.compile(
    r"^(?:(?:my|aaj|today|ka|the)\s)*(?:mood(?: check| update| log)?|feeling|i(?:'m| am)(?: feeling)?|i feel)\b[\s:,-]*",
    re.I,
)
_MOOD_FILL = re.compile(
    r"(?i)^(?:is|was|as|hai|tha|thi|pretty|kinda|quite|very|so|today|aaj)\b\s*+|(?<!\s)\s++(?:hai|tha|thi|today|aaj)$"
)
_EXPLICIT_MOOD = re.compile(r"(?:^|\s)(?:my |aaj |today )?mood\b(?! (?:swing|board|ring|music))", re.I)
_WATER = re.compile(r"\b(?:water|paani|pani)\b", re.I)
_WATER_AMOUNT = re.compile(
    r"\b\d+(?:\.\d+)? ?(?:l|ltrs?|litres?|liters?|litre|ml|glass(?:es)?|bottles?|cups?)\b|\b(?:a|one|two|three|four|five|six) (?:glass(?:es)?|bottles?|cups?)\b",
    re.I,
)
_REST = re.compile(r"\b(?:hours?|hrs?|minutes?|mins?) (?:of )?rest\b", re.I)
_FOOD_NOUNS = (
    r"(?:eggs?|toast|oats|poha|upma|idlis?|dosas?|sambar|roti|rotis|chapati|paratha|rice|dal|sabzi|khichdi|salad|fruits?|"
    r"banana|apple|sandwich|pizza|burger|biryani|chicken|paneer|maggi|noodles|pasta|rajma|chawal|chole|curd|dahi|soup)"
)
_SLOT = re.compile(r"\b(breakfast|lunch|dinner|snack|brunch|nashta)\b", re.I)
_SLOT_NORM = {"nashta": "breakfast", "brunch": "other"}
_QUALITY = re.compile(
    r"(?:,\s*)?(?:\b(?:pretty|very|quite|a bit|bit|kaafi|bahut|thoda)\s)?\b(healthy|light|clean|balanced|nutritious|junk|junky|heavy|oily|greasy|unhealthy|fried)\b(?:\s(?:tha|thi|hai|one))?",
    re.I,
)
_CLOCK_AT = re.compile(r"(?<!\s)\s*+\b(?:at|around)\s(\d{1,2})(?::(\d{2}))?\s?(am|pm)?\b", re.I)
_QUESTIONISH = re.compile(
    r"\?\s*$|^(?:what|what's|how|why|when|where|which|who|should|shall|can|could|would|is|are|do|does|did|will|kya|kaise|kitna|kitni)\b"
    r"|\b(?:should i|how much|how many|is it|is that)\b",
    re.I,
)
_MOVE_PAST_DUR = re.compile(r"^(?:i )?(?:swam|cycled|hiked|jogged|walked|ran)\b.{0,40}?\b\d", re.I)
_PARTNER_W = r"(?:partner|girlfriend|gf|boyfriend|bf|wife|husband|biwi|patni|date night)"


# FIT-05: "did 30 pushups", a count and an exercise and nothing else ("did I do 30 pushups?" never matches)
_REPS = re.compile(
    r"^(?:i )?(?:just )?(?:did |done )?(\d{1,4}) (push-?ups|pull-?ups|sit-?ups|squats|lunges|burpees|crunches)"
    r"(?: today| aaj| this morning| this evening| just now)?[.!]?$",
    re.I,
)


def explicit_log(low: str) -> bool:
    """A plain report of a mood score, a meal, water, sleep or a timed activity: a log even with no "log" cue, and not a
       question. Used by `intent.decide_rules` before its question and feeling rules ("mood 4 out of 5" asked
    "Should I log that ...?", "had pizza for dinner" was read as a question)."""
    t = low.strip()[:400]
    if _REPS.match(t):  # before the question rule: "did 30 pushups" starts with "did"
        return True
    if not t or _QUESTIONISH.search(t):
        return False
    rated = _RATING.search(t)
    if rated and re.search(r"\b(?:mood|feel|feeling|felt|sleep|slept|neend)\b", t):
        return True
    if _EXPLICIT_MOOD.search(t) and (_MOOD_WORD.search(t) or rated or _MOOD_AS.search(t)):
        return True
    if _WATER.search(t) and _WATER_AMOUNT.search(t):
        return True
    if re.match(r"^(?:i )?(?:had|ate)\b", t) and (
        re.search(r"\bfor (?:breakfast|lunch|dinner|a snack|snack|brunch)\b", t)
        or re.match(
            rf"^(?:i )?(?:had|ate) (?:\d+ |a |an |some |two |three |four )?(?:bowl of |plate of )?{_FOOD_NOUNS}\b",
            t,
        )
    ):
        return True
    if re.match(r"^(?:breakfast|lunch|dinner|snack|brunch|nashta)(?: was| is|:| mein| me)\s", t):
        return True
    if re.search(r"\b(?:slept|soya|soyi|neend)\b", t) and (re.search(r"\d", t) or _SLEEP_WORD.search(t)):
        return True
    if re.search(r"\b(?:went to bed|woke up) at\b", t):
        return True
    return bool(_MOVE_PAST_DUR.match(t))


def _score(text: str) -> int | None:
    m = _RATING.search(text)
    if m:
        n, scale = int(m.group(1)), next(g for g in m.groups()[1:] if g)
        return (
            n if scale == "5" and 1 <= n <= 5 else None
        )  # "7/10" or "9 out of 5" is never squeezed into 1-5
    m = _MOOD_AS.search(text)  # "log my mood as 5", "mood: 4"
    return int(m.group(1)) if m else None


_MOOD_AS = re.compile(
    r"\bmood(?: is| was| as| at|:)? ([1-5])(?![\d./:]|\s?(?:out|min|h\b|hours?|ghant))", re.I
)


def _mood_fields(body: str, raw_low: str, explicit: bool) -> dict[str, str]:
    notes = re.sub(r"(?i)^mood (?:check|update|log)\b[\s:,-]*", "", body)
    rating = _score(notes)
    words = _RATING.sub(" ", notes)
    first = _clean(re.split(r"[,;.]", _MOOD_LEAD.sub("", _clean(words)), maxsplit=1)[0])
    for _ in range(3):
        first = _clean(_MOOD_FILL.sub("", first))
    if rating is None and explicit and (w := _MOOD_WORD.search(notes)):
        rating = dict(_MOOD_SCORE)[w.group(1).lower()]
    mood = first or (f"{rating} out of 5" if rating else notes)
    out = {"mood": mood[:40], "notes": notes[:200]}
    if rating is not None:
        out["rating"] = str(rating)
    return out


def needs_mood_question(prop: LogProposal, text: str) -> bool:
    """The loop asks "log or talk?" before queueing a mood entry, unless the user gave a log cue, a score, or said "mood"
    ("mood is low"): "I'm feeling behind on everything" is as likely a wish to talk as an entry."""
    if prop.tool != "vitalis.quick_log" or prop.args.get("kind") != "mood":
        return False
    low = _intent.normalize(text).lower()
    if _intent.has_log_cue(low) or "rating" in prop.args.get("fields", {}):
        return False
    return not _EXPLICIT_MOOD.search(low)


def _clock(h: int, mi: int, ap: str | None, *, evening: bool = False, night: bool = False) -> str | None:
    if not (0 <= h <= 23 and 0 <= mi <= 59):
        return None
    ap = (ap or "").lower()
    if ap == "pm" and h < 12:
        h += 12
    elif ap == "am" and h == 12:
        h = 0
    elif not ap and evening and 1 <= h <= 11:
        h += 12  # "dinner at 8"
    elif not ap and night and h == 12:
        h = 0  # "slept at 12"
    elif not ap and night and 6 <= h <= 11:
        h += 12  # "went to bed at 11"
    return f"{h:02d}:{mi:02d}"


def _meal_fields(body: str, today: date) -> dict[str, str]:
    low = body.lower()
    slot_m = _SLOT.search(low)
    slot = _SLOT_NORM.get(slot_m.group(1).lower(), slot_m.group(1).lower()) if slot_m else None
    if hi := re.match(r"(?i)^(?:aaj )?(subah|dopahar|dopehar|shaam|raat)(?: ko| mein| me)?\s", body):
        slot = slot or {"subah": "breakfast", "dopahar": "lunch", "dopehar": "lunch", "raat": "dinner"}.get(
            hi.group(1).lower()
        )
        body = body[hi.end() :]
    when = None
    if c := _CLOCK_AT.search(body):
        hh = _clock(int(c.group(1)), int(c.group(2) or 0), c.group(3), evening=slot == "dinner")
        if hh is not None and not c.group(3) and slot is None and 1 <= int(c.group(1)) <= 6:
            hh = _clock(int(c.group(1)), int(c.group(2) or 0), "pm")  # "at 1": lunchtime, not 1 am
        day = (
            today.fromordinal(today.toordinal() - 1)
            if re.search(r"\b(?:yesterday|kal raat)\b", low)
            else today
        )
        when = f"{day.isoformat()}T{hh}" if hh else None
        body = body[: c.start()] + body[c.end() :]
    quality = None
    if q := _QUALITY.search(body):
        quality = q.group(1).lower()
        body = body[: q.start()] + " " + body[q.end() :]
    what = re.sub(
        r"(?i)\b(?:for|at|in|mein|me|ke liye)\s(?:my |a )?(?:breakfast|lunch|dinner|snack|brunch|nashta)\b"
        r"|^(?:my )?(?:breakfast|lunch|dinner|snack|brunch|nashta)(?:\s(?:was|is|mein|me))?\b[\s:,-]*",
        " ",
        _clean(body),
    )
    what = re.sub(
        r"(?i)^(?:i\s)?(?:have\s|just\s)?(?:had|ate|eaten)\b\s*|\b(?:khaya|khayi|khaye|kha liya|khaa liya|li|liya)$",
        "",
        _clean(what),
    )
    what = _clean(re.sub(r"(?i)\b(?:khaya|khayi|khaye|kha liya|today|aaj|yesterday)\b", " ", what))
    what = _clean(re.sub(r"\s+", " ", what)) or body
    parts = [p for p in (_clean(x) for x in re.split(r"(?i),|\band\b|\baur\b", what)) if p]
    fields = {"meal": f"{what} ({quality})" if quality else what, "items": ", ".join(parts) or what}
    if slot:
        fields["slot"] = slot
    if when:
        fields["when"] = when
    return {k: v[:200] for k, v in fields.items()}


def _sleep_fields(body: str, today: date) -> dict[str, str]:
    low = body.lower()
    fields = {"night_of": today.fromordinal(today.toordinal() - 1).isoformat()}  # "slept 7 hours": last night
    if (s := _score(low)) is not None:
        fields["quality"] = str(s)
    elif w := _SLEEP_WORD.search(low):
        fields["quality"] = str(_SLEEP_SCORE[w.group(1).lower()])
    if b := re.search(
        r"\b(?:went to bed|slept|fell asleep|so gaya|so gayi|soya|soyi)(?: at| around)? (\d{1,2})(?::(\d{2}))? ?(am|pm)?\b(?! ?(?:h|hours?|hrs?|ghante|ghanta|minutes?|mins?)\b)",
        low,
    ):
        if hh := _clock(int(b.group(1)), int(b.group(2) or 0), b.group(3), night=True):
            fields["bed"] = hh
    elif "midnight" in low:
        fields["bed"] = "00:00"
    if w2 := re.search(
        r"\b(?:woke up|woke|jaga|utha)(?: up)?(?: at| around)? (\d{1,2})(?::(\d{2}))? ?(am|pm)?\b", low
    ):
        if hh := _clock(int(w2.group(1)), int(w2.group(2) or 0), w2.group(3)):
            fields["wake"] = hh
    fields["notes"] = re.sub(r"(?i)^i\s", "", body)[:200]
    return fields


_NAME = r"(?: with [a-z]{2,20})?"  # "with Asha": matched, never stored
_PARTNER_DUR_RX: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"^(?:log )?{_DUR_RX} (?:of |with )?(?:my )?{_PARTNER_W}(?: time)?{_NAME}(?: today| aaj)?$", re.I
    ),
    re.compile(rf"^(?:log )?(?:my )?{_PARTNER_W} time(?: for)? {_DUR_RX}{_NAME}(?: today)?$", re.I),
    re.compile(
        rf"^(?:i )?(?:spent|had) {_DUR_RX} (?:of )?(?:partner time|with (?:the |my )?{_PARTNER_W}){_NAME}(?: today)?$",
        re.I,
    ),
    re.compile(
        rf"^(?:aaj )?(?:my |apni |apne )?{_PARTNER_W}(?: ke saath| ke sath| ke sang| se)? {_DUR_RX} "
        r"(?:bitaye|bitaya|bitayi|spend kiye|spend kiya|saath the|saath thi)$",
        re.I,
    ),
    re.compile(
        rf"^(?:aaj )?{_DUR_RX} (?:apni |apne |my )?{_PARTNER_W}(?: ke saath| ke sath| ke sang) "
        r"(?:bitaye|bitaya|bitayi|spend kiye|spend kiya)$",
        re.I,
    ),
)


def partner_minutes(t: str) -> int | None:
    """Minutes of partner time ("log 90 minutes of partner time with Asha", "aaj partner ke saath 2 ghante bitaye").
    The name is dropped: Focus Shield stores a kind and minutes only. Never a business partner."""
    from personal_assistant.agent.router import parse_duration

    low = _hi_hours(t.strip().rstrip(".!").lower())
    if re.search(
        r"\b(?:business|co-?founder|channel|investment|sparring|accountability) partner\b|\bpartners\b", low
    ):
        return None
    for rx in _PARTNER_DUR_RX:
        m = rx.match(low)
        if m:
            mins = parse_duration(next(g for g in m.groups() if g))
            return mins if mins and 1 <= mins <= 1440 else None
    return None


def _hi_hours(t: str) -> str:
    t = re.sub(r"\bghant(?:e|a|on)\b", "hours", t)
    t = re.sub(r"\b(?:minat|minute)\b", "minutes", t)
    return re.sub(r"\badha ghanta\b|\baadha ghanta\b", "half an hour", t)


_DIST = (
    r"youtube|yt|instagram|insta|reels|shorts|twitter|tweets|x|reddit|news|netflix|tiktok|facebook|fb|linkedin|"
    r"hacker news|hn|social media|socials|doomscrolling|doom scrolling|scrolling|gaming|games|video games|whatsapp|"
    r"discord|twitch|hotstar|prime video|memes"
)
_DIST_DONE = r"(?:dekha|dekhi|dekhe|chalaya|chalayi|scroll kiya|waste kiya|barbaad kiya|kiya)"
_DIST_RX: tuple[re.Pattern[str], ...] = (
    re.compile(
        rf"^(?:i )?(?:wasted|lost|burned|burnt|blew|spent|was on|watched|scrolled)(?: about| around)? {_DUR_RX} "
        rf"(?:on |in |of |to |scrolling |watching |browsing )(?:the )?({_DIST})(?: today| aaj)?$",
        re.I,
    ),
    re.compile(rf"^(?:i )?(doomscrolled|scrolled)(?: for)?(?: about| around)? {_DUR_RX}(?: today)?$", re.I),
    re.compile(
        rf"^(?:i )?(?:scrolled|watched|was on|browsed) (?:the )?({_DIST})(?: for)?(?: about| around)? {_DUR_RX}(?: today)?$",
        re.I,
    ),
    re.compile(rf"^(?:log )?(?:a )?distraction[:,]? ([a-z][a-z ]{{0,30}}?)[, ]+(?:for )?{_DUR_RX}$", re.I),
    re.compile(rf"^(?:log )?(?:a )?distraction[:,]? {_DUR_RX} (?:of |on )?([a-z][a-z ]{{0,30}})$", re.I),
    re.compile(rf"^(?:aaj )?{_DUR_RX} (?:of )?({_DIST})(?: pe| par)? {_DIST_DONE}$", re.I),
    re.compile(rf"^(?:aaj )?({_DIST})(?: pe| par)? {_DUR_RX} (?:{_DIST_DONE}|gaye|gaya)$", re.I),
    re.compile(rf"^{_DUR_RX} (?:on|of) (?:the )?({_DIST})(?: today)?$", re.I),
    re.compile(rf"^(?:log|logged) {_DUR_RX} (?:of|on) (?:the )?({_DIST})(?: today)?$", re.I),
    # "(I got) distracted on YouTube for 20 minutes", "... for 30 minutes on twitter", "youtube pe 20 minute
    # distract ho gaya"
    re.compile(
        rf"^(?:i )?(?:got |was |am |'m |have been |been )?distracted (?:on|by|with) (?:the )?({_DIST})(?: for)?"
        rf"(?: about| around)? {_DUR_RX}(?: today| again)?$",
        re.I,
    ),
    re.compile(
        rf"^(?:i )?(?:got |was |am |'m |have been |been )?distracted(?: for)?(?: about| around)? {_DUR_RX} "
        rf"(?:on|by|with) (?:the )?({_DIST})(?: today| again)?$",
        re.I,
    ),
    re.compile(
        rf"^(?:aaj )?({_DIST})(?: pe| par| mein| me)? {_DUR_RX} distract (?:ho gaya|ho gayi|hua|hui)$", re.I
    ),
)


_SLEPT_RX = re.compile(
    r"^(?:log (?:that )?)?(?:i )?slept (?:for |only |just |about |around )?(\d{1,2}(?:\.\d)?|half) ?(?:hours?|hrs?|h)"
    r"(?: (?:last night|yesterday|today|tonight))?$"
    r"|^(?:kal |raat ko |kal raat )?(?:sirf |bas )?(\d{1,2}(?:\.\d)?) (?:ghante|ghanta|ghnte) (?:hi )?(?:soya|soyi|soye|neend li)(?: tha| thi| hoon)?$",
    re.I,
)


def slept_hours(t: str, today: date) -> dict[str, Any] | None:
    """Args of the Vitalis sleep log for a bare "slept 7 hours" / "7 ghante soya" (the whole utterance, nothing else in
    it: "slept 4 hours and I have a pitch" is not a log command). Proposed with a card like every health write."""
    from personal_assistant.agent.router import _words_to_digits

    low = _words_to_digits(t.strip().rstrip(".!").lower())
    if not _SLEPT_RX.match(low):
        return None
    body = re.sub(r"^log (?:that )?", "", low)
    return {"kind": "sleep", "fields": _sleep_fields(body, today)}


# a duration "of X" that is NOT a distraction: life, health and work words go to their own stores
NOT_DISTRACTION = re.compile(
    r"\b(?:deep|focus|focused|work|working|meeting|meetings|call|calls|partner|girlfriend|gf|boyfriend|bf|wife|husband|"
    r"date|gym|workout|exercise|walk|walking|run|running|jog|jogging|yoga|cycling|swim|swimming|hike|hiking|sleep|nap|"
    r"meditation|meditating|reading|study|studying|coding|water|paani|lunch|dinner|breakfast|family|kids|mum|mom|dad|"
    r"journaling|journalling|journal|breathing|breathwork|pranayama|dhyan|padhai|kitaab|"
    r"rest|break|commute|cooking|cleaning|time with|" + SPORTS + r")\b",
    re.I,
)


def distraction(t: str) -> tuple[str, int] | None:
    """(category as said, minutes) for a distraction report the router's old rules missed ("aaj 1 ghanta youtube dekha",
    "doomscrolled for 40 minutes", "log distraction: linkedin 25 minutes", "half an hour on the news, log it")."""
    from personal_assistant.agent.router import parse_duration

    low = _hi_hours(t.strip().rstrip(".!").lower())
    low = re.sub(r"[,;]? (?:log it|log that|log kar do|log karo|note it)$", "", low)
    for rx in _DIST_RX:
        m = rx.match(low)
        if not m:
            continue
        groups = [g for g in m.groups() if g]
        dur = next((g for g in groups if parse_duration(g)), None)
        cat = next((g for g in groups if g is not dur and not parse_duration(g)), None)
        if dur is None or cat is None:
            continue
        cat = {"doomscrolled": "doomscrolling", "scrolled": "scrolling"}.get(cat.strip(), cat.strip())
        if NOT_DISTRACTION.search(cat):
            return None
        mins = parse_duration(dur)
        return (cat, mins) if mins and 1 <= mins <= 600 else None
    return None


_HABIT = re.compile(r"\b(?:meditat\w+|dhyan|journal\w*|breathing|breathwork|pranayama)\b", re.I)
_STUDY = re.compile(r"\b(?:study|studying|studied|padhai|revision)\b(?! (?:says|shows|found))", re.I)


def _classify_target(
    body: str, raw: str, task_cue: bool, today: date | None = None
) -> tuple[str, dict[str, Any]] | None:
    low = body.lower()
    if task_cue:
        from personal_assistant.agent.router import split_when

        title, due, when = split_when(body, None)
        if when:
            title = f"{title} {when}"
        args: dict[str, Any] = {"title": _clean(title)[:200]}
        if due:
            args["due_date"] = due
        return ("momentum.add_task", args) if args["title"] else None
    from personal_assistant.agent.router import deep_work_minutes

    if dw := deep_work_minutes(raw) or deep_work_minutes(body):  # a Balance entry, not a note
        return "balance.log", {"kind": "deep_work", "minutes": dw}
    if _STUDY.search(low) and (sm := _minutes(_words_to_digits(low))):  # timed study counts as deep work
        return "balance.log", {"kind": "deep_work", "minutes": sm}
    if _HABIT.search(
        low
    ):  # meditation, journaling, breathing practice: no app has a table for them without the life
        return "notes.quick_note", {
            "text": body[:2000]
        }  # log, so a note (never "gym" for a "breathing exercise")
    today = today or datetime.now().date()
    if reps := _REPS.match(body.strip()) or _REPS.match(raw.strip()):  # FIT-05: the count is kept
        return "vitalis.quick_log", {
            "kind": "activity",
            "fields": {"activity": f"{reps[1]} {reps[2].lower()}"},
        }
    if _RX["symptom"].search(low):
        return "vitalis.log_symptom", {"symptom": body[:500]}
    if pm := partner_minutes(raw) or partner_minutes(body):  # d2.18: partner time, kind + minutes, no name
        return "focus_shield.log_life", {"kind": "relationship_time", "minutes": pm}
    if dd := distraction(raw) or distraction(body):
        return "focus_shield.log_distraction", {"category_name": dd[0][:60], "minutes": dd[1]}
    if _WATER.search(low) and not _RX["symptom"].search(low):
        return "notes.quick_note", {
            "text": body[:2000]
        }  # Vitalis has no water table: a note, said so in the read-back
    if _RX["sleep"].search(low):
        if re.search(r"\b(?:nap|napped|power nap)\b", low):
            return "notes.quick_note", {
                "text": body[:2000]
            }  # a nap is not a night: Vitalis keeps one sleep row per night
        return "vitalis.quick_log", {"kind": "sleep", "fields": _sleep_fields(body, today)}
    if _RX["gym"].search(low) and not _RX["contact"].search(low):
        a: dict[str, Any] = {"kind": "gym"}
        if m := _minutes(low):
            a["minutes"] = m
        return "focus_shield.log_life", a
    if _RX["partner"].search(low) and not re.search(
        r"\b(?:meeting|investor|client|deal|business partner)\b", low
    ):
        a = {"kind": "relationship_time"}
        if m := _minutes(low):
            a["minutes"] = m
        return "focus_shield.log_life", a
    if _RX["move"].search(low):
        act = _RX["move"].search(low)
        fields = {"activity": (act.group(0) if act else "walk")[:40]}
        if m := _minutes(low):
            fields["minutes"] = str(m)
        return "vitalis.quick_log", {"kind": "activity", "fields": fields}
    explicit_mood = bool(
        _EXPLICIT_MOOD.search(low) or _RATING.search(low) or _intent.has_log_cue(raw.lower())
    )
    if (_RX["mood"].search(low) or _EXPLICIT_MOOD.search(low)) and not _RX["contact"].search(low):
        return "vitalis.quick_log", {"kind": "mood", "fields": _mood_fields(body, low, explicit_mood)}
    if _RX["contact"].search(low) and not _RX["family"].search(low) and _PERSON.search(body):
        kind = "call" if re.search(r"\b(?:call|called|spoke)\b", low) else "meeting"
        return "business_hub.log_interaction", {"kind": kind, "summary": body[:1000]}
    if (_RX["food"].search(low) or re.search(rf"\b{_FOOD_NOUNS}\b", low)) and not re.search(
        r"\b(?:dinner|lunch|coffee) with (?!(?:a|an|the|some|my own)\b)", low
    ):
        return "vitalis.quick_log", {"kind": "food", "fields": _meal_fields(body, today)}
    return "notes.quick_note", {"text": body[:2000]}


def _readback(tool: str, args: dict[str, Any], body: str) -> str:
    a = _AREA[tool]
    q = _words(body, 12)
    if tool == "balance.log":
        return f"Log deep work for {args['minutes']} minutes to {a}?"
    if tool == "focus_shield.log_life":
        what = "gym" if args["kind"] == "gym" else "time with your partner"
        mins = f" for {args['minutes']} minutes" if args.get("minutes") else ""
        return f"Log {what}{mins} to {a}?"
    if tool == "business_hub.log_interaction":
        return f"Log to {a}: {q}?"
    if tool == "momentum.add_task":
        return f"Add a task to {a}: {_words(args['title'], 12)}?"
    if tool == "vitalis.log_symptom":
        return f"Log this symptom in {a}: {q}?"
    if tool == "focus_shield.log_distraction":
        return f"Log {args['minutes']} minutes of {_words(args['category_name'], 4)} as a distraction in {a}?"
    if tool == "vitalis.quick_log":
        f = args.get("fields", {})
        if args["kind"] == "mood" and f.get("rating"):
            return f"Log mood {f['rating']} out of 5 in {a}: {_words(f.get('mood', ''), 6)}?"
        if args["kind"] == "food" and f.get("meal"):
            slot = f" for {f['slot']}" if f.get("slot") in ("breakfast", "lunch", "dinner", "snack") else ""
            return f"Log{slot} in {a}: {_words(f['meal'], 12)}?"
        return f"Log {args['kind']} in {a}: {q}?"
    if _WATER.search(body):
        return f"Vitalis has no water log. Save a note: {_words(body, 10)}?"
    if _REST.search(body):  # HAB-03; wording needs maintainer review
        return f"No app has a rest log. Save a note: {_words(body, 10)}?"
    return f"Save a note: {q}?"


def propose_log(
    text: str,
    *,
    today: date | None = None,
    history: Any = None,
    router_matched: bool = False,
) -> LogProposal | Clarify | Unsupported:
    """Never raises. Questions, negations, advice requests, reminders and crisis text never produce a proposal."""
    today = today or datetime.now().date()
    raw = _intent.normalize(text)
    if len(raw) <= _intent.MAX_INPUT_CHARS:
        from personal_assistant.agent.daybook.route import respell

        raw = respell(_intent.repair_lead_verb(raw))  # "pilatis", "meditaton" (a closed list)
    if not raw:
        return Unsupported("I didn't catch anything to log.", "empty")
    if check_crisis(text or "") is not None or check_crisis(raw) is not None:
        return Unsupported("I won't log that by voice.", "crisis")
    if len(raw) > _intent.MAX_INPUT_CHARS:
        return Unsupported("That's too long to log by voice. Save it from the screen.", "too_long")
    verdict = _intent.decide_rules(raw, history)
    if verdict.kind == "CLARIFY":
        return Clarify()
    if verdict.kind == "REMIND":
        return Unsupported("That sounds like a reminder, not a log.", "is_reminder")
    if verdict.kind != "LOG":
        why = {
            "NOOP": "Okay, I won't log it.",
            "ASK": "That's a question, so I won't log it.",
            "ADVISE": "That sounds like a request for advice, so I won't log it.",
        }.get(verdict.kind, "I'm not sure that's something to log.")
        return Unsupported(why, f"not_a_log:{verdict.kind.lower()}")
    source = verdict.subject or raw
    body = _body(source)
    if not body or body.lower() in {"it", "that", "this", "ye", "yeh", "isko"}:
        return Unsupported("What should I log?", "empty_body")
    task_cue = bool(_intent._TASK_CUE.match(_LEAD_FILL.sub("", _intent.normalize(source))))
    target = _classify_target(body, source, task_cue, today)
    if target is None:
        return Unsupported("I didn't catch what to log.", "empty_body")
    tool, args = target
    return LogProposal(
        tool=tool,
        args=args,
        readback=_readback(tool, args, body),
        approval_class=approval_class_for(tool),
        classifier_chosen=not router_matched,
        idempotency_seed=_seed(tool, args, today),
    )
