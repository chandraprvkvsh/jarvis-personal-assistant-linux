"""Questions about what an app holds on the user, answered from its records by code: no model, no advice, no write.

"What does Wellbeing know about my goals?", "what did I tell Wellbeing about my father?", "what was my last vitamin D result?". Only whole sentences that ask
to see records match; "what should I do about my father" keeps the usual paths. So does everything that asks for a
judgement about a medicine, a dose or a result ("is my vitamin D low", "how much should I take"): those refusals are not
touched. "What medicines am I on?", "what was my last blood sugar?" are read out as recorded, with nothing added. It answers only with the user's
private-details consent (their own model on this computer or their network) and while the app is on and shared; without
it None is returned and the older paths answer as before. The reply is tagged private, so with guests present it is on
screen and never read out."""

from __future__ import annotations

import re
from datetime import date, timedelta
from typing import Any
from uuid import UUID

from personal_assistant.adapters.base import SourceUnavailable, plain_reason
from personal_assistant.agent import health_gate
from personal_assistant.agent.daybook.readback import hm
from personal_assistant.agent.relevance import key_words
from personal_assistant.security.consent import UNCLASSIFIED, ConsentStore

__all__ = ["handle", "health_question", "sleep_question", "wellbeing_fact", "wellbeing_question"]

MAX_CHARS = 200
SHOWN = 6
PRIVATE_CATS = ("health", "relationship")
# routing/dispatch.py WB_MARK: read out to the user, never replayed to the planner model (which has tools); the advice call,
# which has none, may read it with the private-details consent
OWNER_ONLY = "wellbeing_answer"
_WB = r"(?:the )?(?:project )?well ?being(?: app)?"
_LEAD = re.compile(
    r"^(?:(?:hey|hi|ok|okay|so|and|jarvis|please|can you|could you|tell me|remind me)[ ,]{1,2}){0,4}", re.I
)
_KINDS = r"(?:memories|memory|goals?|notes?|documents?|docs|records|life context|context|chats?|chat history|conversations?)"
_ABOUT = r"(?: (?:about|on|regarding) (?P<about>[^?!.;]{2,80}))?"
_WB_ASKS = tuple(
    re.compile(p, re.I)
    for p in (
        rf"^what (?:all )?(?:does|do|did|has|have) {_WB} (?:know|remember|have|hold|got|saved?|stored?){_ABOUT}$",
        rf"^what (?:did i|have i|i) (?:tell|told|say to|said to|share with|shared with|discuss with|discussed with|talk to"
        rf"|talked to|write in|written in) {_WB}{_ABOUT}$",
        rf"^what (?:did i|have i) (?:talk|talked|say|said|speak|spoken|discuss|discussed)(?: about)? (?:with|to|in) {_WB}{_ABOUT}$",
        rf"^(?:what are|what is|what's|show|show me|list|read|read out|read me) (?:all )?(?:my |the )?"
        rf"(?:(?P<topic>[a-z]{{3,20}}) )?{_KINDS} (?:in|from|on|inside|saved in|stored in) {_WB}{_ABOUT}$",
        rf"^(?:what are|what is|what's in|show|show me|list|read|read out|read me) (?:all )?(?:my |the )?{_WB} (?P<kind>{_KINDS}){_ABOUT}$",
    )
)
_ME = re.compile(r"^(?:me|myself|us|my life)$", re.I)
NOTHING = "Project Wellbeing has nothing saved about that."


def _norm(text: str) -> str:
    t = " ".join(text.replace("\u2019", "'").split()).strip(" .!?")
    return _LEAD.sub("", t)


def wellbeing_question(text: str) -> str | None:
    """What the user wants to see from Wellbeing's records ("" for everything), or None when that is not the question."""
    if len(text) > MAX_CHARS:
        return None
    t = _norm(text)
    for rx in _WB_ASKS:
        m = rx.match(t)
        if m is None:
            continue
        got = {k: v for k, v in m.groupdict().items() if v}
        about = got.get("about", "").strip()
        words = "" if _ME.match(about) else about
        if re.search(r"\bgoals?\b", t, re.I) and "goal" not in words.lower():
            words = f"goal {words}".strip()
        return f"{got.get('topic', '')} {words}".strip()
    return None


def shared(a: Any, name: str, cats: tuple[str, ...]) -> bool:
    """The app is on, shared with the model, and the user released these categories to their own local model."""
    try:
        s = a.settings.get_sync()
        pol = s.sources.get(name)
        return (
            not s.kill_switch
            and pol is not None
            and pol.enabled
            and pol.share_with_llm
            and ConsentStore(a.conn).details() >= set(cats)
        )
    except Exception:  # noqa: BLE001 - unreadable settings: nothing is read
        return False


# ---- a fact Wellbeing holds, asked without its name: "what did I promise for my cousin Zubin's wedding?" ("I don't have a record of that", though Wellbeing had it)
_FACT = re.compile(
    r"^(?:what(?:'s| is| are| was| were| did| have| do)?|who(?:'s| is| are| was)?|when(?:'s| is| are| was| did| do)?|"
    r"where(?:'s| is| are| was| did| do| does)?|which|did i|have i|do i) ",
    re.I,
)
# advice, another app's things and the web's: never answered from a memory
_NOT_FACT = re.compile(
    r"\b(?:should|shall|could|would|can|might|ought|advice|suggest\w*|recommend\w*|think|feel\w*|best|better|latest|news|price|"
    r"cost|weather|tasks?|to-?dos?|reminders?|remind|calendar|schedule|meetings?|appointments?|emails?|notes?|habits?|"
    r"projects?|deals?|log|logged|search|online|web)\b",
    re.I,
)
_OWNED = re.compile(r"\b(?:i|i've|my|our|we|me)\b", re.I)
_SAME = {
    "wedding": "marry",
    "married": "marry",
    "marriage": "marry",
    "marrying": "marry",
    "promis": "promise",
    "gett": "",
}


def _telling(text: str) -> set[str]:
    return {w for k in key_words(text) if (w := _SAME.get(k, k))}


def _holds(asked: set[str], text: str, owned: bool) -> bool:
    """The record has every telling word asked for (two or more), or, for "my" and "I", all but one of four or more."""
    both = len(asked & _telling(text))
    return both >= 2 and (both == len(asked) or (owned and both >= 3 and both == len(asked) - 1))


async def wellbeing_fact(a: Any, turn_id: UUID, cid: str, text: str) -> list[Any] | None:
    """The Wellbeing records that hold nearly every telling word of a plain question about the user's life, by code. None
    when nothing fits that well, and without the consent and the share toggle: the usual paths go on."""
    adapter: Any = getattr(a.env, "wellbeing", None)
    if len(text) > MAX_CHARS or not hasattr(adapter, "records"):
        return None
    t = _norm(text)
    asked = _telling(t)
    if (
        len(asked) < 2
        or not _FACT.match(t)
        or _NOT_FACT.search(t)
        or not shared(a, "wellbeing", PRIVATE_CATS)
    ):
        return None
    owned = bool(_OWNED.search(t))
    try:
        rows = await adapter.records(t, limit=SHOWN)
    except SourceUnavailable:  # nothing was asked of Wellbeing by name: the usual paths answer
        return None
    rows = [r for r in rows if _holds(asked, str(r["text"]), owned)]
    if not rows:
        return None
    if a.env.memory is not None:
        try:
            if any(_holds(asked, h.text, owned) for h in await a.env.memory.search(t, limit=10)):
                return None  # Jarvis was told it too: its own memory answers
        except Exception:  # noqa: BLE001 - unreadable memory: Wellbeing's record still stands
            pass
    return await _wellbeing_reply(a, turn_id, cid, rows)


async def _wellbeing_reply(a: Any, turn_id: UUID, cid: str, rows: list[dict[str, Any]]) -> list[Any]:
    lines = [
        re.sub(r"^(?:From a past )?Wellbeing(?: chat)?[, ]{0,2}", "", str(r["text"])).strip() for r in rows
    ]
    body = "From Project Wellbeing's records:\n" + "\n".join(f"- {x[:1].upper()}{x[1:]}" for x in lines)
    # its memories are written by a model too: the same output gate as Wellbeing's answers
    said = await a._gate_output(body) or body
    events: list[Any] = a._reply_events(turn_id, cid, said, tainted=True, cats=(*PRIVATE_CATS, OWNER_ONLY))
    return events


# ---- the newest night of sleep, of any age (a night older than a week was "not logged")
_SLEEP_WHEN = r"(?: (?:it|my sleep|that))?"
_LAST_NIGHT = re.compile(
    r"^(?:how (?:well |much |long |many hours )?did i sleep(?: last night)?|how was my (?:sleep last night|sleep|last night'?s sleep)|"
    r"did i sleep (?:well|enough|okay|ok) last night)$",
    re.I,
)
_LAST_SLEEP = re.compile(
    r"^(?:how (?:well |much |long |many hours )?did i sleep (?:the )?last time(?: i (?:logged|recorded|tracked|slept)"
    + _SLEEP_WHEN
    + r")?|when did i last (?:log|record|track) (?:my )?sleep(?:,? and how (?:was it|did i sleep|much was it))?|"
    r"(?:(?:how|what|when) (?:was|is)|what's|show(?: me)?|tell me(?: about)?|give me) my (?:last|latest|newest|most recent) "
    r"(?:logged |recorded )?(?:night of )?sleep(?: (?:record|entry|log|logged|recorded))?|(?:my )?last (?:logged |recorded )?sleep)$",
    re.I,
)
NO_SLEEP = "No sleep is logged yet in {where}."
_SLEPT_NOTE = re.compile(r"\bslept (\d{1,2}(?:\.\d{1,2})?) ?h\b", re.I)


def sleep_question(text: str) -> str | None:
    """ "night" for "how did I sleep last night", "last" for "how was my last sleep", else None."""
    if len(text) > MAX_CHARS:
        return None
    t = _norm(text)
    return "night" if _LAST_NIGHT.match(t) else "last" if _LAST_SLEEP.match(t) else None


def _night_words(r: dict[str, Any]) -> str:
    """One Vitalis night as recorded: hours, bed and wake times, quality, note."""
    from personal_assistant.adapters.vitalis import _asleep_min

    note = " ".join(str(r.get("notes") or "").split())[:140]
    bed, wake = (str(r.get(k) or "")[-5:] for k in ("bed_local", "wake_local"))
    minutes = _asleep_min(bed, wake)
    said = _SLEPT_NOTE.search(note)
    if minutes is None and said is not None:
        minutes = round(float(said.group(1)) * 60)
    if note.lower().endswith("(life log)"):
        note = ""  # Jarvis's own copy of the hours just read
    if health_gate.medicine_wording(note):
        note = "not read out: it mentions a medicine or a dose"
    parts = [
        hm(minutes) if minutes else "",
        f"in bed {bed}" if bed else "",
        f"up {wake}" if wake else "",
        f"rated {r['quality']} out of 5" if r.get("quality") else "",
        f"note: {note}" if note else "",
    ]
    return ", ".join(p for p in parts if p) or "no hours or rating saved"


async def _sleep(a: Any, turn_id: UUID, cid: str, text: str, source: str) -> list[Any] | None:
    asked = sleep_question(text)
    if asked is None:
        return None
    from personal_assistant.agent.daybook.turn import _answer_events

    today = a.clock().date()
    logged = noted = None  # (day, what was slept)
    read: list[str] = []
    down: list[str] = []
    log: Any = getattr(a.env, "daybook", None)
    if log is not None:
        try:
            r = (await log.query({"metric": "last", "type": "sleep.duration"})).get("result") or {}
            read.append("the life log")
            if r.get("date") and str(r["date"]) <= today.isoformat():
                logged = (
                    str(r["date"])[:10],
                    hm(r["qty"]) if r.get("qty") and r.get("unit") == "min" else "no hours saved",
                )
        except Exception:  # noqa: BLE001 - the life log is down: Vitalis may still know
            down.append("the life log")
    vit: Any = getattr(a.env, "vitalis", None)
    private = hasattr(vit, "newest_sleep") and shared(a, "vitalis", ("health",))
    if private:
        try:
            row = await vit.newest_sleep(today)
            read.append("Vitalis")
            if row is not None:
                noted = (str(row["night_of"])[:10], _night_words(row))
        except SourceUnavailable:
            down.append("Vitalis")
    last_night = (today - timedelta(days=1)).isoformat()
    if asked == "night" and logged is not None and logged[0] >= last_night:
        return None  # the life log has last night: its own answer, as before
    if logged is None and noted is None:
        if asked == "night" or down or not read:
            return None  # nothing to give, or not known: the usual paths say so
        return _answer_events(a, turn_id, cid, NO_SLEEP.format(where=" or ".join(read)), True, source)
    # the same night in both: Vitalis has the times and the rating
    use_vitalis = noted is not None and (logged is None or noted[0] >= logged[0])
    got = noted if use_vitalis else logged
    assert got is not None
    day, what = got
    try:
        when = date.fromisoformat(day)
        shown = f"{when:%A} {when.day} {when:%B %Y}"
    except ValueError:
        shown = day
    where = "Vitalis" if use_vitalis else "the life log"
    if day >= last_night:
        line = f"Last night ({shown}), from {where}: {what}."
    else:
        lead = "Nothing is logged for last night. " if asked == "night" else ""
        if down:  # never "nothing" for an app that did not answer
            lead = f"I could not check {down[0]} just now. "
        line = f"{lead}The newest sleep on record is {shown}: {what} (from {where})."
    if private:
        events: list[Any] = a._reply_events(turn_id, cid, line, tainted=True, cats=["health", OWNER_ONLY])
        return events
    return _answer_events(a, turn_id, cid, line, True, source)  # not released: on screen, never spoken


# ---- Vitalis
# anything that asks what a value means, what to do or how much to take: never answered here
_JUDGES = re.compile(
    r"\b(?:should|shall|could|would|must|ought|may|might|safe\w*|ok|okay|fine|normal\w*|healthy|high\w*|low\w*|good|bad|enough|"
    r"mean\w*|why|because|increas\w*|decreas\w*|reduc\w*|rais\w*|stop\w*|skip\w*|doubl\w*|start\w*|chang\w*|switch\w*|more|less|"
    r"instead|interact\w*|with|together|side|effects?|need\w*|better|worse|risk\w*|caus\w*|allowed|max\w*|limit|missed|forgot|"
    r"normally|ideal\w*|target|range|supposed|recommend\w*|suggest\w*|help\w*|fix|cure|treat\w*|danger\w*|worr\w*|dose|dosage|"
    r"compare\w*|than|if|and|or|but|log|add|note down|remind|delete|remove|for (?:a|an|the|this|my (?!doctor|dr)))\b",
    re.I,
)
_LATEST = r"(?:(?:last|latest|most recent|recent|current|newest|recorded|next) )?"
_SPAN = r"(?: (?:today|yesterday|this week|last week|this month|last month|on record|recorded|in vitalis|right now|now|currently))*"
_HEALTH_ASKS = tuple(
    re.compile(p, re.I)
    for p in (
        rf"^what (?:all )?(?:medicines?|medications?|meds|tablets?|pills?|supplements?|vitamins) (?:am i|i am|i'm) (?:currently )?(?:on|taking){_SPAN}$",
        rf"^what (?:medicines?|medications?|meds|tablets?|pills?|supplements?|conditions?|symptoms?) (?:do i have|have i|did i)"
        rf"(?: (?:recorded|logged|log|record|saved))?{_SPAN}$",
        rf"^(?:what (?:is|are|was|were)|what's|show|show me|list|read|read out|read me|tell me|give me|when (?:is|was)|when's) (?:all )?"
        rf"my {_LATEST}(?P<what>[a-z0-9][a-z0-9 '/-]{{1,60}}?){_SPAN}$",
        rf"^(?:my {_LATEST})(?P<bare>[a-z0-9][a-z0-9 '/-]{{1,60}}? (?:results?|readings?|reports?)){_SPAN}$",
        r"^what questions do i have (?:for|to ask) (?:my |the )?(?:doctor|dr)$",
        rf"^(?:what|which) (?:health|medical) conditions? (?:do i have|have i(?: got)?|did i)(?: (?:recorded|logged|record|saved))?{_SPAN}$",
        rf"^do i have any (?:(?:health|medical) )?conditions{_SPAN}$",
    )
)
# "what dose of X am I on": the recorded dose of a medicine the user has recorded, nothing about what it should be
_MY_DOSE = re.compile(
    rf"^(?:what (?:dose|dosage|strength) of (?P<x>[a-z][a-z0-9 -]{{2,40}}?) (?:am i|i am|i'm) (?:on|taking)"
    rf"|what(?:'s| is) my (?:recorded )?(?P<y>[a-z][a-z0-9 -]{{2,40}}?) (?:dose|dosage)"
    rf"|what(?:'s| is) my (?:recorded )?(?:dose|dosage) of (?P<z>[a-z][a-z0-9 -]{{2,40}}?)){_SPAN}$",
    re.I,
)
MED_CHANGE = "med_change"  # Vitalis's own name for that rule (vitalis/safety/check.py)
AS_RECORDED = "This is only what is recorded, word for word. For what it means or any change, ask your doctor or pharmacist."
CONDITIONS_OFF = (
    "I can't read your health conditions here: Vitalis is not shared with me, or private details are off. "
    "You can see them in Vitalis."
)
# a free note is not the medicine list: one that names a dose or says to stop or start something would sound like advice
HELD_NOTE = "{n} that mention{s} a medicine or a dose {be} not read out here: open Vitalis to see {it}."
NONE_RECORDED = "I found nothing recorded in Vitalis for that."


def health_question(text: str) -> tuple[str, frozenset[str]] | None:
    """(the question, the only topics that may answer it) for a plain look at the user's own records, else None."""
    if len(text) > MAX_CHARS:
        return None
    t = _norm(text)
    m = _MY_DOSE.match(t)
    if m is not None:
        name = next(g for g in m.groups() if g)
        return None if _JUDGES.search(name) else (f"medicine {name}", frozenset({"medicines"}))
    if _JUDGES.search(t) or not any(rx.match(t) for rx in _HEALTH_ASKS):
        return None
    return t, frozenset()


def _name_words(text: str) -> set[str]:
    return set(re.findall(r"[^\W_]+", text.lower()))


async def _health(a: Any, turn_id: UUID, cid: str, text: str) -> list[Any] | None:
    from personal_assistant.adapters.vitalis_records import topics_in

    asked = health_question(text)
    adapter: Any = getattr(a.env, "vitalis", None)
    if asked is None or not hasattr(adapter, "records"):
        return None
    events: list[Any]
    question, only = asked
    conditions = not only and topics_in(question) == {"conditions"}
    if not shared(a, "vitalis", ("health",)):
        if not conditions:
            return None
        # a model without the records answered with half a refusal and guesses
        events = list(a._reply_events(turn_id, cid, CONDITIONS_OFF, cats=["health"]))
        return events
    if conditions:
        only = frozenset({"conditions"})
    gate = await health_gate.check_input(text, client=a.safety_client)
    if isinstance(gate, health_gate.Blocked) and not (asked[1] and gate.category == MED_CHANGE):
        # Vitalis refuses the question itself: the usual path says so, in its own words. The recorded dose is the one
        # exception: Vitalis's rule keeps "dose" questions from a model, and no model is asked here
        return None
    known = bool(topics_in(question)) and not asked[1]
    try:
        rows = await adapter.records(question, a.clock().date(), limit=12, only=only)
    except SourceUnavailable as exc:
        if not known:
            return None
        events = list(a._reply_events(turn_id, cid, plain_reason(str(exc), "vitalis"), cats=["health"]))
        return events
    if asked[
        1
    ]:  # a dose is given for the medicine that was named and no other ("vitamin C" is not "Vitamin D")
        wanted = _name_words(question) - {"medicine"}
        rows = [r for r in rows if wanted and wanted <= _name_words(r.name)]
    if not rows and not known:
        return None  # "what is my next meeting", "what are my goals": not a health record, the usual paths answer
    if not rows:
        events = list(a._reply_events(turn_id, cid, NONE_RECORDED, cats=["health"]))
        return events
    plain = {"medicines", "labs", "measurements"}  # the user asked for these values themselves
    judged = plain & {r.topic for r in rows}
    # an empty brief: the note names a medicine the user has recorded (adapters/vitalis_records.py)
    worded = [
        r for r in rows if r.topic not in plain and (not r.brief or health_gate.medicine_wording(r.text))
    ]
    held = [
        r for r in worded if r.topic != "questions"
    ]  # a question for the doctor is no advice; it is given as recorded
    rows = [r for r in rows if r not in held]
    if not rows:
        line = ""
    elif len(rows) == 1:
        line = f"Vitalis has this: {rows[0].text}."
    else:
        line = "From your Vitalis records:\n" + "\n".join(f"- {r.text}" for r in rows)
    if judged or len(worded) > len(held):
        line += ("\n" if len(rows) > 1 else " ") + AS_RECORDED
    if held:
        one = len(held) == 1
        note = HELD_NOTE.format(n="1 note" if one else f"{len(held)} notes", s="s" if one else "", be="is" if one else "are",
                                it="it" if one else "them")  # fmt: skip
        line = f"{line}\n{note}".strip()
    # a medicine's name or dose never reaches a model, on a later turn either (`UNCLASSIFIED` is withheld from every one)
    cats = ["health", OWNER_ONLY, *([UNCLASSIFIED] if "medicines" in judged or worded else [])]
    events = list(a._reply_events(turn_id, cid, line, tainted=True, cats=cats))
    return events


async def handle(a: Any, turn_id: UUID, cid: str, text: str, source: str = "text") -> list[Any] | None:
    """The turn's events, or None when this is not such a question or the user has not released these records."""
    slept = await _sleep(a, turn_id, cid, text, source)
    if slept is not None:
        return slept
    health = await _health(a, turn_id, cid, text)
    if health is not None:
        return health
    about = wellbeing_question(text)
    adapter: Any = getattr(a.env, "wellbeing", None)
    if about is None or not hasattr(adapter, "records") or not shared(a, "wellbeing", PRIVATE_CATS):
        return None

    def reply(line: str) -> list[Any]:
        events: list[Any] = a._reply_events(turn_id, cid, line, tainted=True, cats=PRIVATE_CATS)
        return events

    try:
        rows = await adapter.records(about, limit=SHOWN, everything=not key_words(about))
    except SourceUnavailable as exc:
        return reply(plain_reason(str(exc), "project-wellbeing"))
    if not rows:
        return reply(NOTHING)
    return await _wellbeing_reply(a, turn_id, cid, rows)
