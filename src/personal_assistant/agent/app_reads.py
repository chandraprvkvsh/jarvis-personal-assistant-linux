"""Everyday questions about the connected apps that had a tool but no sure way
to it. "What did Focus Shield block today", "any Focus Shield alerts", "business hub: what's the status of Acme", "who
should I follow up with", "which applications are due", "what's on my calendar today", "what medicines are due".

Before this, each of these went to the model (which answered from nothing, or with "I could not look that up"), or
to a rule for another app. Here a closed set of QUESTIONS is matched by rules and answered from one READ tool call,
through the same dispatch as every other fast-path command (`AssistantLoop._run_router`): the kill switch, disabled
sources, the approval card for health data and the category tags all apply unchanged. Nothing here writes, and no
question text or app data reaches a model.

Only whole sentences are matched (anchored at both ends, after fillers are removed), so a write ("add a follow-up"),
advice ("should I follow up with Acme") or two requests in one sentence stay with the paths that owned them. Patterns
are linear: fixed words, bounded gaps, one lazy bounded capture between literals (tests/redos); input is capped.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from typing import Any

from personal_assistant.agent.router import Match
from personal_assistant.config import user_tz
from personal_assistant.contracts.tools import ToolResult

MAX_CHARS = 200
VOICE_ITEMS = 3  # spoken answers name at most this many items; the rest are counted
TEXT_ITEMS = 6
_F = re.IGNORECASE

_LEAD = re.compile(
    r"^(?:(?:hey|hi|ok|okay|so|um|uh|jarvis|please|yaar|accha|achha|arre|can you|could you|would you|will you) )+"
)
_TAILS = (" please", " jarvis", " yaar", " na", " zara", " for me", " right now")  # stripped by code: linear

FG = r"focus ?sh(?:ie|ei|i)ld"
FH = r"business ?hub"
_SHOW = r"(?:what are|what're|show|list|read|tell me|give me)(?: me| out)?"
_HI_SHOW = r"(?:dikhao|dikha do|batao|bata do|sunao|kya hain|kya hai|padho|padh do)"


def norm(text: str) -> str:
    """Lower case, punctuation to spaces (apostrophes kept), fillers at both ends removed."""
    t = text[:MAX_CHARS].lower().replace("\u2019", "'")
    t = re.sub(r"[^\w' ]+", " ", t).replace("_", " ")
    t = " ".join(t.split())
    t = _LEAD.sub("", t)
    for _ in range(4):
        cut = next((w for w in _TAILS if t.endswith(w)), None)
        if cut is None:
            break
        t = t[: -len(cut)]
    return t.strip()


def _any(patterns: tuple[re.Pattern[str], ...], t: str) -> re.Match[str] | None:
    for rx in patterns:
        m = rx.match(t)
        if m:
            return m
    return None


def _c(*sources: str) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(s, _F) for s in sources)


# ---------------------------------------------------------------- 1. Focus Shield: categories against today's limits
_LIMIT_OF = rf"(?:distraction |{FG} |daily )?limits?"
_FG_LIMITS = _c(
    rf"^what (?:did|has|does) {FG} (?:block(?:ed)?|flag(?:ged)?|catch|caught|stop(?:ped)?|limit(?:ed)?)(?: for me)?"
    r"(?: today| so far| so far today)?$",
    r"^(?:which|what) (?:distractions?|categories|category|apps?|sites?|things) (?:are|is|went|have gone|did i go) "
    r"(?:over|past|above|beyond) (?:the|my|their|its) limits?(?: today)?$",
    rf"^(?:am i|have i gone|did i go|have i been) (?:over|past|above) (?:the|my|any|a) {_LIMIT_OF}(?: today)?$",
    r"^(?:did|have) i (?:cross(?:ed)?|hit|exceed(?:ed)?|blown?|bust(?:ed)?|break|broken) (?:the|my|any|a) "
    rf"{_LIMIT_OF}(?: today)?$",
    rf"^{_SHOW} (?:my |the )?(?:{FG} |distraction |daily ){{1,2}}(?:limits|categories)(?: today| for today)?$",
    rf"^(?:{FG} |distraction )(?:limits|categories)(?: today)?$",
    rf"^{FG} ne (?:aaj )?(?:kya|kya kya|kuch) (?:block|flag|roka|pakda|rok)(?: kiya| kiye| hai| kiya hai)?(?: aaj)?$",
    r"^(?:aaj )?(?:kaun ?s[ai]|kis|kya) (?:category|categories|cheez|apps?|distraction) (?:ki )?limit (?:se |ke )?"
    r"(?:upar|paar|cross|bahar)(?: hai| hain| gayi| gaya| hui| ho gayi| ho gaya| chali gayi)?(?: aaj)?$",
    r"^(?:kya )?(?:maine|main|mene) (?:aaj )?(?:koi |apni |meri )?limit (?:cross|paar|todi|tod|exceed)"
    r"(?: kar di| ki| kiya| kar diya| kari| di| kar li)?(?: hai)?(?: kya)?(?: aaj)?$",
    rf"^(?:mer[ie] |aaj ki )?(?:distraction |{FG} (?:ki |ke )?)limits? {_HI_SHOW}$",
)

# ---------------------------------------------------------------- 2. Focus Shield: its inbox
_NOTE = r"(?:alerts?|notifications?|messages?|nudges?|notices?|updates?)"
_FG_INBOX = _c(
    rf"^(?:are there |do i have |have i got |got |is there )?(?:any |some )?(?:new |unread )?{FG} {_NOTE}"
    r"(?: today| for me| waiting| pending)?$",
    rf"^(?:what(?:'s| is|s)|anything) (?:new )?(?:in|on) (?:my |the )?{FG} inbox$",
    rf"^(?:show|read|check|give)(?: me| out)? (?:my |the )?(?:new |unread )?{FG} (?:inbox|{_NOTE})$",
    rf"^{FG} inbox$",
    rf"^(?:did|has) {FG} (?:send|sent|leave|left|flag|flagged|say|said|tell|told)(?: me)? "
    rf"(?:anything|something|any {_NOTE}|a message)(?: today| new)?$",
    rf"^what (?:did|does|has) {FG} (?:say|said|sent|send|tell me|told me|want)(?: today| to me)?$",
    rf"^(?:is there |got )?anything (?:new )?from {FG}(?: today)?$",
    rf"^{FG} (?:ka|ke|ki|mein|me) (?:inbox|{_NOTE}) (?:{_HI_SHOW}|check karo)$",
    rf"^{FG} (?:ne|se|mein|me) (?:kuch|koi|kya) (?:naya |nayi )?(?:bheja|aaya|aayi|alert|message|notification|bola|kaha|naya)"
    r"(?: hai| aaya| aayi| bheja)?(?: kya| hai kya)?$",
    rf"^(?:kya )?{FG} (?:ka|ki|ke) (?:koi |kuch )?(?:naya |nayi |naye )?{_NOTE} (?:hai|hain|aaya|aayi|aaye)(?: kya)?$",
)

# catalogue FOC-01: the model mixed up the gym's days, minutes and target. The figures are read out by code.
_FG_TODAY = _c(
    r"^how (?:am i|i'm) doing (?:today )?(?:on|with) (?:my )?focus(?: today| so far| this week)?$",
)

# ---------------------------------------------------------------- 4. Business Hub: tasks and follow-ups
_FU = r"follow ?ups?"
_FH_TASKS = _c(
    rf"^{_SHOW} (?:all )?(?:my |the |our )?(?:open |pending )?(?:{FH}|work app|pipeline) (?:tasks?|{_FU}|to ?dos?)$",
    rf"^(?:my |open )?{FH} (?:tasks?|{_FU}|to ?dos?)$",
    rf"^(?:what|which) {_FU} (?:are|do i have|have i got)(?: due| pending| open| overdue| left| waiting)?"
    r"(?: today| this week| now)?$",
    rf"^(?:are there |do i have |have i got |got )?(?:any )?(?:overdue |pending |open )?{_FU}"
    r"(?: due| pending| overdue| open| waiting| left)?(?: today| this week| now)?$",
    rf"^(?:show|list|read|tell me|give me)(?: me| out)? (?:my |the |all my )?(?:open |pending |overdue )?{_FU}"
    r"(?: due)?(?: today| this week)?$",
    rf"^my {_FU}(?: due)?(?: today| this week)?$",
    r"^who (?:should|do|must) i (?:need to |have to )?(?:follow up with|chase|ping|get back to|nudge)"
    r"(?: today| this week| next| first)?$",
    r"^(?:aaj )?(?:kis kis|kiske|kin logon|kis|kin)(?: ko| se| ke saath| ka)? (?:aaj )?follow ?up (?:karna|lena|krna) hai(?: aaj)?$",
    rf"^(?:mer[ei] |aaj ke |aaj ki )?{_FU} {_HI_SHOW}$",
    rf"^{FH} (?:ke|ki|ka|mein|me) (?:tasks?|{_FU}) {_HI_SHOW}$",
    rf"^(?:aaj )?(?:kaun ?se|kitne|koi) {_FU} (?:due|pending|baaki|bache)(?: hain| hai)?(?: aaj)?(?: kya)?$",
)
_TODAY_CUE = re.compile(r"\b(?:today|aaj|now|overdue|due|baaki|bache)\b")

# ---------------------------------------------------------------- 5. Business Hub: applications and their deadlines
_APPW = r"(?:applications?|grants?|fellowships?)"
_FH_DEADLINES = _c(
    rf"^(?:which|what) {_APPW} (?:are|is) (?:due|coming up|closing|ending)(?: soon| next| this week| this month| first)?$",
    rf"^{_SHOW} (?:my |the |our |upcoming )?(?:{_APPW}|{FH}) deadlines?$",
    rf"^(?:are there |do i have |have i got )?(?:any )?(?:{_APPW}|{FH}) deadlines?"
    r"(?: coming up| soon| this week| this month| due)?$",
    rf"^when(?:'s| is) (?:the |my |our )?next {_APPW}(?: deadline)?(?: due)?$",
    rf"^(?:my |upcoming )?(?:{_APPW}|{FH}) deadlines?$",
    rf"^(?:kaun ?s[ie]|kitn[ie]|koi) {_APPW} (?:due|pending|baaki|aane wali)(?: hain| hai)?(?: kya)?$",
    rf"^(?:agl[ie] |next |mer[ie] )?{_APPW} (?:ki |ke |ka )?deadlines? (?:kab hai|kab hain|{_HI_SHOW})$",
)
_FH_APPS = _c(
    r"^how(?:'s| is| are) (?:my |our |the )?(?:applications?|grants?)(?: going| doing| looking| coming along)$",
    rf"^(?:{FH} )?(?:what(?:'s| is|s) )?(?:the )?(?:status|state|progress) (?:of|on) (?:my |our |the )?applications?$",
    rf"^{_SHOW} (?:my |our |the |all my )?(?:open |active |current )?(?:{FH} )?applications$",
    rf"^(?:my |{FH} )applications$",
    r"^applications? status$",
    r"^mer[ie] applications? (?:ka status|ki status|kahan tak|kahan tak pahunchi|dikhao|batao|kaisi chal rahi hain|"
    r"ka kya haal hai|ka status kya hai|ka status batao)$",
)

# ---------------------------------------------------------------- 3. Business Hub: one deal by name
_DEALW = r"(?:deal|lead|investor|account|opportunity)"
_X = r"(.{2,60}?)"
_STATUS = r"(?:status|stage|state|update)"
_OF = r"(?:of|on|for|with) (?:the |my |our )?"
_WHATS = r"(?:what(?:'s| is|s) )?(?:the )?(?:current )?"
_FH_DEAL = _c(  # the app is named, or the sentence says deal / lead / investor
    rf"^{FH} {_WHATS}{_STATUS} {_OF}{_X}(?: {_DEALW})?$",
    rf"^(?:in|on|from|check|ask) {FH} {_WHATS}{_STATUS} {_OF}{_X}(?: {_DEALW})?$",
    rf"^{_WHATS}{_STATUS} {_OF}{_X}(?: {_DEALW})? (?:in|on) {FH}$",
    rf"^{_WHATS}(?:status|stage|state|update|latest) {_OF}{_X} {_DEALW}$",
    rf"^how(?:'s| is) (?:the |my |our )?{_X} {_DEALW}(?: going| doing| looking| coming along)?$",
    rf"^(?:any |what(?:'s| is) the )?(?:updates?|news|progress) (?:on|with|from) (?:the |my |our )?{_X} {_DEALW}$",
    rf"^(?:which|what) stage is (?:the |my |our )?{_X}(?: {_DEALW})? (?:in|at|on)$",
    rf"^where (?:is|are we on|are we with|do we stand on|do we stand with) (?:the |my |our )?{_X} {_DEALW}$",
    rf"^{FH} where (?:are we|do we stand) (?:with|on) (?:the |my |our )?{_X}$",
    rf"^{FH} (?:mein|me|pe|par) {_X} (?:ka|ki|ke) (?:status|stage|haal|update)(?: kya hai| batao| bata do)?$",
    rf"^{_X} (?:ke saath|wali|wala|ki|ka) {_DEALW} (?:ka |ki )?(?:kya )?(?:status|stage|haal|update|scene)"
    r"(?: kya hai| hai| batao)?$",
    rf"^{_X} {_DEALW} (?:ka|ki|ke) (?:status|stage|haal|update|scene)(?: kya hai| kya h| batao| bata do)?$",
    rf"^{_X} {_DEALW} kahan (?:tak )?(?:pahunchi hai|pahunchi|pahuncha|pahunch gayi|tak hai|atki hai|hai)$",
)
_FH_DEAL_SOFT = _c(  # no app and no deal word: answered only when Business Hub has a deal by that name
    rf"^where (?:are we|do we stand|am i|do i stand|did we get|did we land) (?:with|on) (?:the |my |our )?{_X}$",
    rf"^{_WHATS}{_STATUS} (?:of|on|for|with) (?!my |our ){_X}$",  # "what's the status of Northwind"
)
_NOT_A_DEAL = frozenset(
    """it that this them those these everything things thing all stuff the my our deals pipeline tasks task follow ups
    followups application applications outreach services service apps app model planner vitalis wellbeing work today week life plan project""".split()
)

# ---------------------------------------------------------------- 6. Momentum: today's time blocks
_BL2 = r"(?:time ?blocks?|focus ?blocks?|calendar blocks?)"
_BL = rf"(?:{_BL2}|blocks)"
_ONE_BLOCK = r"(?:time ?block|focus ?block|calendar block|block)"
_TODAY = r"(?: today| for today| for the day)?"
_BLOCKS = _c(
    r"^what(?:'s| is|s) (?:on|in) (?:my |the |today's )?calendar(?: today| for today| now| this (?:morning|afternoon|evening))?$",
    rf"^what (?:do i have|have i got) (?:on|in) (?:my |the )?calendar{_TODAY}$",
    rf"^{_SHOW} (?:my |the |today's )?{_BL}{_TODAY}$",
    rf"^(?:show|read|tell me|give me)(?: me| out)? (?:my |today's |the )calendar{_TODAY}$",
    r"^what(?:'s| is|s| have i| do i have) (?:blocked out|blocked off|time ?blocked|blocked|booked)"
    rf"(?: (?:on|in) (?:my |the )?calendar)?{_TODAY}$",
    rf"^(?:do i have |have i got |are there )?(?:any )?{_BL2}(?: left)?{_TODAY}$",
    rf"^(?:my |today's )calendar{_TODAY}$",
    r"^calendar (?:for )?today$",
    rf"^(?:aaj|mer[ae] aaj) (?:ke |ka |ki )?(?:calendar|{_BL}) (?:mein |me |pe |par )?(?:kya kya hai|{_HI_SHOW})$",
    r"^aaj calendar (?:mein|me|pe|par) kya(?: kya)? hai$",
    rf"^mer[ae] (?:calendar|{_BL2}) (?:mein |me |pe |par )?(?:aaj )?(?:kya kya hai|{_HI_SHOW})$",
)
_NEXT_BLOCK = _c(
    rf"^(?:when(?:'s| is)|what(?:'s| is|s)) (?:my |the )?next {_ONE_BLOCK}$",
    rf"^agla {_ONE_BLOCK} (?:kab|kitne baje|kya) hai$",
)

# ---------------------------------------------------------------- 7. Vitalis: due reminders, appointments, labs
_MED = r"(?:medicines?|medications?|meds|tablets?|pills?|dawaiyan|dawaai|dawai|davai|dawa|goliyan|goli)"
_DOC = r"(?:doctor'?s?|dentist|dental|clinic|hospital|medical|health|physio|vitalis)"
_SOON = r"(?: today| now| tonight| soon| next| this (?:morning|evening))?"
_VIT_MED = _c(
    rf"^(?:what|which) {_MED} (?:are|is) due{_SOON}$",
    rf"^(?:what|which) {_MED} do i (?:need|have) to take{_SOON}$",
    rf"^(?:are there |do i have |have i got )?(?:any )?{_MED} (?:due|to take|reminders?){_SOON}$",
    rf"^when(?:'s| is) (?:my |the )?next {_MED}(?: due| reminder)?$",
    rf"^{_SHOW} (?:my |the )?(?:medication|medicine|meds?|tablet|pill) reminders(?: today| for today| due)?$",
    r"^(?:my |any )?(?:medication|medicine) reminders(?: today| due)?$",
    rf"^(?:aaj |abhi )?(?:kaun ?s[ie]|kya|koi) {_MED} (?:leni|lena|khani|khana) hai(?: aaj| abhi)?(?: kya)?$",
    rf"^(?:aaj |abhi )?(?:kaun ?s[ie]|koi) {_MED} (?:due|baaki|bachi) hai(?: kya)?$",
    rf"^(?:mer[ie] )?{_MED} (?:kab|kitne baje) (?:leni|lena|khani|khana) hai$",
    rf"^(?:mer[ei] )?(?:dawai|medicine) (?:ke |ki |ka )?reminders? {_HI_SHOW}$",
)
_VIT_ANY = _c(
    rf"^{_SHOW} (?:my |the )?(?:vitalis|health) reminders(?: today| for today| due)?$",
    r"^(?:my |any )?(?:vitalis|health) reminders(?: today| due)?$",
    rf"^(?:mer[ei] )?(?:vitalis|health) (?:ke |ki |ka )?reminders? {_HI_SHOW}$",
)
_VIT_APPT = _c(
    rf"^when(?:'s| is) (?:my |the )?next {_DOC} (?:appointment|visit|checkup|check up)$",
    r"^when(?:'s| is) (?:my |the )?(?:next )?(?:appointment|visit) with (?:the |my )?(?:doctor|dentist|physio)$",
    rf"^(?:are there |do i have |have i got )?(?:any |an? )?(?:upcoming )?{_DOC} (?:appointments?|visits?)"
    r"(?: coming up| soon| this week| today| tomorrow| scheduled| booked)?$",
    rf"^(?:show|list|what are|what're)(?: me)? (?:my |the )?(?:upcoming )?{_DOC} appointments$",
    r"^(?:agl[ia] |next |mer[ia] )?(?:doctor|dentist) (?:ka |ki |ke saath |se )?appointment kab hai$",
)
_VIT_LAB = _c(
    r"^(?:what|which|are there any|any|do i have any) (?:lab ?tests?|labs|blood ?tests?|lab work) (?:are |is )?"
    r"(?:due|coming up|pending)(?: soon| this week)?$",
)


# ---------------------------------------------------------------- 4. the user's own notes
# "what did I note about the wifi?" was answered by the model with a remark about undoing notes
_NOTES = _c(
    r"^what did i (?:note|write|jot)(?: down)? (?:about|on|regarding) (?:the |my |our )?(.{2,80})$",
    r"^what do(?:es)? my notes? say (?:about|on) (?:the |my |our )?(.{2,80})$",
    r"^(?:search|check|look in|look through) my notes (?:for|about) (?:the |my |our )?(.{2,80})$",
    r"^(?:find|show|read)(?: me)? my notes? (?:about|on|for) (?:the |my |our )?(.{2,80})$",
)

# catalogue WRK-15: the model invented three competitors "from your notes". A fixed search of the notes instead.
_COMPETITORS = _c(
    r"^(?:what|which) competitors (?:did|have) (?:we|i) (?:note|noted|write down|written down|jot down)(?: down)?$",
    r"^who (?:are|were) the competitors (?:we|i) noted(?: down)?$",
)


def _deal_name(raw: str) -> str | None:
    name = re.sub(r"^(?:the|my|our) ", "", raw.strip())
    words = name.split()
    if not words or len(name) < 2 or all(w in _NOT_A_DEAL for w in words):
        return None
    if words[0] in ("my", "our", "the", "a", "an") or re.search(r"\b(?:and|or|then|also|aur)\b", name):
        return None  # "my tasks", or two things in one sentence
    return name


def match(text: str, today: date, *, voice: bool = False) -> Match | None:
    """The app read asked for in `text`, as a fast-path Match, or None (every other path stays as it was)."""
    if not text or len(text) > MAX_CHARS:
        return None
    t = norm(text)
    if not t:
        return None
    extra: dict[str, Any] = {"voice": True} if voice else {}
    if _any(_FG_LIMITS, t):
        return Match("focus_shield.categories", {}, "app_fg_limits", extra=extra)
    if _any(_FG_INBOX, t):
        return Match("focus_shield.inbox", {}, "app_fg_inbox", extra=extra)
    if _any(_FG_TODAY, t):
        return Match("focus_shield.status", {}, "app_fg_status", extra=extra)
    if _any(_FH_TASKS, t):
        due = None
        if "this week" in t:
            due = (today + timedelta(days=6)).isoformat()
        elif _TODAY_CUE.search(t):
            due = today.isoformat()
        args: dict[str, Any] = {"limit": 50}
        if due:
            args["due_on_or_before"] = due
        return Match("business_hub.tasks", args, "app_fh_tasks", extra={**extra, "today": today.isoformat()})
    if _any(_FH_DEADLINES, t):
        return Match("business_hub.deadlines", {}, "app_fh_deadlines", extra=extra)
    if _any(_FH_APPS, t):
        return Match("business_hub.applications", {"limit": 50}, "app_fh_apps", extra=extra)
    for patterns, soft in ((_FH_DEAL, False), (_FH_DEAL_SOFT, True)):
        m = _any(patterns, t)
        name = _deal_name(m.group(1)) if m else None
        if name:
            more = {**extra, "today": today.isoformat(), **({"soft": True} if soft else {})}
            return Match("business_hub.deal_status", {"name": name}, "app_fh_deal", extra=more)
    if (m := _any(_NOTES, t)) is not None and not re.search(
        r"\b(?:and|then|also|aur)\b|\bin (?:my|the) notes?$", m.group(1)
    ):
        return Match("notes.search", {"query": m.group(1).strip(), "limit": TEXT_ITEMS}, "app_notes",
                     extra={**extra, "today": today.isoformat()})  # fmt: skip
    if _any(_COMPETITORS, t):
        # both forms: the index has no stemming
        return Match("notes.search", {"query": "competitor competitors", "limit": TEXT_ITEMS}, "app_notes",
                     extra={**extra, "about": "competitors", "today": today.isoformat()})  # fmt: skip
    if _any(_NEXT_BLOCK, t):
        return Match("momentum.time_blocks", {}, "app_blocks", extra={**extra, "next": True})
    if _any(_BLOCKS, t):
        return Match("momentum.time_blocks", {}, "app_blocks", extra=extra)
    for patterns, cat, hours in (
        (_VIT_MED, "medication", 48),
        (_VIT_APPT, "appointment", 336),
        (_VIT_LAB, "lab", 336),
        (_VIT_ANY, None, 48),
    ):
        if _any(patterns, t):
            vargs: dict[str, Any] = {"hours": hours}
            if cat:
                vargs["category"] = cat
            return Match("vitalis.reminders_due", vargs, "app_vit_due", extra=extra)
    return None


_ADAPTER = {
    "focus_shield": "focus_shield",
    "business_hub": "business_hub",
    "momentum": "momentum",
    "notes": "notes",
    "vitalis": "vitalis",
}


async def ready(a: Any, m: Match, text: str) -> bool:
    """May this turn be answered here? The tool and its app must be set up. A health question passes Vitalis's own
    input gate first (anything it holds back, or a gate that is down, stays with the path that shows its fixed text).
    A soft deal question ("where are we with Acme") is ours only when Business Hub has a deal by that name."""
    if a.registry.get(m.tool) is None:
        return False
    if getattr(a.env, _ADAPTER.get(m.tool.split(".", 1)[0], ""), None) is None:
        return False
    if m.tool.startswith("vitalis."):
        from personal_assistant.agent import health_gate

        try:
            dec = await health_gate.check_input(text, client=a.safety_client)
        except Exception:  # noqa: BLE001 - fail closed: the existing Vitalis path owns the turn
            return False
        if isinstance(dec, health_gate.Blocked | health_gate.Unavailable):
            return False
    if m.extra.get("soft"):
        from personal_assistant.tools.coverage import find_deals

        pol = a.settings.get_sync().sources.get("business_hub")
        if pol is not None and not pol.enabled:
            return False  # a switched-off source is not even asked whether it knows the name
        try:
            rows = await a.env.business_hub.deals(None, 50)
        except Exception:  # noqa: BLE001 - the app is down: the other paths say so
            return False
        return bool(find_deals(str(m.args.get("name", "")), rows))
    return True


# ---------------------------------------------------------------- answers (from the tool result, never a model)
_CTRL = re.compile(r"[\x00-\x1f\x7f]")
_MARKUP = re.compile(r"[`*_#|<>\[\]{}]")


def clean(v: Any, limit: int = 60) -> str:
    """An app's own text (a title, a name) as one short plain phrase: no control characters, markup or line breaks."""
    s = _MARKUP.sub(" ", _CTRL.sub(" ", str(v if v is not None else "")))
    s = re.sub(r"https?://\S+", "", s)
    s = " ".join(s.split())
    return s if len(s) <= limit else s[: limit - 1].rstrip() + "…"


def _n(v: Any) -> int:
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else 0


def _plural(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else (many or one + 's')}"


def _listed(items: list[str], voice: bool, noun: str = "more") -> str:
    limit = VOICE_ITEMS if voice else TEXT_ITEMS
    shown = items[:limit]
    rest = len(items) - len(shown)
    return "; ".join(shown) + (f"; and {rest} {noun}" if rest > 0 else "")


def _day_words(iso: Any, today: date) -> str:
    try:
        d = date.fromisoformat(str(iso or "")[:10])
    except ValueError:
        return ""
    n = (d - today).days
    if n == 0:
        return "today"
    if n == 1:
        return "tomorrow"
    if n == -1:
        return "yesterday"
    if n < -1:
        return f"{-n} days ago"
    if n < 7:
        return d.strftime("%A")
    return f"{d.day} {d.strftime('%B')}"


def _days_left(n: Any) -> str:
    if not isinstance(n, int) or isinstance(n, bool):
        return ""
    if n < 0:
        return f"{_plural(-n, 'day')} overdue"
    return "due today" if n == 0 else "due tomorrow" if n == 1 else f"due in {n} days"


def _today_of(m: Match) -> date:
    try:
        return date.fromisoformat(str(m.extra.get("today")))
    except ValueError:
        return date.today()


def _fg_limits(data: Any, voice: bool) -> str:
    rows = [r for r in data if isinstance(r, dict) and clean(r.get("name"))] if isinstance(data, list) else []
    head = "Focus Shield tracks time against your daily limits; it does not block anything."
    if not rows:
        return f"{head} It has no distraction categories set up yet."

    def line(r: dict[str, Any]) -> str:
        lim = _n(r.get("daily_limit_min"))
        used = _n(r.get("today_min"))
        return (
            f"{clean(r['name'], 40)}, {used} of {lim} minutes"
            if lim
            else f"{clean(r['name'], 40)}, {used} minutes"
        )

    over = [r for r in rows if r.get("over") is True]
    rest = sorted((r for r in rows if r.get("over") is not True), key=lambda r: -_n(r.get("today_min")))
    used = [r for r in rest if _n(r.get("today_min"))]
    if over:
        out = f"Over the limit today: {_listed([line(r) for r in over], voice)}."
        if rest:
            out += f" {_plural(len(rest), 'other category', 'other categories')} within the limit."
        return f"{head} {out}"
    if used:
        return (
            f"{head} Nothing is over its limit today. Most used: {_listed([line(r) for r in used], voice)}."
        )
    return f"{head} Nothing is over its limit today, and no distraction time is logged yet."


def _fg_inbox(data: Any, voice: bool) -> str:
    rows = [r for r in data if isinstance(r, dict)] if isinstance(data, list) else []
    titles = [clean(r.get("title") or r.get("kind"), 60) for r in rows]
    titles = [x for x in titles if x]
    if not titles:
        return "Focus Shield has no unread notices."
    return f"Focus Shield has {_plural(len(titles), 'unread notice')}: {_listed(titles, voice)}."


def _fg_status(data: Any) -> str:
    """Today's distraction minutes and this week's targets. The relationship target is never read out here."""
    d = data if isinstance(data, dict) else {}
    out = []
    dist = d.get("distraction")
    if isinstance(dist, dict) and isinstance(dist.get("total_min"), int):
        out.append(f"Distraction time today: {_plural(_n(dist['total_min']), 'minute')}.")
        over = [x for x in (clean(v, 40) for v in dist.get("over_limit") or []) if x]
        if over:
            out.append(f"Over the limit: {', '.join(over[:TEXT_ITEMS])}.")
    for t in d.get("targets") or []:
        if not isinstance(t, dict) or t.get("key") not in ("gym", "outreach"):
            continue
        done, target = t.get("done"), t.get("target")
        if not isinstance(done, int) or not isinstance(target, int):
            continue
        what = "Gym days" if t["key"] == "gym" else "Outreach sent"
        pace = clean(t.get("pace"), 20).replace("_", " ")
        out.append(f"{what} this week: {done} of {target}" + (f" ({pace})." if pace else "."))
    if not out:
        return "Focus Shield answered, but it has no focus figures for today."
    return "Focus Shield. " + " ".join(out)


def extra_categories(m: Any, result: ToolResult, pending: bool) -> list[str]:
    """Categories a reply carries beyond its app's own: gym days are health (quality/data_answers.py tags them so)."""
    if getattr(m, "kind", "") == "mom_about" and not pending and result.ok:
        from personal_assistant.agent.routing.dispatch import WB_MARK
        from personal_assistant.security import content_category
        from personal_assistant.security.consent import profile_section_category

        rows = [r for r in result.data or [] if isinstance(r, dict)]
        # said to the user, never replayed to the planner model (its tool is not offered to the model for the same reason)
        found: set[str | None] = {
            WB_MARK,
            *(profile_section_category(str(r.get("section") or "")) for r in rows),
        }
        found |= {content_category.classify(str(r.get("body") or "")) for r in rows}
        return sorted(c for c in found if c and c != "general")
    if getattr(m, "kind", "") != "app_fg_status" or pending or not result.ok:
        return []
    return ["health"] if "Gym days" in _fg_status(result.data) else []


def _fh_tasks(m: Match, data: Any, voice: bool) -> str:
    today = _today_of(m)
    rows = (
        [r for r in data if isinstance(r, dict) and clean(r.get("title"))] if isinstance(data, list) else []
    )
    due = m.args.get("due_on_or_before")
    scope = "" if not due else " due this week" if due != today.isoformat() else " due today or overdue"
    if not rows:
        return f"Business Hub has no open tasks or follow-ups{scope}."
    items = []
    for r in rows:
        when = _day_words(r.get("due_date"), today)
        items.append(clean(r["title"]) + (f" ({when})" if when else ""))
    return f"Business Hub: {_plural(len(rows), 'open task')}{scope}: {_listed(items, voice)}."


def _fh_deadlines(data: Any, voice: bool) -> str:
    rows = (
        [r for r in data if isinstance(r, dict) and clean(r.get("program"))] if isinstance(data, list) else []
    )
    if not rows:
        return "Business Hub has no application deadlines in the next 14 days."
    items = []
    for r in rows:
        bits = [
            x for x in (_days_left(r.get("days_left")), clean(r.get("status"), 20).replace("_", " ")) if x
        ]
        step = clean(r.get("next_step"), 60)
        line = clean(r["program"], 50) + (f" ({', '.join(bits)})" if bits else "")
        items.append(line + (f", next step: {step}" if step and not voice else ""))
    head = _plural(len(rows), "application deadline")
    return f"Business Hub: {head} in the next 14 days: {_listed(items, voice)}."


def _fh_apps(data: Any, voice: bool) -> str:
    rows = (
        [r for r in data if isinstance(r, dict) and clean(r.get("program"))] if isinstance(data, list) else []
    )
    if not rows:
        return "Business Hub has no applications yet."
    items = []
    for r in rows:
        bits = [clean(r.get("status"), 20).replace("_", " ")]
        total = _n(r.get("items_total"))
        if total:
            bits.append(f"{_n(r.get('items_answered'))} of {total} answered")
        bits.append(_days_left(r.get("days_left")))
        name = " ".join(x for x in (clean(r["program"], 40), clean(r.get("cycle_label"), 20)) if x)
        items.append(f"{name} ({', '.join(b for b in bits if b)})")
    return f"Business Hub: {_plural(len(rows), 'application')}: {_listed(items, voice)}."


def _deal_line(d: dict[str, Any], today: date, voice: bool) -> str:
    name = clean(d.get("title"), 50)
    org = clean(d.get("org_name"), 40)
    if org and org.lower() not in name.lower():
        name = f"{name} ({org})" if name else org
    out = f"{name}: stage {clean(d.get('stage'), 20).replace('_', ' ') or 'unknown'}"
    since = d.get("stage_changed_utc")
    if isinstance(since, int) and not isinstance(since, bool) and since > 0:
        days = (today - datetime.fromtimestamp(since, user_tz()).date()).days
        if days >= 0:
            out += " since today" if days == 0 else f" for {_plural(days, 'day')}"
    nxt = d.get("next_task")
    if isinstance(nxt, dict) and clean(nxt.get("title")):
        when = _day_words(nxt.get("due_date"), today)
        out += f". Next step: {clean(nxt['title'])}" + (f", due {when}" if when else "")
    elif not voice:
        out += ". No next step is set"
    return out


def _fh_deal(m: Match, data: Any, voice: bool) -> str:
    today = _today_of(m)
    d = data if isinstance(data, dict) else {}
    asked = clean(d.get("query") or m.args.get("name"), 60)
    found = [x for x in d.get("matches") or [] if isinstance(x, dict)]
    if not found:
        names = [clean(x, 40) for x in d.get("open") or [] if clean(x, 40)]
        tail = f" Open deals: {_listed(names, voice)}." if names else " It has no open deals."
        return f"Business Hub has no deal matching '{asked}'.{tail}"
    if len(found) == 1:
        return "Business Hub: " + _deal_line(found[0], today, voice) + "."
    lines = [_deal_line(x, today, True) for x in found]
    return f"Business Hub has {len(found)} deals matching '{asked}': {_listed(lines, voice)}."


_HHMM = re.compile(r"(\d{1,2}):(\d{2})(?::\d{2})?$")


def _clock(v: Any) -> str:
    m = _HHMM.search(str(v or "").strip().split("T")[-1].split(" ")[-1])
    if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
        return ""
    return f"{int(m.group(1)):02d}:{m.group(2)}"


def _blocks(m: Match, data: Any, voice: bool) -> str:
    d = data if isinstance(data, dict) else {}
    rows = [r for r in d.get("blocks") or [] if isinstance(r, dict) and _clock(r.get("start_local"))]
    now = _clock(d.get("now_local"))

    def line(r: dict[str, Any]) -> str:
        end = _clock(r.get("end_local"))
        span = _clock(r["start_local"]) + (f" to {end}" if end else "")
        mark = " (done)" if r.get("status") == "done" else ""
        return f"{span} {clean(r.get('title')) or 'untitled block'}{mark}"

    if m.extra.get("next"):
        ahead = [
            r for r in rows if r.get("status") != "done" and (not now or _clock(r["start_local"]) >= now)
        ]
        if not ahead:
            return "You have no more time blocks on today's plan in Momentum."
        return f"Your next block: {line(ahead[0])}."
    if not rows:
        return "You have no time blocks on today's plan in Momentum."
    return f"Today's {_plural(len(rows), 'block')} in Momentum: {_listed([line(r) for r in rows], voice)}."


_VIT_WHAT = {"medication": "medication reminders", "appointment": "appointments", "lab": "lab reminders"}


_NOTE_DAY = re.compile(r"^Quick note (\d{4}-\d\d-\d\d)")


def _notes(m: Match, data: Any, voice: bool) -> str:
    rows = [r for r in data if isinstance(r, dict) and clean(r.get("text"))] if isinstance(data, list) else []
    about = clean(m.extra.get("about") or m.args.get("query"))
    if not rows:
        return (
            f"I found no note about {about} that I can read out. Notes about health or relationships are private: "
            "they are not searched here."
        )

    def line(r: dict[str, Any]) -> str:
        day = _NOTE_DAY.match(str(r.get("heading") or ""))
        said = _day_words(day.group(1), _today_of(m)) if day else ""
        return f'"{clean(r["text"], 160 if voice else 300)}"' + (f" (noted {said})" if said else "")

    return f"Your notes about {about}: {_listed([line(r) for r in rows], voice)}."


def render(m: Match, result: ToolResult, pending: bool) -> str:
    voice = bool(m.extra.get("voice"))
    if pending:
        what = _VIT_WHAT.get(str(m.args.get("category")), "health reminders")
        if result.summary.startswith("Already awaiting"):
            return f"That is already waiting for your approval: reading your Vitalis {what}."
        said = f"That is health data, so I need your approval to read your Vitalis {what}."
        return said + (" Approve it on the screen." if voice else "")
    if not result.ok:
        return result.summary
    if m.kind == "app_fg_limits":
        return _fg_limits(result.data, voice)
    if m.kind == "app_fg_inbox":
        return _fg_inbox(result.data, voice)
    if m.kind == "app_fg_status":
        return _fg_status(result.data)
    if m.kind == "app_fh_tasks":
        return _fh_tasks(m, result.data, voice)
    if m.kind == "app_fh_deadlines":
        return _fh_deadlines(result.data, voice)
    if m.kind == "app_fh_apps":
        return _fh_apps(result.data, voice)
    if m.kind == "app_fh_deal":
        return _fh_deal(m, result.data, voice)
    if m.kind == "app_notes":
        return _notes(m, result.data, voice)
    if m.kind == "app_blocks":
        return _blocks(m, result.data, voice)
    return result.summary
