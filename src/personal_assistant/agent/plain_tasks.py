"""Things to do, and things done, said as plain statements.

Before: "also I need to buy curd and tomatoes and call the gas agency" went to the model, which said it had added them
and was then corrected ("Nothing was added or changed"); "I paid the electricity bill" was taken as a spending log and
the task "pay the electricity bill" stayed open.

`todo_items(text, today, now)`   the tasks a plain statement of errands names, as router matches, or None;
`done_statement(text, env)`      the open task a plain "I did X" / "X is done" is about, as a mark-done match, or None;
`handle(...)`                    the turn: every write is PROPOSED on an approval card, never run (the user did not
                                 give a command), and the reply says so. None means "not one of these": the sentence
                                 goes on exactly as before.

Kept narrow on purpose. A statement of errands must start with "I need to / have to / must / should ..." and every
item with an everyday errand verb (buy, call, pay, book, ...). Anything about health, medicines, feelings or people's
private matters, any question, and any sentence with a condition ("but", "if", "because") is left alone. A "done"
statement is only read when exactly one open task is about the same thing; an amount ("I paid 500 for groceries")
stays a spending log.

Linear patterns: each is anchored, with one bounded lazy run; the text is capped at MAX_CHARS.
"""

from __future__ import annotations

import re
from datetime import date, datetime
from typing import Any
from uuid import UUID

from personal_assistant.agent import router
from personal_assistant.agent.routing import privacy

__all__ = ["done_statement", "handle", "todo_items"]

MAX_CHARS = 240
MAX_ITEMS = 5
_I = re.I
_LEAD = r"(?:(?:also|and|oh|ok|okay|so|hmm|right|plus|btw|by the way|today|tomorrow)[, ]{1,2}){0,3}"
_NEED = (
    r"(?:i (?:also |still |really |just )?(?:need|have|got|ought)(?: also)? to"
    r"|i(?:'ve| have) (?:also |still |just )?got to"
    r"|i (?:also |still |really |just )?(?:must|should|gotta)"
    r"|i(?:'ll| will)(?: also)? (?:have|need) to"
    r"|(?:need|have|got) to|gotta)"
)
_STATEMENT = re.compile(rf"^{_LEAD}{_NEED} (?:also |still |just )?(?P<body>.{{3,200}})$", _I)
# "..., can you put that on my list" is the request, not part of the errand (the title kept it)
_LIST_ASK = re.compile(
    r"(?: ?[,;.] ?| )(?:and )?(?:(?:can|could|will|would) you (?:please )?|please |pls )?"
    r"(?:(?:put|add|stick|pop) (?:that|it|this|them) (?:on|to|onto|in) (?:my |the )?(?:(?:to-?do|task) ?list|list|tasks|planner)"
    r"|(?:note|write|jot) (?:that|it|this) down)(?: for me)?(?:,? (?:please|pls))?[?]?$",
    _I,
)
# everyday errands only: the first word(s) of every item
_ERRAND = (
    r"(?:buy|purchase|order|pick up|pickup|collect|fetch|bring|drop off|drop|deliver|return|exchange"
    r"|call|ring|phone|text|message|whatsapp|email|e-mail|mail|post|courier|send|reply to|respond to|write to"
    r"|pay|book|renew|recharge|top up|refill the|cancel|schedule|reschedule|arrange|confirm"
    r"|submit|file|fill(?: in| out| up)?|print|scan|sign|photocopy|xerox|upload|download"
    r"|clean|wash|iron|fold|fix|repair|service|replace|install|charge|water|feed|pack|unpack|sort"
    r"|withdraw|deposit|transfer|update|apply for|register for|sign up for|enrol(?:l)? (?:in|for)"
    r"|get (?:the|my|a|an|some|more|our)|make (?:a|an|the)|go to the|visit the|check (?:the|my|on the|with the)"
    r"|finish|complete|prepare|draft|review|revise|read|write)"
)
_ERRAND_START = re.compile(rf"^(?:to )?{_ERRAND}\b", _I)
# where one item ends and the next begins: only in front of another errand verb ("buy curd and tomatoes" stays whole)
_SPLIT = re.compile(
    # single spaces only (the caller collapses whitespace first): a run of blanks must not be re-scanned from every start
    rf"(?: ?[,;] ?(?:and )?(?:then )?(?:also )?| and (?:then )?(?:also )?| then | plus )"
    rf"(?:(?:i )?(?:also )?(?:need|have|got) to |to )?(?={_ERRAND}\b)",
    _I,
)
# not an errand list: a condition, a question, a feeling, a health or private matter (those have their own paths)
_NOT_ERRANDS = re.compile(
    r"\?|\b(?:but|because|bcoz|cuz|if|unless|though|although|however|otherwise|so that|or else|whether|why|how|what"
    r"|feel|feeling|felt|sad|lonely|alone|stress\w*|anxious|anxiety|worried|worry|scared|afraid|upset|depress\w*"
    r"|cry|crying|tired|exhausted|overwhelm\w*|hopeless|miss (?:him|her|them|you)|hate|angry"
    r"|someone|somebody|anyone|anybody|help me|myself|my life|die|dying|kill\w*|hurt\w*|harm\w*|suicid\w*"
    r"|sleep|rest|relax|eat|drink|smok\w*|quit|lose weight|gain weight|diet|workout|exercise"
    r"|doctor|dr|hospital|clinic|therap\w*|counsel\w*|psychiatr\w*|surgery|scan report|blood test|test results?"
    r"|ex|break ?up|divorce|lawyer|police)\b",
    _I,
)
_CLOCK = re.compile(
    r"\b(?:at|by|around) \d{1,2}(?::[0-5]\d)? ?(?:am|pm)\b|\b\d{1,2}(?::[0-5]\d)? ?(?:am|pm)\b", _I
)


def _plain(text: str) -> str:
    return " ".join((text or "").split()).strip(" .!")


def _blocked(t: str) -> bool:
    """Health, medicines, feelings, private matters and anything crisis-looking stay with their own paths."""
    from personal_assistant.agent import health_gate, task_phrases
    from personal_assistant.agent.routing import danger

    return bool(
        _NOT_ERRANDS.search(t)
        or task_phrases._LIST_MEDS.search(t)
        or health_gate.health_flavoured(t)
        or privacy.private_words(t)
        or danger.looks_like_crisis(t)
    )


def todo_items(
    text: str, today: date | None = None, now: datetime | None = None
) -> list[router.Match] | None:
    """The add-task (or timed add-reminder) matches for a plain statement of errands, or None."""
    t = _plain(text)
    if not 8 <= len(t) <= MAX_CHARS:
        return None
    m = _STATEMENT.match(t)
    if m is None or _blocked(_LIST_ASK.sub("", t)):
        return None
    body = _LIST_ASK.sub("", m.group("body")).strip(" ,")
    if not _ERRAND_START.match(body):
        return None
    pieces = [re.sub(r"^to\s+", "", p.strip(" ,.;"), flags=_I) for p in _SPLIT.split(" ".join(body.split()))]
    pieces = [p for p in pieces if p]
    if not 1 <= len(pieces) <= MAX_ITEMS or any(not _ERRAND_START.match(p) or len(p) < 3 for p in pieces):
        return None
    out: list[router.Match] = []
    for p in pieces:
        got: Any = None
        if _CLOCK.search(p):  # "call the bank at 4 pm": a timed reminder, as "remind me to ..." would make it
            got = router.route(f"remind me to {p}", today, now)
            if not (isinstance(got, router.Match) and got.tool == "momentum.add_reminder"):
                return None
        else:
            got = router._task_match(p, today)
            if not (isinstance(got, router.Match) and got.tool == "momentum.add_task"):
                return None
        out.append(got)
    return out


# ------------------------------------------------------------------------------------------------ "I did X"
_OK = r"(?:(?:ok|okay|oh|yes|yep|yeah|so|btw|done|finally|haan|ji)[,.! ]{1,3}){0,2}"
_DID = (
    r"paid|bought|purchased|got|ordered|picked up|collected|fetched|brought|dropped off|delivered|returned|exchanged"
    r"|called|rang|phoned|texted|messaged|emailed|mailed|posted|couriered|sent|replied to|wrote to"
    r"|booked|renewed|recharged|cancell?ed|scheduled|rescheduled|arranged|confirmed"
    r"|submitted|filed|filled(?: in| out| up)?|printed|scanned|signed|uploaded|downloaded"
    r"|cleaned|washed|ironed|fixed|repaired|serviced|replaced|installed|charged|watered|fed|packed|sorted"
    r"|withdrew|deposited|transferred|updated|applied for|registered for|signed up for"
    r"|finished|completed|did|done|made|prepared|drafted|reviewed|revised|read|wrote|visited|went to|checked"
)
_STATE = (
    r"paid|done|bought|ordered|collected|delivered|returned|sent|posted|booked|renewed|recharged|cancell?ed|scheduled"
    r"|confirmed|submitted|filed|filled|printed|signed|cleaned|washed|fixed|repaired|replaced|sorted|finished|complete"
    r"|completed|handled|taken care of"
)
_DONE_FORMS = (
    re.compile(
        rf"^{_OK}(?:i|we)(?:'ve| have)? (?:just |already |finally |also )?(?P<verb>{_DID}) (?P<obj>.{{2,80}})$",
        _I,
    ),
    re.compile(rf"^{_OK}(?P<verb>{_DID}) (?P<obj>.{{2,80}})$", _I),
    re.compile(
        rf"^{_OK}(?P<obj>.{{2,80}}?) (?:is|are|has been|have been|got|was|were) (?:now |already |finally |all )?"
        rf"(?P<verb>{_STATE})(?: now| already)?$",
        _I,
    ),
    re.compile(
        r"^(?P<obj>.{2,80}?) (?P<verb>(?:khatam|complete|done|poora|pura) ho gaya|ho gaya|ho gayi|ho gya|ho aayi|ho aaya|ho chuka|ho chuki|kar diya|kar di|kar liya"
        r"|kar li|bhar diya|bhar di|le aaya|le aayi|le liya|le li|de diya|de di|bhej diya|bhej di|kharid liya|kharid li"
        r"|karwa diya|karwa liya)(?: hai| h)?$",
        _I,
    ),
)
# not a plain "it is done": a negation, a part, an amount (a spending log), a question, a second request
_NOT_DONE = re.compile(
    r"\?|\d|₹|\$|\b(?:rs|rupees?|bucks|not|no|never|yet|almost|nearly|half|partly|partially|some of|only|still|again"
    r"|but|if|because|when|should|need|want|will|going to|about to|forgot|forget|nahi|nahin|mat|abhi tak|kya|kyun|kab"
    r"|please|remind|add|and then)\b|n't\b|n’t\b",
    _I,
)
_STOP = frozenset(
    """the my a an our your this that these those some all for to of on in at by with from and it its is are was were
    be been task tasks list item today tomorrow now just already finally also one new old bill bills ka ki ke ko se
    hai h wala wali wale waala waali kaam""".split()  # "bijli wala task ho gaya" names "bijli"
)  # "bill" alone names nothing: it never decides a match by itself (see _GENERIC)
_GENERIC = frozenset(
    {"bill", "bills", "form", "forms", "call", "email", "mail", "payment", "order", "thing", "stuff"}
)
_IRREGULAR = {
    "paid": "pay", "bought": "buy", "got": "get", "sent": "send", "rang": "ring", "did": "do", "done": "do",
    "made": "make", "wrote": "write", "written": "write", "went": "go", "brought": "bring", "fed": "feed",
    "withdrew": "withdraw", "read": "read", "took": "take", "taken": "take",
}  # fmt: skip


def _stem(word: str) -> str:
    w = word.lower()
    if w in _IRREGULAR:
        return _IRREGULAR[w]
    for suf in ("ing", "ed", "es", "s"):
        if len(w) - len(suf) >= 3 and w.endswith(suf):
            w = w[: -len(suf)]
            break
    if len(w) >= 4 and w[-1] == w[-2] and w[-1] not in "aeiouls":  # "dropped" -> "drop"
        w = w[:-1]
    return w.rstrip("e") if len(w) >= 4 else w


def _same(a: str, b: str) -> bool:
    return a == b or (len(a) >= 4 and len(b) >= 4 and a[:4] == b[:4])


def _words(text: str) -> list[str]:
    return [_stem(w) for w in re.findall(r"[a-z]{2,}", text.lower()) if w not in _STOP or w in _GENERIC]


def _score(obj: str, verb: str, title: str) -> float:
    """How surely a done statement is about this task: every content word of the object must be in the title, at
    least one of them a specific word; the verb being the task's own verb ("paid" / "pay") breaks a tie."""
    said = _words(obj)
    have = _words(title)
    if not said or not have:
        return 0.0
    hit = [w for w in said if any(_same(w, h) for h in have)]
    specific = [w for w in hit if w not in {_stem(g) for g in _GENERIC} and len(w) >= 3]
    if len(hit) < len(said) or not specific:
        return 0.0
    bonus = 0.2 if any(_same(_stem(verb.split()[0]), h) for h in have) else 0.0
    return 1.0 + bonus + 0.1 * len(specific) / max(len(have), 1)


async def done_statement(text: str, env: Any) -> router.Match | router.Reply | None:
    """The mark-done match for a plain "I paid the electricity bill" / "the life certificate is renewed" / "sabzi
    mandi ho aayi" when exactly one open task is about it; a question when two are; None for anything else."""
    t = _plain(text)
    if not 6 <= len(t) <= 120 or _NOT_DONE.search(t):
        return None
    m = next((mm for mm in (f.match(t) for f in _DONE_FORMS) if mm is not None), None)
    if m is None:
        return None
    obj, verb = m.group("obj").strip(" ,"), m.group("verb")
    if obj.lower() in {"it", "that", "this", "them", "everything", "all", "all of it"}:
        return None
    mom = getattr(env, "momentum", None)
    if mom is None:
        return None
    try:
        tasks = await mom.tasks(limit=50)
    except Exception:  # noqa: BLE001 - the Planner is down: the sentence goes on as before
        return None
    scored = sorted(
        (
            (_score(obj, verb, str(x.get("title", ""))), x)
            for x in tasks
            if isinstance(x, dict) and x.get("id") is not None
        ),
        key=lambda s: -s[0],
    )
    scored = [s for s in scored if s[0] > 0]
    if not scored:
        return None
    if len(scored) > 1 and scored[1][0] >= scored[0][0] - 0.05:
        names = "; ".join(str(x["title"])[:80] for _s, x in scored[:3])
        return router.Reply(f"Which task is done: {names}? Nothing was changed.", "clarify")
    best = scored[0][1]
    return router.Match(
        "momentum.mark_done",
        {"task_id": best["id"]},
        "mark_done_offer",
        extra={"title": str(best["title"]), "card": True},
    )


# ------------------------------------------------------------------------------------------------ the turn
def _due_words(args: dict[str, Any]) -> str:
    due = args.get("due_date")
    return f" (due {due})" if due else ""


async def handle(
    a: Any, turn_id: UUID, cid: str, text: str, source: str, tts_recent: bool
) -> list[Any] | None:
    """A plain statement of errands: one approval card per task, nothing written. None when the text is not one."""
    now_ = a.clock()
    try:
        items = todo_items(text, now_.date(), now_)
    except Exception:  # noqa: BLE001 - a reading aid: on any error the sentence goes on as before
        items = None
    if not items:
        return None
    events: list[Any] = []
    lines: list[str] = []
    waiting = 0
    quotes = False
    for it in items:
        tool = a.registry.get(it.tool)
        if tool is None:
            return None
        args = tool.spec.args_model.model_validate(it.args)
        evs, result, pending = await a._dispatch(
            turn_id, cid, it.tool, args, tainted=True, actor="router", origin="router"
        )  # tainted: a card first, whatever the tool's own tier (the user stated it, they did not command it)
        events.extend(evs)
        if pending:
            waiting += 1
            if it.tool == "momentum.add_reminder":
                lines.append(router.reminder_words(it.args) or f"a reminder: {it.args.get('title')}")
            else:
                lines.append(f"{it.args.get('title')}{_due_words(it.args)}")
        else:  # refused (kill switch, a paused source): say exactly that
            lines.append(result.summary)
            quotes = True
    if waiting == 0:
        reply = " ".join(lines)
    elif len(items) == 1:
        reply = f"I can put that on your list: {lines[0]}. Nothing is added until you approve it"
        reply += "." if source == "voice" else " on the screen."
    else:
        listed = "; ".join(f"{i}. {x}" for i, x in enumerate(lines, 1))
        reply = f"I can put these on your list: {listed}. Nothing is added until you approve "
        reply += "them." if source == "voice" else "them on the screen."
    return [*events, *a._reply_events(turn_id, cid, reply, tainted=quotes)]
