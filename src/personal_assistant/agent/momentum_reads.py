"""Questions about what Momentum holds, answered by code from one READ: overdue tasks, projects, habits, what was
finished, what the user wrote about themselves, and a question that names one task or reminder.

Live on "Which tasks are overdue?" and "What do I have to return to Kavya?" got "Do you mean your tasks and
plans, your health, or how you're feeling?", projects were guessed from task titles, "what did I finish recently" was
answered from nothing, and habits were not listed. Whole sentences only, no model, nothing written.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Any

from personal_assistant.agent import app_reads
from personal_assistant.agent.router import Match
from personal_assistant.contracts.tools import ToolResult

_F = re.IGNORECASE
_IN = r"(?: (?:in|on|from) (?:my )?(?:momentum|planner))?"
_SPAN = r"(?: (?:recently|lately|so far|today|yesterday|this week|last week|this month))?"
_SHOW = r"(?:what are|what're|show|list|read|tell me|give me)(?: me| out| about)?"


def _c(*sources: str) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(s, _F) for s in sources)


_ASKS: tuple[tuple[str, tuple[re.Pattern[str], ...]], ...] = (
    ("overdue", _c(
        rf"^(?:which|what|how many)(?: of my)? tasks (?:are|is|do i have)(?: overdue| late| past due){_IN}$",
        rf"^(?:what(?:'s| is)|is anything|is there anything|anything|do i have anything) (?:overdue|late|past due){_IN}$",
        rf"^{_SHOW} (?:all )?(?:my |the )?overdue (?:tasks|items|things){_IN}$",
        rf"^(?:my )?overdue tasks{_IN}$",
        rf"^(?:do i have|are there|have i got) (?:any )?overdue tasks{_IN}$",
    )),
    ("projects", _c(
        rf"^(?:which|what) projects (?:am i (?:working on|doing|running)|do i have|have i got|are (?:active|open)){_IN}$",
        rf"^{_SHOW} (?:all )?my (?:active |current )?projects{_IN}$",
        rf"^my (?:active |current )?projects{_IN}$",
    )),
    ("habits", _c(
        rf"^(?:which|what) habits (?:am i (?:building|working on|tracking|keeping)|do i have|have i got|have i set){_IN}$",
        rf"^{_SHOW} (?:all )?my habits{_IN}$",
    )),
    ("done", _c(
        rf"^(?:what|which)(?: tasks| things)? (?:did i|have i) (?:finish(?:ed)?|complete(?:d)?|get done|got done){_SPAN}{_IN}{_SPAN}$",
        rf"^{_SHOW} (?:my |the )?(?:finished|completed|done) tasks{_SPAN}{_IN}$",
    )),
    ("about", _c(
        r"^what (?:have i|did i) (?:written|write|noted|note|told|tell|said|say)(?: down)? about (?:me|myself)"
        r" (?:in|on|to) (?:my )?(?:momentum|planner)$",
        r"^what does (?:momentum|my planner|the planner) know about me$",
    )),
)  # fmt: skip
_DAYS_BACK = {"today": 1, "yesterday": 2, "this week": 7, "last week": 14, "this month": 31}


def match(text: str, today: date, *, voice: bool = False) -> Match | None:
    if not text or len(text) > app_reads.MAX_CHARS:
        return None
    t = app_reads.norm(text)
    for what, patterns in _ASKS:
        if not any(rx.match(t) for rx in patterns):
            continue
        extra: dict[str, Any] = {"today": today.isoformat(), **({"voice": True} if voice else {})}
        if what == "about":
            return Match("momentum.about_me", {}, "mom_about", extra=extra)
        if what == "done":
            extra["span"] = next((w for w in _DAYS_BACK if w in t), "")
        return Match("momentum.records", {"what": what}, f"mom_{what}", extra=extra)
    return None


# ---------------------------------------------------------------- answers
_AREAS = {"identity": "Who you are", "energy": "Your energy", "other": "Other notes"}


def _day(v: Any) -> date | None:
    try:
        return date.fromisoformat(str(v or "")[:10])
    except ValueError:
        return None


def _in_span(done: date, span: str, today: date) -> bool:
    ago = (today - done).days
    if span == "today":
        return ago == 0
    if span == "yesterday":
        return ago == 1
    if span == "this week":
        return 0 <= ago <= today.weekday()
    if span == "last week":
        return today.weekday() < ago <= today.weekday() + 7
    if span == "this month":
        return (done.year, done.month) == (today.year, today.month)
    return True


def render(m: Match, result: ToolResult) -> str:
    if not result.ok:
        return result.summary
    voice = bool(m.extra.get("voice"))
    today = _day(m.extra.get("today")) or date.today()
    clean, listed, words = app_reads.clean, app_reads._listed, app_reads._day_words
    rows = [r for r in result.data if isinstance(r, dict)] if isinstance(result.data, list) else []
    if m.kind == "mom_overdue":
        late = [(d, r) for r in rows if (d := _day(r.get("due_date"))) is not None and d < today]
        if not late:
            return "Nothing is overdue in Momentum."
        items = [f"{clean(r.get('title'))} (due {words(d.isoformat(), today)})" for d, r in late]
        head = "1 task is overdue" if len(late) == 1 else f"{len(late)} tasks are overdue"
        return f"{head}: {listed(items, voice)}."
    if m.kind == "mom_projects":
        if not rows:
            return "Momentum has no active projects."
        items = [clean(r.get("title")) for r in rows]
        return (
            f"You have {app_reads._plural(len(rows), 'active project')} in Momentum: {listed(items, voice)}."
        )
    if m.kind == "mom_habits":
        if not rows:
            return "You have no habits in Momentum. Tell me what to repeat and when, and I'll add it as a repeating reminder."
        items = [
            f"{clean(r.get('title'))} ({clean(r.get('cadence'))}, done {app_reads._n(r.get('done_this_week'))} "
            f"{'time' if r.get('done_this_week') == 1 else 'times'} this week)"
            for r in rows
        ]
        return f"You have {app_reads._plural(len(rows), 'habit')} in Momentum: {listed(items, voice)}."
    if m.kind == "mom_done":
        span = str(m.extra.get("span") or "")
        mine = [(d, r) for r in rows if (d := _day(r.get("completed_on"))) and _in_span(d, span, today)]
        if not mine:
            return f"No task is marked done in Momentum{' ' + span if span else ' in the last month'}."
        items = [f"{clean(r.get('title'))} ({words(d.isoformat(), today)})" for d, r in mine]
        return f"You finished {app_reads._plural(len(mine), 'task')}{' ' + span if span else ' lately'}: {listed(items, voice)}."
    if m.kind == "mom_about":
        lines = [
            f"{_AREAS.get(str(r.get('section')), 'Your ' + clean(r.get('section')))}: {clean(r.get('body'), 160 if voice else 320)}"
            for r in rows
        ]
        if not lines:
            return "You have not written anything about yourself in Momentum yet."
        if voice:
            areas = ", ".join(clean(r.get("section")) for r in rows)
            return f"In Momentum you wrote about: {areas}. Ask me in the chat window to see it."
        return "What you wrote in Momentum:\n" + "\n".join(f"- {x}" for x in lines)
    return result.summary


# ---------------------------------------------------------------- a question that names one task or reminder
_QUESTION = re.compile(r"^(?:what|when|where|which|who|whom|how|do i|did i|have i|am i|is|are|by when)\b", _F)
_MINE = re.compile(r"\b(?:i|my|me|mine)\b", _F)
_STOP = frozenset(
    """a about again all also am an and any anything are as at be been but by can could did do does doing done due else
    for from get give go going got had has have how i in is it its know last let list make many me mine more much must my
    need needs next no not of off on one or our out please remind reminder reminders set should so some something
    supposed task tasks tell than that the their them then there these they thing things this time to today tomorrow
    tonight up us want was we week what when where which who whom why will with would you your yesterday
    long often old best good better feel feeling think""".split()
)


def _stem(w: str) -> str:
    for end in ("ing", "ed", "es", "s"):
        if w.endswith(end) and len(w) - len(end) >= 4:
            return w[: -len(end)]
    return w


def _content(text: str) -> set[str]:
    return {_stem(w) for w in re.findall(r"[^\W\d_]{3,}", text.lower().replace("'s", "")) if w not in _STOP}


def named(text: str, rows: list[dict[str, Any]], today: date) -> str | None:
    """The answer to "what do I have to return to Kavya, and by when?" from the one or two open tasks or reminders that
    hold every telling word of the question (or two of them and a name). None when nothing fits: the usual paths go on."""
    t = " ".join(text.split())
    if len(t) > app_reads.MAX_CHARS or not _QUESTION.match(t) or not _MINE.search(t):
        return None
    asked = _content(t)
    # a capital inside the sentence is a name; "I" and the first word are not
    names = {_stem(w.lower()) for w in re.findall(r"(?<=\s)[A-Z][a-z]{2,}", t)} & asked
    if len(asked) < 2:
        return None
    hits = []
    for r in rows:
        have = _content(str(r.get("title") or ""))
        both = asked & have
        if len(both) >= 2 and (both == asked or both & names):
            hits.append(r)
    if not hits or len(hits) > 3:
        return None
    out = []
    for r in hits:
        when = str(r.get("due_local") or "")
        day = app_reads._day_words(when or r.get("due_date"), today)
        clock = app_reads._clock(when) if when else ""
        kind = "reminder" if when else "task"
        tail = (
            f", {'on ' if day and day[0].isupper() else ''}{day}{' at ' + clock if clock else ''}"
            if day
            else ", with no date"
        )
        if kind == "task" and day:
            tail = ", due " + tail[2:].removeprefix("on ")
        out.append(f'"{app_reads.clean(r.get("title"), 100)}"{tail} ({kind})')
    return "From Momentum: " + "; ".join(out) + "."
