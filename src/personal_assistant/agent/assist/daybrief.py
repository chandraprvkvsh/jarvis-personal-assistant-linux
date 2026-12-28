"""What a day plan ("brief me", "plan my day") adds to the Planner's tasks, blocks and reminders: last night's sleep and
the health reminders from Vitalis, and the user's goals. A few sentences are spoken; the whole list is on screen.

Read-only, no model. Vitalis is read only when it is shared AND the private-details consent holds (`app_records.shared`,
the same rule as the "how did I sleep" answer); otherwise it is not opened at all. A goal about health or a relationship
needs the same consent. Every reply that holds such a detail is tagged with its category, so guests never hear it.
Titles are data: cut at any instruction-like run (`world.spoken_title`), never obeyed.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from personal_assistant.agent import health_gate
from personal_assistant.agent.app_records import OWNER_ONLY, shared
from personal_assistant.agent.assist import dayplan as dp
from personal_assistant.agent.assist import persona
from personal_assistant.agent.assist.changes import day_words
from personal_assistant.agent.assist.world import Reminder, World, _date, _read, _source_on, spoken_title
from personal_assistant.agent.daybook.readback import hm
from personal_assistant.security import content_category
from personal_assistant.security.consent import BOUND, ConsentStore

log = logging.getLogger(__name__)

_ASKS = re.compile(
    r"^(?:(?:can you |could you |please |hey |jarvis )*)"
    r"(?:brief me(?: (?:for|on|about) (?:today|(?:my|the) day))?|(?:give me )?(?:my|a|the) (?:daily |morning |day )?brief|"
    r"(?:daily|morning) brief|brief me and plan my day)(?: (?:for )?today| now| please| jarvis)*$"
)
SHORT_NIGHT_MIN = 6 * 60
SAID_BLOCKS = 3
SHOWN = 6  # goals and reminders listed on screen
_MY_GOAL = re.compile(r"\b(?:my|our) (?:[\w-]+ ){0,3}goals?\b", re.I)
_LEAD_IN = re.compile(r"^(?:my|our) (?:[\w-]+ ){0,3}goals? (?:is|are)(?: to)? |^(?:my|our) goals?: ", re.I)


def asks(text: str) -> bool:
    """ "brief me", "give me my morning brief": a plan of today. "Brief me on Northwind" is not."""
    return bool(_ASKS.match(" ".join(re.sub(r"[^\w' ]+", " ", text[:200].lower()).split())))


@dataclass(frozen=True)
class Goal:
    text: str
    due: date | None = None


@dataclass
class Brief:
    source: str
    day: date
    sleep: str = ""  # "5 h 30 min": last night only
    short_night: bool = False
    goals: list[Goal] = field(default_factory=list)
    health: list[str] = field(default_factory=list)  # health reminders of the day, as shown
    down: list[str] = field(default_factory=list)
    cats: set[str] = field(default_factory=set)
    head: str = ""  # the plan as shown; `said` is its spoken form. The question after it is always said
    said: str = ""
    hello: str = ""
    reminders: list[Reminder] = field(default_factory=list)


async def gather(
    a: Any, turn_id: Any, cid: str, w: World, day: date, source: str, events: list[Any]
) -> Brief:
    b = Brief(source, day)
    b.reminders = sorted((r for r in w.reminders if r.at.date() == day), key=lambda r: r.at)
    await _vitalis(a, w, b)
    await _goals(a, turn_id, cid, w, b, events)
    return b


async def _vitalis(a: Any, w: World, b: Brief) -> None:
    from personal_assistant.adapters.vitalis import _asleep_min

    vit: Any = getattr(a.env, "vitalis", None)
    if vit is None or not shared(a, "vitalis", ("health",)):
        return
    try:
        if b.day == w.today and hasattr(vit, "newest_sleep"):
            row = await vit.newest_sleep(w.today)
            if row is not None and str(row.get("night_of"))[:10] >= (w.today - timedelta(days=1)).isoformat():
                minutes = _asleep_min(*(str(row.get(k) or "")[-5:] for k in ("bed_local", "wake_local")))
                if minutes:
                    b.sleep, b.short_night = hm(minutes), minutes < SHORT_NIGHT_MIN
                    b.cats.add("health")
        if hasattr(vit, "reminders_due"):
            for r in (await vit.reminders_due(48)).get("items", []):
                at = str(r.get("due_local") or "").replace("T", " ")
                if at[:10] != b.day.isoformat():
                    continue
                title = spoken_title(str(r.get("title") or ""), 0)
                if title == "task 0" or health_gate.medicine_wording(title):
                    title = "a medicine or health reminder (open Vitalis to see it)"
                b.health.append(f"{at[11:16]} {title}".strip())
                b.cats.add("health")
    except Exception as exc:  # noqa: BLE001 - Vitalis is down: the plan stands without it, and says so
        log.info("daybrief: vitalis unavailable: %s", type(exc).__name__)
        b.down.append("Vitalis")


async def _goals(a: Any, turn_id: Any, cid: str, w: World, b: Brief, events: list[Any]) -> None:
    try:
        details = ConsentStore(a.conn).details()
        allowed = ConsentStore(a.conn).get_all()
    except Exception:  # noqa: BLE001 - unreadable consent: no goals
        return
    found: list[Goal] = []

    def add(text: str, due: date | None, cat: str | None = None) -> None:
        for c in {cat, content_category.classify(text)} - {None}:
            if c not in details if c in BOUND else not allowed.get(str(c), False):
                return
        said = spoken_title(text, 0)
        if said == "task 0" or said.casefold() in {g.text.casefold() for g in found}:
            return
        b.cats.update({cat or "general", content_category.classify(text) or "general"})
        found.append(Goal(said, due))

    if hasattr(getattr(a.env, "momentum", None), "goals"):
        rows = await _read(a, turn_id, cid, "momentum.goals", {}, events)
        for r in rows if isinstance(rows, list) else []:
            if isinstance(r, dict) and r.get("status") in (None, "active"):
                add(str(r.get("statement") or ""), _date(r.get("target_date")))
    try:
        if _source_on(a, "memory"):
            kept = [
                m for m in await a.memory.list_items_safe() if m.share_with_llm and _MY_GOAL.search(m.text)
            ]
            tags = a.memory.categories([m.id for m in kept])
            for m in kept[:SHOWN]:
                add(_LEAD_IN.sub("", m.text), None, tags.get(m.id, "unclassified"))
    except Exception as exc:  # noqa: BLE001 - optional
        log.info("daybrief: memories unavailable: %s", type(exc).__name__)
    # the nearest date still ahead first, then those with no date, then the ones whose date has passed
    found.sort(key=lambda g: (g.due is None or g.due < w.today, g.due is not None, g.due or date.max))
    b.goals = found


def spoken_plan(b: Brief, when: str, down: str, plan: dp.DayPlan) -> str:
    """The plan in a few sentences. The question that follows it is added whole by `pair`."""
    if plan.blocks:
        items = [f"{x.label} at {dp.clock(x.start)}" for x in plan.blocks[:SAID_BLOCKS]]
        if len(plan.blocks) > SAID_BLOCKS:
            items.append(f"{len(plan.blocks) - SAID_BLOCKS} more")
        line = f"{when.capitalize()}: {persona._join(items)}."
    else:
        line = f"There is no room left {when} for an open task."
    fixed = [f for f in plan.fixed if f.kind != "reminder"]
    around = f"That works around your {dp.clock(fixed[0].start)} {fixed[0].title}." if fixed else ""
    return " ".join(x for x in (b.hello, down.strip(), _night(b, plan.lighter), line, around, _extra(b)) if x)


def _night(b: Brief, lighter: bool) -> str:
    if not b.sleep:
        return ""
    return f"You slept {b.sleep}" + (", so I kept the start light." if b.short_night and lighter else ".")


def _goal(g: Goal, today: date) -> str:
    if g.due is None:
        return g.text
    when = day_words(g.due.isoformat(), today)
    return f"{g.text}, target {when}" + (" (that date has passed)" if g.due < today else "")


def _extra(b: Brief) -> str:
    out = []
    n = len(b.reminders)
    if n:
        r = b.reminders[0]
        one = f"{spoken_title(r.title, 0)} at {dp.clock(r.at)}"
        out.append(f"One reminder: {one}." if n == 1 else f"{n} reminders, the first is {one}.")
    if b.health:
        out.append(f"{len(b.health)} health reminder{'s' if len(b.health) != 1 else ''}.")
    if b.goals:
        out.append(f"Goal to keep in view: {_goal(b.goals[0], b.day)}.")
    if b.down:
        out.append(f"I couldn't reach {' or '.join(b.down)}.")
    return " ".join(out)


def _detail(b: Brief) -> str:
    """The rest, one line each, for the screen. Empty when nothing beyond the Planner's tasks was found."""
    out = []
    if b.sleep:
        out.append(f"Sleep: {b.sleep} last night (from Vitalis)")
    if b.goals or b.sleep or b.health or b.down:
        for r in b.reminders[:SHOWN]:
            out.append(f"Reminder: {dp.clock(r.at)} {spoken_title(r.title, 0)}")
        if len(b.reminders) > SHOWN:
            out.append(f"Reminders: {len(b.reminders) - SHOWN} more")
    out += [f"Health reminder: {h}" for h in b.health[:SHOWN]]
    out += [f"Goal: {_goal(g, b.day)}" for g in b.goals[:SHOWN]]
    if b.down:
        out.append(f"Not checked: {', '.join(b.down)} did not answer")
    return "\n".join(f"- {x}" for x in out)


def pair(b: Brief, text: str, max_words: int) -> tuple[str, str]:
    """(shown, spoken) for a reply `text` that starts with `b.head` when a plan was made. The end of the reply (what one
    yes would do) is in both, whole."""
    if b.head and text.startswith(b.head):
        tail = text[len(b.head) :].strip()
        head, said = persona.tidy(b.head, max_words), b.said
    else:
        tail, head, said = "", persona.tidy(text, max_words), ""
    detail = _detail(b)
    if not said:  # nothing open, or the day is over: what else there is, then that sentence and its question
        extra = " ".join(x for x in (_night(b, False), _extra(b)) if x)
        said = " ".join(x for x in (b.hello, extra, head.removeprefix(b.hello).strip()) if x)
    shown = "\n\n".join(x for x in (head, detail, tail) if x) if detail else f"{head} {tail}".strip()
    return shown, persona.tidy(f"{said} {tail}".strip())


def events(a: Any, turn_id: Any, cid: str, b: Brief, text: str, max_words: int) -> tuple[list[Any], str]:
    """The reply's events, and the words "read it again" repeats. Typed: the whole answer. By voice: the short form is
    said; the whole goes out as an "[assist.plan: ...]" line, which the voice session shows and never speaks."""
    from personal_assistant.contracts.events import TextDelta, TurnDone

    shown, said = pair(b, text, max_words)
    cats = sorted({"general", *b.cats, *({OWNER_ONLY} if b.cats & set(BOUND) else set())})
    evs: list[Any] = a._reply_events(turn_id, cid, shown, tainted=True, cats=cats)
    if b.source != "voice":
        return evs, shown
    done = evs[-1]
    assert isinstance(done, TurnDone)
    line = " ".join(shown.replace("[", "(").replace("]", ")").split())
    return [
        TextDelta(turn_id=turn_id, text=said),
        TextDelta(turn_id=turn_id, text=f"\n[assist.plan: {line}]\n"),
        done,
    ], said
