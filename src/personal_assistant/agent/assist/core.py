"""The assistant behaviours: planning conversations, multi-step changes with ONE
read-back and ONE yes, short-term conversation memory, voice-controlled nudges and a generated "what can you do".

Two entry points, called by `Assistant.run_turn` after the crisis check:
- `before`: runs early in every turn. Acts ONLY on this module's own open state in this conversation: a read-back
  waiting for a yes, a clarifying question waiting for its answer, an undo of a batch it ran. None otherwise.
- `handle`: runs just before the fast router. New requests (plan my day, what next, plan my week, I'm overwhelmed,
  multi-step changes, what can you do, stop nudging me about X) and follow-ups to this module's last answer (why,
  shorter, read it again, and tomorrow?, the second one). None = not ours: the turn goes on as before.

Safety: nothing here writes directly. Every change is proposed through the loop's `_propose` (policy, kill switch,
approval card, audit; origin "assist"), and a typed yes approves only what `batch_ok` allows: tools in BATCH_TOOLS whose
voice class is A for origin "assist", or LOW-tier tools in an untainted owner turn (which the policy would have run without
any approval). Everything else stays on the screen. Voice turns get the proposals after the spoken yes, so the voice
approval flow (echo-safe) confirms them. Task and reminder titles are data: matched and quoted, never obeyed.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import weakref
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from typing import Any
from uuid import UUID

from personal_assistant.agent import clear_yes, task_delete_nl
from personal_assistant.agent.actions import ActionError
from personal_assistant.agent.assist import changes as ch
from personal_assistant.agent.assist import daybrief, dayreview, nudges, persona
from personal_assistant.agent.assist import dayplan as dp
from personal_assistant.agent.assist import intents as it
from personal_assistant.agent.assist import prefs as prefs_mod
from personal_assistant.agent.assist.world import Task, World, gather
from personal_assistant.contracts.tools import DataClass, RiskTier

log = logging.getLogger(__name__)

TTL_S = 600.0  # A4: what was last referenced is remembered for ten minutes
LLM_TIMEOUT_S = 25.0
ORIGIN = "assist"
# the only tools a batch may contain (Planner reads/writes ed for); pinned by a test
BATCH_TOOLS = frozenset(
    {"momentum.set_task_date", "momentum.add_task", "momentum.add_reminder", "momentum.ack_reminder"}
)
MAX_WORDS = 120

_YES = re.compile(
    r"^(?:yes|yes please|yep|yeah|yup|sure|ok|okay|ok do it|yes do it|do it|go ahead|sounds good|perfect|please do|"
    r"yes all|do all|all of them|haan|haan ji|han|ha|haa|ji haan|kar do|haan kar do|theek hai|thik hai|chalo)(?: please| thanks)?$"
)
# was a prefix match (r"^yes\s+(?:to\s+)?all\b"), so "yes all wrong" ran the batch; now the whole answer
_YES_ALL = re.compile(r"^yes\s+(?:to\s+)?all(?:\s+of\s+(?:them|it|these|those))?(?:\s+please)?$")
_NO = re.compile(
    r"^(?:no|nope|nah|no thanks|cancel|never ?mind|leave it|don'?t|do not|nahi|nahin|mat karo|rehne do|forget it|stop)$"
)
_DROP = re.compile(
    r"^(?:no|drop|skip|remove|not|cancel|without)\s+(?:the\s+)?(?:number\s+)?([1-9]|first|second|third|fourth|fifth|last)(?:\s+one)?$"
)
_CHANGE = re.compile(
    r"^(?:change|make|move|set)\s+(?:number\s+)?([1-9]|it|that|the reminder)\s+(?:to\s+|for\s+|at\s+)?(.{1,40})$"
)
_UNDO = re.compile(
    r"^(?:undo|undo (?:that|those|it|this|all|everything)|revert(?: that| it)?|put (?:it|them) back|wapas karo)$"
)
_DISTRESS = re.compile(
    r"\b(?:hopeless|can'?t cope|cannot cope|depress\w*|panic\w*|lonely|worthless|crying|cry|breakdown|break down|"
    r"anxiety|anxious|scared|numb|empty inside|ghabrahat)\b"
)
_PRESSURE = ("should", "must", "need to", "have to", "hurry", "behind", "asap", "urgent")


@dataclass
class Batch:
    items: list[ch.Change]
    ids: list[str | None]  # proposed action ids (None until proposed: voice proposes after the yes)
    tainted: bool
    source: str
    at: float
    done: bool = False
    results: list[str] = field(
        default_factory=list
    )  # per item: succeeded | failed | screen | rejected | already


@dataclass
class Clarify:
    pending: list[ch.Op]
    options: list[Task]
    kept: list[ch.Change]
    notes: list[str]
    header: str
    tasks: list[Task] = field(default_factory=list)


@dataclass
class Session:
    at: float
    kind: str
    text: str = ""
    short: str = ""
    reasons: str = ""
    more: str = ""
    entities: list[Task] = field(default_factory=list)
    ref: Task | None = None
    day: int = 0
    reply_mid: int = 0  # message id of this module's last reply: a follow-up must be the very next message
    batch: Batch | None = None
    clarify: Clarify | None = None
    done_batch: Batch | None = None
    brief: daybrief.Brief | None = None  # a day plan's extra parts, used by the reply that gives the plan
    cats: frozenset[str] = frozenset()  # what that plan was built from: a repeat of it is tagged the same


_STATE: weakref.WeakKeyDictionary[Any, dict[str, Session]] = weakref.WeakKeyDictionary()


def _session(a: Any, cid: str) -> Session | None:
    s = _STATE.get(a, {}).get(cid)
    if s is None or time.monotonic() - s.at > TTL_S:
        return None
    return s


def _put(a: Any, cid: str, s: Session) -> None:
    d = _STATE.setdefault(a, {})
    d[cid] = s
    for old in sorted(d, key=lambda c: d[c].at)[:-32]:  # bounded
        d.pop(old, None)


def _norm(text: str) -> str:
    return " ".join(re.sub(r"[^\w' :]+", " ", text.lower().replace("\u2019", "'")).split())


FEW = 3  # up to this many results are said one by one
_RAN = frozenset({"succeeded", "already"})


def _adjacent(s: Session, umid: int) -> bool:
    return s.reply_mid > 0 and umid == s.reply_mid + 1


def batch_ok(spec: Any, *, tainted: bool) -> bool:
    """May ONE typed yes approve this proposed batch item? Only Planner tools in BATCH_TOOLS; class A for origin
    "assist" (policy.voice_class), or a LOW tool in an untainted owner turn (the policy would have run it directly)."""
    from personal_assistant.agent.policy import VoiceClass, voice_class

    if spec.name not in BATCH_TOOLS or spec.data_class in (
        DataClass.HEALTH,
        DataClass.MENTAL_HEALTH,
        DataClass.DESKTOP,
    ):
        return False
    if voice_class(spec, origin=ORIGIN) is VoiceClass.A:
        return True
    return spec.tier is RiskTier.LOW and not tainted


# ---- replies ------------------------------------------------------------------------------------------------------
def _reply(
    a: Any,
    turn_id: Any,
    cid: str,
    text: str,
    pre: list[Any],
    s: Session | None,
    *,
    max_words: int = MAX_WORDS,
) -> list[Any]:
    from personal_assistant.security.consent import category_for_source

    evs: list[Any] = list(pre)
    if s is not None and s.brief is not None:
        b = s.brief
        s.brief, s.cats = None, frozenset(b.cats)
        out, text = daybrief.events(a, turn_id, cid, b, text, max_words)
        evs += out
    else:
        text = persona.tidy(text, max_words)
        cats = {category_for_source("momentum"), *(s.cats if s is not None else ())}
        evs += a._reply_events(turn_id, cid, text, tainted=True, cats=sorted(cats))
    if s is not None:
        s.at = time.monotonic()
        s.text = s.text or text
        done = evs[-1]
        s.reply_mid = int(getattr(done, "message_id", 0) or 0)
        _put(a, cid, s)
    return evs


def _items_text(items: list[ch.Change]) -> str:
    if len(items) == 1:
        return items[0].say + "."
    return " ".join(f"{i}. {c.say}." for i, c in enumerate(items, 1))


def _ask_yes(n: int) -> str:
    return "Say yes to do it." if n == 1 else f"Say yes to do all {n}, or tell me what to change."


async def _start_batch(
    a: Any,
    turn_id: Any,
    cid: str,
    items: list[ch.Change],
    notes: list[str],
    head: str,
    source: str,
    tainted: bool,
    s: Session,
    *,
    question: str | None = None,
) -> list[Any]:
    """Propose every item (typed) and read them back once. Voice: the read-back only; proposals follow the spoken yes."""
    pre: list[Any] = []
    ids: list[str | None] = []
    keep: list[ch.Change] = []
    refusals: list[str] = []
    for c in items:
        if c.tool not in BATCH_TOOLS:
            continue
        if source == "voice":
            keep.append(c)
            ids.append(None)
            continue
        evs, refusal, dup = await a._propose(turn_id, cid, c.tool, c.args, tainted=True, origin=ORIGIN)
        pre += evs
        if refusal is not None:
            refusals.append(refusal)
            continue
        aid = next((str(e.action.id) for e in evs if getattr(e, "type", "") == "approval_required"), None)
        if aid is None and dup:
            row = a._pending_twin(
                c.tool, a.registry.get(c.tool).spec.args_model.model_validate(c.args).model_dump()
            )
            aid = str(row["id"]) if row is not None else None
        keep.append(c)
        ids.append(aid)
    parts = [head] if head else []
    if refusals and not keep:
        parts.append(f"I can't make changes right now: {refusals[0].rstrip('.')}.")
        parts += notes
        s.batch = None
        return _reply(a, turn_id, cid, " ".join(parts), pre, s)
    if keep:
        parts.append(_items_text(keep) if not question else "")
    parts += notes
    if refusals:
        parts.append(f"{len(refusals)} could not be queued: {refusals[0].rstrip('.')}.")
    if keep:
        parts.append(question or _ask_yes(len(keep)))
        s.batch = Batch(keep, ids, tainted, source, time.monotonic())
    else:
        s.batch = None
    return _reply(a, turn_id, cid, " ".join(p for p in parts if p), pre, s, max_words=160)


async def _run_batch(
    a: Any, turn_id: Any, cid: str, s: Session, b: Batch, only: int | None = None
) -> list[Any]:
    if b.done:
        return _reply(a, turn_id, cid, "That's already done; nothing ran twice.", [], s)
    pre: list[Any] = []
    if (
        b.source == "voice"
    ):  # proposals now, after the user's spoken yes: the voice approval flow confirms each one
        for i, c in enumerate(b.items):
            if b.ids[i] is None:
                evs, refusal, _dup = await a._propose(
                    turn_id, cid, c.tool, c.args, tainted=True, origin=ORIGIN
                )
                pre += evs
                b.ids[i] = next(
                    (str(e.action.id) for e in evs if getattr(e, "type", "") == "approval_required"), None
                )
        b.done = True
        s.done_batch, s.batch = b, None
        n = sum(1 for x in b.ids if x)
        return _reply(
            a,
            turn_id,
            cid,
            f"Okay. {n} waiting; I'll read each one for your confirmation."
            if n
            else "Nothing could be queued.",
            pre,
            s,
        )
    done: list[str] = []
    failed: list[str] = []
    screen: list[str] = []
    picks = range(len(b.items)) if only is None else [only]
    b.results = b.results or ["proposed"] * len(b.items)
    for i in picks:
        c, aid = b.items[i], b.ids[i]
        if aid is None:
            failed.append(f"{c.say} (it was not queued)")
            b.results[i] = "failed"
            continue
        tool = a.registry.get(c.tool)
        try:
            rec = a.store.get(UUID(aid))
        except (ActionError, ValueError, KeyError):
            rec = None
        if rec is None or rec.status != "proposed":
            st = getattr(rec, "status", "gone")
            (done if st == "succeeded" else failed).append(
                c.say if st == "succeeded" else f"{c.say} (it is {st})"
            )
            b.results[i] = "already" if st == "succeeded" else "failed"
            continue
        if tool is None or not batch_ok(tool.spec, tainted=b.tainted):
            screen.append(c.say)
            b.results[i] = "screen"
            continue
        try:
            rec = await a.env.approvals.approve(UUID(aid), via="assist_batch")
        except ActionError as exc:
            failed.append(f"{c.say} ({exc})")
            b.results[i] = "failed"
            continue
        if rec.status == "succeeded":
            summ = rec.result.summary if rec.result is not None else ""
            proposal = "proposal" in summ.lower() and c.tool == "momentum.set_task_date"
            done.append(c.say + (" (the Planner asks you to accept it)" if proposal else ""))
            b.results[i] = "succeeded"
            if c.task_id is not None:
                s.ref = next((t for t in s.entities if t.id == c.task_id), s.ref)
        else:
            why = rec.result.summary if rec.result is not None else rec.status
            failed.append(f"{c.say} ({why.rstrip('.')})")
            b.results[i] = "failed"
    if only is None or all(r != "proposed" for r in b.results):
        b.done = True
        s.done_batch, s.batch = b, None
    parts = []
    if done:
        parts.append(f"Done: {_brief(done)}.")
    if failed:
        parts.append("Didn't go through: " + "; ".join(failed) + ". Nothing else was changed for those.")
    if screen:
        parts.append(
            f"{len(screen)} need{'s' if len(screen) == 1 else ''} your approval on the screen: "
            + "; ".join(screen)
            + "."
        )
    if done:
        parts.append(
            "Say undo if that was wrong." + (" Say which ones for the list." if len(done) > FEW else "")
        )
    return _reply(a, turn_id, cid, " ".join(parts) or "Nothing was waiting.", pre, s, max_words=160)


def _brief(done: list[str]) -> str:
    """A few results are named; more are counted ("all 10 changes"), and "which ones" lists them."""
    return "; ".join(done) if len(done) <= FEW else f"{len(done)} changes made"


async def _reject(a: Any, b: Batch, idx: list[int]) -> int:
    n = 0
    for i in idx:
        aid = b.ids[i]
        if aid is None:
            n += 1
            continue
        try:
            await a.env.approvals.reject(UUID(aid))
            n += 1
        except ActionError:
            continue
    return n


async def _undo(a: Any, turn_id: Any, cid: str, s: Session, source: str, tainted: bool) -> list[Any]:
    b = s.done_batch
    assert b is not None
    back: list[ch.Change] = []
    cannot: list[str] = []
    today = a.clock().date()
    for c, r in zip(b.items, b.results or ["proposed"] * len(b.items), strict=False):
        if r not in {"succeeded", "already"}:
            continue
        if c.tool == "momentum.set_task_date" and c.task_id is not None:
            if c.old_due and date.fromisoformat(c.old_due) >= today:
                back.append(ch.Change("momentum.set_task_date", {"task_id": c.task_id, "due_date": c.old_due},
                                      f"Move it back to {ch.day_words(c.old_due, today)} ({c.say.removeprefix('Move ')})",
                                      c.task_id, c.args.get("due_date")))  # fmt: skip
            else:
                cannot.append(f"{c.say}: reject the proposal in the Planner")
        elif c.tool == "momentum.add_reminder":
            cannot.append(f"{c.say}: remove it on the Planner's Reminders page")
        elif c.tool == "momentum.add_task":
            cannot.append(f"{c.say}: delete it in the Planner")
        else:
            cannot.append(f"{c.say}: that can't be undone")
    pending = [i for i, r in enumerate(b.results or []) if r in {"screen", "proposed"}]
    withdrawn = await _reject(a, b, pending) if pending else 0
    s.done_batch = None
    notes = []
    if withdrawn:
        notes.append(f"I withdrew {withdrawn} that {'was' if withdrawn == 1 else 'were'} still waiting.")
    if cannot:
        notes.append("I can't undo these from here: " + "; ".join(cannot) + ".")
    if back:
        return await _start_batch(a, turn_id, cid, back, notes, "To undo:", source, tainted, s)
    return _reply(a, turn_id, cid, " ".join(notes) or "There was nothing left to undo.", [], s)


def _parse_edit(text: str, today: date) -> tuple[str | None, str | None]:
    """'friday' -> (date, None); '6pm' / 'at 6' -> (None, '18:00'); 'thursday at 5' -> both."""
    t = text.strip().lower()
    t = re.sub(r"^(?:it|that)\s+", "", t)
    clock = None
    m = re.search(r"(?:^|\s)(?:at\s+)?(\d{1,2}(?::\d{2})?\s*(?:am|pm)?)$", t)
    if m and (re.search(r"am|pm|:", m.group(1)) or "at" in t or t.strip().isdigit()):
        clock = rt_clock(m.group(1))
        t = t[: m.start()].strip()
    day = ch._day(t, today) if t else None
    return day, clock


def rt_clock(s: str) -> str | None:
    from personal_assistant.agent import router

    return router.parse_clock("at " + s.strip())


async def _edit(
    a: Any, turn_id: Any, cid: str, s: Session, b: Batch, idx: int, phrase: str, source: str, tainted: bool
) -> list[Any] | None:
    today = a.clock().date()
    day, clock = _parse_edit(phrase, today)
    if day is None and clock is None:
        return None
    c = b.items[idx]
    if c.tool == "momentum.set_task_date" and day:
        new = replace(
            c,
            args={**c.args, "due_date": day},
            say=re.sub(r" to .*$", f" to {ch.day_words(day, today)}", c.say),
        )
    elif c.tool == "momentum.add_reminder":
        old_day, old_clock = str(c.args["when"]).split("T")
        nd, nc = day or old_day, clock or old_clock
        title = str(c.args["title"])
        new = replace(
            c,
            args={**c.args, "when": f"{nd}T{nc}"},
            say=f"Remind you {ch.day_words(nd, today)} at {ch.time_words(nc)}: {title}",
        )
    elif c.tool == "momentum.add_task" and day:
        new = replace(
            c,
            args={**c.args, "due_date": day},
            say=f"Add a task: {c.args['title']}, due {ch.day_words(day, today)}",
        )
    else:
        return None
    await _reject(a, b, [idx])
    items = list(b.items)
    items[idx] = new
    keep_ids = list(b.ids)
    others = [i for i in range(len(items)) if i != idx]
    # re-propose only the edited one; the others keep their cards
    s.batch = None
    pre: list[Any] = []
    nid: str | None = None
    if source != "voice":
        evs, refusal, _dup = await a._propose(turn_id, cid, new.tool, new.args, tainted=True, origin=ORIGIN)
        pre += evs
        if refusal is not None:
            return _reply(a, turn_id, cid, refusal, pre, s)
        nid = next((str(e.action.id) for e in evs if getattr(e, "type", "") == "approval_required"), None)
    keep_ids[idx] = nid
    s.batch = Batch(items, keep_ids, b.tainted or tainted, source, time.monotonic())
    del others
    return _reply(
        a, turn_id, cid, f"Changed. {_items_text(items)} {_ask_yes(len(items))}", pre, s, max_words=160
    )


# "did you move both?" right after a batch of moves is answered from the action records
# themselves, naming each task: an approval clicked on the screen leaves this module's batch untouched, and the model's
# answer ("both moves are waiting") named nothing. Anchored, bounded, linear.
_MOVE_Q = re.compile(
    r"^(?:so |and |ok |okay )?(?:did|have|has|were|are|is) (?:you |they |it |those |these |both |the (?:tasks? |moves? ))?"
    r"(?:\w{1,12} ){0,2}?(?:move|moved|reschedul\w{0,4}|push(?:ed)?|shift(?:ed)?)\b[\w ']{0,30}$"
)


def _move_status(a: Any, turn_id: Any, cid: str, s: Session, b: Batch) -> list[Any]:
    today = a.clock().date()
    lines = []
    for c, aid in zip(b.items, b.ids, strict=False):
        if c.tool != "momentum.set_task_date":
            continue
        title = next((t.title for t in s.entities if t.id == c.task_id), None)
        if title is None:
            m = re.match(r"^(?:move|push|shift) (.+?) to .+$", c.say, re.I)
            title = m.group(1) if m else c.say
        day = ch.day_words(str(c.args.get("due_date") or ""), today)
        row = (
            a.conn.execute(
                "SELECT status, result_json FROM actions WHERE id=? AND conversation_id=?", (aid, cid)
            ).fetchone()
            if aid
            else None
        )
        status = str(row[0]) if row is not None else "proposed"
        try:
            summ = str(json.loads(row[1] or "{}").get("summary") or "") if row is not None else ""
        except (ValueError, TypeError, AttributeError):
            summ = ""
        if status == "succeeded" and "proposal" in summ.lower():
            lines.append(f"{title}: sent to the Planner as a proposal for {day}; accept it there to move it")
        elif status == "succeeded":
            lines.append(f"{title}: moved to {day}")
        elif status in {"proposed", "approved", "executing"}:
            lines.append(f"{title}: not moved yet, still waiting for your approval")
        elif status in {"rejected", "expired", "withdrawn"}:
            lines.append(f"{title}: not moved, that change was declined")
        else:
            lines.append(f"{title}: not moved, it didn't go through")
    return _reply(a, turn_id, cid, ". ".join(lines) + ".", [], s, max_words=160)


def _index(word: str, n: int) -> int | None:
    k = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "last": n}.get(word)
    k = k if k is not None else (int(word) if word.isdigit() else None)
    return k - 1 if k is not None and 1 <= k <= n else None


async def before(
    a: Any, turn_id: Any, cid: str, text: str, source: str, umid: int, tts_recent: bool
) -> list[Any] | None:
    """Answers to this module's own open questions (yes / no / edit / clarify / undo). None = not ours."""
    if getattr(a, "assist_off", False):  # evals of the advice layer alone switch this module off
        return None
    s = _session(a, cid)
    if s is None:
        return None
    t = _norm(text)
    if s.done_batch is not None and _UNDO.match(t) and _adjacent(s, umid):  # only right after the batch ran
        return await _undo(a, turn_id, cid, s, source, tts_recent)
    if s.done_batch is not None and _adjacent(s, umid) and task_delete_nl.wants_list(text):
        ran = [
            c.say for c, r in zip(s.done_batch.items, s.done_batch.results or [], strict=False) if r in _RAN
        ]
        if ran:
            return _reply(a, turn_id, cid, "Done: " + "; ".join(ran) + ".", [], s, max_words=400)
    if s.clarify is not None and _adjacent(s, umid):
        return await _answer_clarify(a, turn_id, cid, s, t, text, source, tts_recent)
    mb = s.batch or s.done_batch
    if mb is not None and _MOVE_Q.match(t) and _adjacent(s, umid):
        if any(c.tool == "momentum.set_task_date" for c in mb.items):
            return _move_status(a, turn_id, cid, s, mb)
    b = s.batch
    if b is None or not _adjacent(s, umid):
        return None
    if clear_yes.is_question(text):
        return None  # "yes?" / "ok?" is a question, never the yes to this read-back (the batch stays pending)
    if _YES.match(t) or _YES_ALL.match(t):
        if source == "voice" and b.source != "voice":
            return (
                None  # a typed read-back is approved by typing (or on the screen); the voice flow has its own
            )
        return await _run_batch(a, turn_id, cid, s, b)
    m = re.match(r"^(?:yes|haan|ok|okay)\s+(?:to\s+|only\s+|just\s+)?(?:number\s+)?([1-9])$", t)
    if m and source != "voice":
        k = _index(m.group(1), len(b.items))
        if k is None:
            return _reply(
                a, turn_id, cid, f"There is no number {m.group(1)}. {_ask_yes(len(b.items))}", [], s
            )
        return await _run_batch(a, turn_id, cid, s, b, only=k)
    if _NO.match(t):
        n = await _reject(a, b, list(range(len(b.items))))
        s.batch = None
        return _reply(a, turn_id, cid, "Okay, I left everything as it was." if n else "Okay.", [], s)
    m = _DROP.match(t)
    if m:
        k = _index(m.group(1), len(b.items))
        if k is None:
            return _reply(a, turn_id, cid, f"There is no number {m.group(1)}.", [], s)
        await _reject(a, b, [k])
        items = [c for i, c in enumerate(b.items) if i != k]
        ids = [x for i, x in enumerate(b.ids) if i != k]
        dropped = b.items[k].say
        if not items:
            s.batch = None
            return _reply(a, turn_id, cid, f"Dropped: {dropped}. Nothing else is waiting.", [], s)
        s.batch = replace(b, items=items, ids=ids, at=time.monotonic())
        return _reply(
            a,
            turn_id,
            cid,
            f"Dropped: {dropped}. Now: {_items_text(items)} {_ask_yes(len(items))}",
            [],
            s,
            max_words=160,
        )
    m = _CHANGE.match(t) or re.match(
        r"^(?:make it|change it to|make that|actually|no make it|no)\s+(.{1,40})$", t
    )
    if m:
        if m.re is _CHANGE:
            which, phrase = m.group(1), m.group(2)
            k = _index(which, len(b.items)) if which[0].isdigit() else None
        else:
            which, phrase, k = "it", m.group(1), None
        if k is None:  # "make it 6pm": the only reminder, else the only item
            rem = [i for i, c in enumerate(b.items) if c.tool == "momentum.add_reminder"]
            k = rem[0] if len(rem) == 1 else (0 if len(b.items) == 1 else None)
        if k is not None:
            out = await _edit(a, turn_id, cid, s, b, k, phrase, source, tts_recent)
            if out is not None:
                return out
        return _reply(
            a,
            turn_id,
            cid,
            f"Which one should change? Say for example 'change 2 to Friday'. {_ask_yes(len(b.items))}",
            [],
            s,
        )
    return None  # anything else: the turn goes on; the batch stays until it expires or the user answers


async def _answer_clarify(
    a: Any, turn_id: Any, cid: str, s: Session, t: str, raw: str, source: str, tainted: bool
) -> list[Any] | None:
    c = s.clarify
    assert c is not None
    k = it.pick_number(t)
    pick: Task | None = c.options[k - 1] if 1 <= k <= len(c.options) else None
    if pick is None:
        from personal_assistant.agent import fuzzy

        q = re.sub(r"\b(?:the|one|wala|waala|wali|vala|that|please)\b", " ", t).strip()
        scored = sorted(((fuzzy.score(q, o.title), o) for o in c.options), key=lambda x: -x[0])
        if scored and scored[0][0] >= 0.5 and (len(scored) == 1 or scored[1][0] < scored[0][0]):
            pick = scored[0][1]
    s.clarify = None
    if pick is None:
        if len(t.split()) > 6:
            return None  # a new request, not an answer: the turn goes on
        rest = c.kept
        notes = [*c.notes, "Okay, I'll leave that one."]
        if not rest:
            return _reply(a, turn_id, cid, " ".join(notes), [], s)
        return await _start_batch(a, turn_id, cid, rest, notes, c.header, source, tainted, s)
    first = c.pending[0].model_copy(update={"task": "it"})
    w = World(now=a.clock(), tasks=c.tasks or [pick])
    res = ch.resolve([first, *c.pending[1:]], w, ref=pick)
    s.ref = pick
    items = [*c.kept, *res.changes]
    notes = [*c.notes, *res.notes]
    if not items:
        return _reply(a, turn_id, cid, " ".join(notes) or "Nothing to change.", [], s)
    return await _start_batch(a, turn_id, cid, items, notes, c.header, source, tainted, s)


# ---- new requests --------------------------------------------------------------------------------------------------------
async def handle(
    a: Any, turn_id: Any, cid: str, text: str, source: str, umid: int, tts_recent: bool
) -> list[Any] | None:
    if getattr(a, "assist_off", False):
        return None
    s = _session(a, cid)
    follow = s is not None and _adjacent(s, umid)
    intent = it.detect(text, followups=follow)
    planner = planner_on(a)
    if intent is None and daybrief.asks(text):
        intent = it.Intent("plan_day", 0)
    if intent is None and reviews_day(a, text):
        return await _day_review(a, turn_id, cid, source)
    if intent is None and planner and changes_gate(text, s, a.clock().date()):
        return await _changes(a, turn_id, cid, text, source, tts_recent, s)
    if intent is None:
        return None
    if intent.kind == "followup":
        assert s is not None
        return await _followup(a, turn_id, cid, s, intent, source, tts_recent)
    if intent.kind == "capabilities":
        from personal_assistant.agent import websearch
        from personal_assistant.contracts.events import TextDelta

        ns = Session(time.monotonic(), "capabilities")
        full, said = persona.command_help(a.registry, planner=planner, web=websearch.enabled(a.conn))
        ns.short, ns.text = said, said if source == "voice" else full
        evs = _reply(a, turn_id, cid, full, [], ns, max_words=0)
        a._open_help.add(turn_id)  # fixed words: said with guests present too
        if source != "voice":
            return evs
        line = " ".join(full.replace("[", "(").replace("]", ")").split())
        return [
            TextDelta(turn_id=turn_id, text=said),
            TextDelta(turn_id=turn_id, text=f"\n[assist.help: {line}]\n"),  # shown, never spoken
            evs[-1],
        ]
    if intent.kind in {"nudge_off", "nudge_on"}:
        msg = nudges.set_topic(a.conn, intent.topic, on=intent.kind == "nudge_on", now=int(time.time()))
        return _reply(a, turn_id, cid, msg, [], Session(time.monotonic(), intent.kind))
    if intent.kind in {"plan_day", "next", "week", "overwhelm"} and not planner:
        return None  # no Planner to plan with: the model answers as before
    if intent.kind == "overwhelm" and _DISTRESS.search(_norm(text)):
        return None  # more than workload: the advice / wellbeing path (crisis was already checked first)
    p = await prefs_mod.load(a)
    events: list[Any] = []
    now = a.clock()
    w = await gather(a, turn_id, cid, now, events, week=intent.kind == "week")
    if "Planner" in w.down:
        return None  # Planner unreachable: the advice path names the outage first, as before
    if intent.kind == "plan_day":
        return await _plan_day(a, turn_id, cid, w, p, intent.day, events, source, tts_recent)
    if intent.kind == "next":
        return _next(a, turn_id, cid, w, p, events, intent.n)
    if intent.kind == "week":
        return await _week(a, turn_id, cid, w, p, events, source, tts_recent)
    if intent.kind == "overwhelm":
        return await _overwhelm(a, turn_id, cid, w, p, events, source, tts_recent)
    return None


def reviews_day(a: Any, text: str) -> bool:
    return dayreview.asks(text) and not getattr(a, "assist_off", False) and planner_on(a)


async def _day_review(a: Any, turn_id: Any, cid: str, source: str) -> list[Any] | None:
    pre: list[Any] = []
    w = await gather(a, turn_id, cid, a.clock(), pre)
    if "Planner" in w.down:
        return None  # as for a plan: the path that names the outage answers
    evs, said, cats = await dayreview.reply(a, turn_id, cid, w, source)
    s = Session(time.monotonic(), "day_review", text=said, cats=cats)
    s.reply_mid = int(getattr(evs[-1], "message_id", 0) or 0)
    _put(a, cid, s)
    return pre + evs


def planner_on(a: Any) -> bool:
    """The Planner is configured and its source is enabled: without it there is nothing to plan with."""
    if getattr(a.env, "momentum", None) is None:
        return False
    try:
        pol = a.settings.get_sync().sources.get("momentum")
    except Exception:  # noqa: BLE001
        return False
    return pol is None or bool(pol.enabled)


def changes_gate(text: str, s: Session | None, today: date) -> bool:
    if ch.looks_like_change(text, today):
        ops = ch.parse_rules(text, today).ops
        if (
            ops
            and (s is None or s.ref is None)
            and all(o.op == "move_task" and (o.task or "").lower() in ch.PRONOUNS for o in ops)
        ):
            return False  # "move it to friday" with nothing to point at: the existing path asks which task
        return True
    t = _norm(text)
    return (
        s is not None
        and s.ref is not None
        and bool(re.match(r"^(?:push|move|shift|postpone|defer)\s+(?:it|that)\b", t))
    )


def _down_line(w: World) -> str:
    return f"I couldn't reach the {', '.join(w.down)}, so this may be missing things. " if w.down else ""


async def _plan_day(
    a: Any,
    turn_id: Any,
    cid: str,
    w: World,
    p: Any,
    day_off: int,
    events: list[Any],
    source: str,
    tainted: bool,
) -> list[Any]:
    day = w.today + timedelta(days=day_off)
    b = await daybrief.gather(a, turn_id, cid, w, day, source, events)
    w.energy_low = w.energy_low or b.short_night
    plan = dp.plan_day(w, p, day)
    s = Session(time.monotonic(), "plan_day", day=day_off, brief=b)
    when = "today" if day_off == 0 else "tomorrow"
    hello = persona.greeting(p.first_name, w.now) + " " if day_off == 0 else ""
    b.hello = hello.strip()
    if not w.tasks:
        msg = f"{hello}{_down_line(w)}Your Planner has nothing open for {when}. Enjoy the space, or tell me what to add."
        return _reply(a, turn_id, cid, msg, events, s)
    if plan.note == "late":
        if not plan.defer:
            return _reply(
                a,
                turn_id,
                cid,
                f"{hello}The workday is about done and nothing due today is left open. Rest well.",
                events,
                s,
            )
        to = dp.next_workdays(w.today, 1)[0]
        moves = [ch.Change("momentum.set_task_date", {"task_id": t.id, "due_date": to.isoformat()},
                           f"Move {t.title} to {ch.day_words(to.isoformat(), w.today)}", t.id,
                           t.due.isoformat() if t.due else None) for t in plan.defer[:5]]  # fmt: skip
        s.entities = plan.defer[:5]
        s.reasons = (
            "Your work hours end at "
            + dp.clock(dp._at(day, p.work_end, w.now.tzinfo))
            + ", so I didn't plan more today."
        )
        head = f"{hello}The workday is about done. Still open and due: {', '.join(t.title for t in plan.defer[:5])}. Want me to move them?"
        return events + (
            await _start_batch(
                a, turn_id, cid, moves, [], head, source, tainted, s, question=_ask_yes(len(moves))
            )
        )
    lines = []
    for x in plan.blocks:
        lines.append(f"{dp.clock(x.start)} {'deep work on ' if x.deep else ''}{x.label} ({x.minutes} min)")
    fixed = [f"your {dp.clock(f.start)} {f.title}" for f in plan.fixed[:2]]
    if lines:
        opening = f"Here's a realistic plan for {when}: " + "; ".join(lines) + "."
    else:  # a plan with no blocks was read out as "Here's a realistic plan for today: ."
        opening = f"There is no room left {when} for an open task."
    parts = [f"{hello}{_down_line(w)}{opening}"]
    if fixed:
        parts.append("It works around " + " and ".join(fixed) + ".")
    if plan.lighter:
        parts.append("I kept the start lighter.")
    if plan.dropped:
        d = plan.dropped[:2]
        more = len(plan.dropped) - len(d)
        parts.append(
            "I left out "
            + "; ".join(f"{t.title} because {r}" for t, r in d)
            + (f", and {more} more" if more else "")
            + "."
        )
    s.entities = [x.task for x in plan.blocks if x.task is not None]
    s.ref = s.entities[0] if s.entities else None
    s.reasons = " ".join(
        f"{x.label} is {'first' if i == 0 else 'in'} because {dp.why(x.task, w.today)}."
        for i, x in enumerate(plan.blocks[:3])
        if x.task
    )
    if plan.dropped:
        s.reasons += f" I left room for breaks, so not everything fits before {p.work_end}."
    first = plan.blocks[0] if plan.blocks else None
    s.short = (
        f"{len(plan.blocks)} blocks, starting with {first.label} at {dp.clock(first.start)}."
        if first
        else "Nothing fits today."
    )
    s.more = "; ".join(f"{t.title} ({r})" for t, r in plan.dropped) if plan.dropped else ""
    b.head = " ".join(x for x in parts if x)
    b.said = daybrief.spoken_plan(b, when, _down_line(w), plan)
    items: list[ch.Change] = []
    for x in plan.blocks[:4]:
        if x.start > w.now + timedelta(minutes=5):
            items.append(ch.Change("momentum.add_reminder",
                                   {"title": f"Start: {x.label}"[:200], "when": x.start.strftime("%Y-%m-%dT%H:%M")},
                                   f"Remind you at {dp.clock(x.start)} to start {x.label}"))  # fmt: skip
    nxt = dp.next_workdays(day, 1)[0]
    for t in plan.defer[:3]:
        items.append(ch.Change("momentum.set_task_date", {"task_id": t.id, "due_date": nxt.isoformat()},
                               f"Move {t.title} to {ch.day_words(nxt.isoformat(), w.today)}", t.id,
                               t.due.isoformat() if t.due else None))  # fmt: skip
    if not items:
        parts.append("Shall we start?" if day_off == 0 and lines else "")
        return _reply(a, turn_id, cid, " ".join(x for x in parts if x), events, s, max_words=140)
    q = "Want me to set a reminder at the start of each block"
    moves = [c for c in items if c.tool == "momentum.set_task_date"]
    if moves:
        q += f" and move {', '.join(c.say.removeprefix('Move ').rsplit(' to ', 1)[0] for c in moves)} to {ch.day_words(nxt.isoformat(), w.today)}"
    if not any(c.tool == "momentum.add_reminder" for c in items):
        q = f"Want me to move {', '.join(c.say.removeprefix('Move ').rsplit(' to ', 1)[0] for c in moves)} to {ch.day_words(nxt.isoformat(), w.today)}"
    q += "? One yes does it all."
    head = " ".join(x for x in parts if x)
    return events + await _start_batch(a, turn_id, cid, items, [], head, source, tainted, s, question=q)


def _next(a: Any, turn_id: Any, cid: str, w: World, p: Any, events: list[Any], minutes: int = 0) -> list[Any]:
    n = dp.next_action(w, p, minutes)
    s = Session(time.monotonic(), "next")
    if n.task is None:
        if n.before is not None:
            msg = f"{n.before.title} starts at {dp.clock(n.before.start)}, in {n.minutes_free} minutes. Take a short break and get ready for it."
        else:
            msg = f"{_down_line(w)}Nothing is open in your Planner. A good moment to rest, or tell me what's on your mind."
        return _reply(a, turn_id, cid, msg, events, s)
    t = n.task
    est = f" (about {dp.duration(t)} minutes)"
    if n.before is not None:
        msg = f"You have {n.before.title} at {dp.clock(n.before.start)}, so do {t.title}{est} before it: {n.reason}."
    else:
        msg = f"Next: {t.title}{est}, because {n.reason}."
        if minutes and dp.duration(t) > minutes:
            msg = f"Nothing open fits in {minutes} minutes. Make a start on {t.title}: {n.reason}."
    s.entities, s.ref = [t], t
    s.reasons = f"I picked {t.title} because {n.reason}." + (
        f" Then comes {dp.ranked(w)[1].title}." if len(dp.ranked(w)) > 1 else ""
    )
    s.short = f"{t.title}."
    rest = [x for x in dp.ranked(w) if x.id != t.id][:3]
    s.more = ("After that: " + ", ".join(x.title for x in rest) + ".") if rest else ""
    s.entities = [t, *rest]
    return _reply(a, turn_id, cid, msg, events, s)


async def _week(
    a: Any, turn_id: Any, cid: str, w: World, p: Any, events: list[Any], source: str, tainted: bool
) -> list[Any]:
    wp = dp.week_plan(w)
    s = Session(time.monotonic(), "week")
    parts = [_down_line(w).strip()] if w.down else []
    if wp.done is not None:
        parts.append(f"This week you've finished {wp.done} task{'s' if wp.done != 1 else ''} so far.")
    if wp.by_day:
        coming = "; ".join(
            f"{d.strftime('%A')}: {', '.join(t.title for t in ts[:2])}" for d, ts in wp.by_day[:4]
        )
        parts.append(f"Coming up: {coming}.")
    if wp.focus:
        parts.append("Your top three: " + ", ".join(t.title for t in wp.focus) + ".")
    if wp.deep_left:
        parts.append(
            f"{wp.deep_left} deep-work block{'s' if wp.deep_left != 1 else ''} to go for your weekly target."
        )
    if not w.tasks:
        parts.append("Nothing is open in your Planner for the week.")
    s.entities = list(wp.focus)
    s.ref = wp.focus[0] if wp.focus else None
    s.reasons = " ".join(f"{t.title}: {dp.why(t, w.today)}." for t in wp.focus)
    s.short = ("Top three: " + ", ".join(t.title for t in wp.focus) + ".") if wp.focus else "A quiet week."
    if not wp.spread:
        return _reply(a, turn_id, cid, " ".join(parts), events, s, max_words=140)
    moves = [ch.Change("momentum.set_task_date", {"task_id": t.id, "due_date": d.isoformat()},
                       f"Move {t.title} to {ch.day_words(d.isoformat(), w.today)}", t.id,
                       t.due.isoformat() if t.due else None) for t, d in wp.spread[:6]]  # fmt: skip
    parts.append(f"{len(wp.overdue)} overdue. I can spread them over the lighter days:")
    return events + await _start_batch(a, turn_id, cid, moves, [], " ".join(parts), source, tainted, s)


async def _overwhelm(
    a: Any, turn_id: Any, cid: str, w: World, p: Any, events: list[Any], source: str, tainted: bool
) -> list[Any]:
    sh = dp.shrink(w)
    s = Session(time.monotonic(), "overwhelm")
    if not sh.keep:
        msg = "That sounds like a lot. Your Planner has nothing open right now, so let's keep today light. Want to tell me what's weighing on you?"
        return _reply(a, turn_id, cid, msg, events, s)
    names = [t.title for t in sh.keep]
    three = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]
    head = f"That's a lot to hold. Let's make today small: just {three}."
    s.entities, s.ref = list(sh.keep), sh.keep[0]
    s.reasons = " ".join(f"{t.title}: {dp.why(t, w.today)}." for t in sh.keep)
    s.short = f"Just three today: {three}."
    if not sh.moves:
        return _reply(
            a,
            turn_id,
            cid,
            head + " Everything else can wait. Start with whichever feels easiest.",
            events,
            s,
        )
    moves = [ch.Change("momentum.set_task_date", {"task_id": t.id, "due_date": d.isoformat()},
                       f"Move {t.title} to {ch.day_words(d.isoformat(), w.today)}", t.id,
                       t.due.isoformat() if t.due else None) for t, d in sh.moves[:8]]  # fmt: skip
    s.more = "I'd move: " + "; ".join(c.say.removeprefix("Move ") for c in moves) + "."
    q = f"I can move the other {len(moves)} off today's list, spread over the next few days. Want me to? Your call."
    return events + await _start_batch(a, turn_id, cid, moves, [], head, source, tainted, s, question=q)


async def _changes(
    a: Any, turn_id: Any, cid: str, text: str, source: str, tainted: bool, s: Session | None
) -> list[Any] | None:
    now = a.clock()
    rules = ch.parse_rules(text, now.date(), now)
    rules_first = getattr(a, "assist_rules_first", True)  # evals switch it off to measure the model alone
    ops: ch.Ops | None = (
        rules if rules.complete and rules_first else None
    )  # every clause understood: no model call
    if ops is None and a.llm is not None:
        async with a._lock:
            try:
                ops = await asyncio.wait_for(ch.parse_llm(a.llm, text, now), LLM_TIMEOUT_S)
            except TimeoutError:
                ops = None
    if (ops is None or not ops.ops) and rules.ops:
        ops = rules
    if ops is None or (not ops.ops and not ops.question):
        return None
    events: list[Any] = []
    p = await prefs_mod.load(a)
    w = await gather(a, turn_id, cid, now, events)
    ns = Session(
        time.monotonic(), "changes", entities=list(s.entities) if s else [], ref=s.ref if s else None
    )
    if not ops.ops:
        return _reply(a, turn_id, cid, ops.question or "What would you like to change?", events, ns)
    ops_l = [_ordinal(o, ns) for o in ops.ops]
    res = ch.resolve(ops_l, w, ref=ns.ref, default_time=_default_time(p))
    if res.question:
        ns.clarify = Clarify(res.pending, res.options, res.changes, res.notes, "", tasks=list(w.tasks))
        ns.entities = list(res.options)
        return _reply(a, turn_id, cid, res.question, events, ns)
    if not res.changes:
        return _reply(
            a, turn_id, cid, " ".join(res.notes) or "I couldn't find anything to change.", events, ns
        )
    ns.entities = [t for t in (w.task(c.task_id) for c in res.changes if c.task_id) if t] or ns.entities
    ns.ref = ns.entities[-1] if ns.entities else ns.ref
    head = "Here's what I'll do:" if len(res.changes) > 1 else ""
    return events + await _start_batch(a, turn_id, cid, res.changes, res.notes, head, source, tainted, ns)


def _ordinal(o: ch.Op, s: Session) -> ch.Op:
    """'move the second one to friday': the second thing in my last list."""
    if o.task:
        k = it.pick_number(_norm(o.task).removesuffix(" one").removeprefix("the ").strip())
        if not k:
            k = it.pick_number(_norm(o.task))
        if k and 1 <= k <= len(s.entities):
            s.ref = s.entities[k - 1]
            return o.model_copy(update={"task": "it"})
    return o


def _default_time(p: Any) -> str:
    h, m = p.work_start.split(":")
    return f"{min(23, int(h) + 1):02d}:{m}"  # an hour into the workday


async def _followup(
    a: Any, turn_id: Any, cid: str, s: Session, intent: it.Intent, source: str, tainted: bool
) -> list[Any] | None:
    topic = intent.topic
    if topic == "why":
        return _reply(
            a,
            turn_id,
            cid,
            s.reasons or "That's all the reasoning I had: it came out on top of your list.",
            [],
            s,
        )
    if topic == "shorter":
        return _reply(a, turn_id, cid, s.short or persona.tidy(s.text, 25), [], s)
    if topic == "again":
        return _reply(a, turn_id, cid, s.text, [], s, max_words=160)
    if topic == "more":
        return _reply(a, turn_id, cid, s.more or "That's everything I have for now.", [], s)
    if topic == "tomorrow":
        if s.kind in {"plan_day", "next"}:
            return await handle_plan(a, turn_id, cid, 1, source, tainted)
        return None
    if topic == "pick":
        if not 1 <= intent.n <= len(s.entities):
            return _reply(
                a,
                turn_id,
                cid,
                f"I only listed {len(s.entities)}." if s.entities else "I didn't list anything to pick from.",
                [],
                s,
            )
        t = s.entities[intent.n - 1]
        s.ref = t
        due = f", due {ch.day_words(t.due.isoformat(), a.clock().date())}" if t.due else ""
        why_ = dp.why(t, a.clock().date())
        return _reply(a, turn_id, cid, f"{t.title}{due}. It's on the list because {why_}.", [], s)
    return None


async def handle_plan(a: Any, turn_id: Any, cid: str, day_off: int, source: str, tainted: bool) -> list[Any]:
    p = await prefs_mod.load(a)
    events: list[Any] = []
    w = await gather(a, turn_id, cid, a.clock(), events)
    return await _plan_day(a, turn_id, cid, w, p, day_off, events, source, tainted)


def no_pressure(text: str) -> bool:
    low = text.lower()
    return not any(re.search(rf"\b{re.escape(p)}\b", low) for p in _PRESSURE)


def iso_today(now: datetime) -> str:
    return now.date().isoformat()
