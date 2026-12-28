"""Short follow-ups answered by code (catalogue MOR-03, FUP-03, 04, 06, 08, 10, 11, 12).

Nothing here writes or approves on its own: every write is a proposal behind the usual approval card."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator
from datetime import date, datetime, timedelta
from typing import Any
from uuid import UUID

from personal_assistant.agent import app_reads, crisis_history
from personal_assistant.agent.assist.changes import _day, day_words
from personal_assistant.agent.crisis import check_crisis
from personal_assistant.data.db import now
from personal_assistant.security import content_category
from personal_assistant.security.consent import (
    UNCLASSIFIED,
    category_for_source,
    category_for_tool,
    decode_cats,
)
from personal_assistant.security.credentials import SECRET_PLACEHOLDER, hide_secrets, holds_secret
from personal_assistant.tools.coverage import find_deals

REFERENT_WINDOW_S = 600
OVERVIEW_QUESTION = "what's on my plate today?"
WHICH_ONE = "Which one do you mean? Tell me its name."
NOT_ALOUD = "I won't repeat that aloud."
_NOT_ALOUD_CATS = frozenset({*content_category.PRIVATE, UNCLASSIFIED})

_BRIEF = re.compile(r"^brief me(?: (?:please|today|now|for today|on (?:my|the) day))*$")
_SAID = re.compile(
    r"^(?:what did i just (?:say|ask)(?: you)?(?: just now)?|what was the last thing i (?:said|asked))$"
)
_OTHER = re.compile(r"^(?:and |what about |how about )*the other one$")
_BEFORE = re.compile(
    r"^(?:please )?remind me (?:about |of )?(?:it|that|this) (?:the )?(morning|evening|night|day) before(?: please)?$"
)
_DAY = (
    r"(today|tomorrow|day after tomorrow|(?:(?:next|this|coming) )?"
    r"(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))"
)
_MOVE_IT = re.compile(
    rf"^(?:please )?(?:move|push|shift|postpone|reschedule) (?:it|that|this)(?: one| task)? (?:to|till|until) {_DAY}(?: please)?$"
)
_FOLLOW_THEM = re.compile(
    r"^(?:please )?(?:add|create|set|schedule|make) (?:a )?follow[- ]?up(?: task)? (?:with|for) "
    rf"(?:them|him|her|it|that deal) (?:on |for )?{_DAY}(?: please)?$"
)
_SUMMARY = re.compile(
    r"^(?:(?:please )?(?:summari[sz]e|sum up|recap) what (?:we|you) did today|what did we do today)(?: please)?$"
)
_SAME = re.compile(rf"^(?:and |now |please )?do the same(?: thing)? (?:for|on) {_DAY}(?: please)?$")
SUMMARY_MAX = 10
NOTHING_DONE = "I have not changed anything for you today."
_HOURS = {"morning": "09:00", "evening": "18:00", "day": "18:00", "night": "21:00"}


def _norm(text: str) -> str:
    low = " ".join(re.sub(r"[?.!,]+", " ", text[:200].lower()).split())
    return re.sub(r"^(?:hey )?jarvis | jarvis$", "", low)


def overview(text: str) -> str:
    """'brief me' is the same question as 'what's on my plate today?'; any other text is unchanged."""
    return OVERVIEW_QUESTION if _BRIEF.match(_norm(text)) else text


def _last_said(a: Any, cid: str, umid: int) -> tuple[str, str | None] | None:
    """The user's message before this one and its categories. None when there is none, or it must not be repeated."""
    row = a.conn.execute(
        "SELECT id,content,categories FROM messages WHERE conversation_id=? AND role='user' AND id<? ORDER BY id DESC LIMIT 1",
        (cid, umid),
    ).fetchone()
    if row is None:
        return None
    said = str(row["content"])
    # a crisis found late (the second look) already replaced and tagged the row, whatever row comes after it
    if crisis_history.is_secret(row["categories"]):
        return None  # the user called it a password; a new reply holding it would be replayed to a model
    if crisis_history.CRISIS in decode_cats(row["categories"]) or said in (
        crisis_history.CRISIS_PLACEHOLDER,
        SECRET_PLACEHOLDER,
    ):
        return None
    after = a.conn.execute(
        "SELECT role FROM messages WHERE conversation_id=? AND id>? ORDER BY id LIMIT 1", (cid, row["id"])
    ).fetchone()
    # a crisis message (card: a system_note follows it) or anything with a secret is left to the usual path
    if (after is not None and after["role"] == "system_note") or check_crisis(said) or holds_secret(said):
        return None
    return said, row["categories"]


def _answered_before(a: Any, cid: str, umid: int) -> bool:
    """The conversation has an earlier reply, so the model may know what "the other one" is."""
    row = a.conn.execute(
        "SELECT 1 FROM messages WHERE conversation_id=? AND role='assistant' AND id<? LIMIT 1", (cid, umid)
    ).fetchone()
    return row is not None


async def _referent(a: Any, cid: str) -> tuple[str, date] | None:
    """(title, due day) of the task this conversation has just written; None when "it" is not clearly a dated task."""
    row = a.conn.execute(
        "SELECT tool,args_json,executed_utc FROM actions WHERE conversation_id=? AND status='succeeded' "
        "ORDER BY executed_utc DESC, rowid DESC LIMIT 1",
        (cid,),
    ).fetchone()
    if row is None or now() - int(row["executed_utc"] or 0) > REFERENT_WINDOW_S:
        return None
    tool = str(row["tool"])
    momentum = getattr(a.env, "momentum", None)
    if not tool.startswith("momentum.") or momentum is None:
        return None
    pol = a.settings.get_sync().sources.get("momentum")
    if pol is not None and not pol.enabled:
        return None
    try:
        args = json.loads(row["args_json"])
        title, task_id = str(args.get("title") or "").strip(), args.get("task_id")
        if not (title and tool == "momentum.add_task") and task_id is None:
            return None
        hits = [
            t
            for t in await momentum.tasks(50)
            if (str(t.get("title", "")).casefold() == title.casefold() if title else t.get("id") == task_id)
        ]
        if len(hits) != 1:
            return None
        return str(hits[0]["title"]), date.fromisoformat(str(hits[0]["due_date"])[:10])
    except Exception:  # noqa: BLE001 - app down or odd data: the usual path answers
        return None


async def handle(
    a: Any, turn_id: UUID, cid: str, text: str, umid: int, tts_recent: bool, source: str
) -> AsyncIterator[Any] | None:
    """The reply to one of the follow-ups above, or None (the turn goes on as usual)."""
    low = _norm(text)
    if _OTHER.match(low):
        if a.llm is not None and _answered_before(a, cid, umid):
            return None  # the model resolves it from the conversation
        return _fixed(a, turn_id, cid, WHICH_ONE)
    if m := _SAME.match(low):
        return _fixed(a, turn_id, cid, f"Same as what? Tell me what to do for {m.group(1).title()}.")
    if _SUMMARY.match(low):
        text_, cats = _done_today(a)
        return _fixed(a, turn_id, cid, text_, cats=cats)
    if m := _MOVE_IT.match(low):
        return await _move(a, turn_id, cid, m.group(1), umid, tts_recent)
    if m := _FOLLOW_THEM.match(low):
        return await _follow_up(a, turn_id, cid, m.group(1), umid, tts_recent)
    if _SAID.match(low):
        last = _last_said(a, cid, umid)
        if last is None:
            return None
        said, cats = last[0], decode_cats(last[1])
        # others may be in the room: a private sentence is never read out, with guest privacy on or off
        if source == "voice" and (
            content_category.classify(said) is not None or _NOT_ALOUD_CATS.intersection(cats)
        ):
            return _fixed(a, turn_id, cid, NOT_ALOUD)
        return _fixed(a, turn_id, cid, f'You said: "{said}"', cats=cats)
    m = _BEFORE.match(low)
    if m is None:
        return None
    ref = await _referent(a, cid)
    if ref is None:
        return None
    title, due = ref
    when = f"{(due - timedelta(days=1)).isoformat()}T{_HOURS[m.group(1)]}"
    clock: datetime = a.clock()
    return _card(a, turn_id, cid, title, when, clock, tts_recent)


def _source_on(a: Any, source: str) -> bool:
    pol = a.settings.get_sync().sources.get(source)
    return pol is None or bool(pol.enabled)


async def _move(
    a: Any, turn_id: UUID, cid: str, said_day: str, umid: int, tts_recent: bool
) -> AsyncIterator[Any] | None:
    """ "move it to friday": a card for the one task "it" points at, a question when the last reply named several,
    None (the usual path) when it points at nothing or a card is already waiting."""
    momentum = getattr(a.env, "momentum", None)
    today = a.clock().date()
    day = _day(said_day, today)
    if momentum is None or day is None or not _source_on(a, "momentum"):
        return None
    if a.conn.execute(
        "SELECT 1 FROM actions WHERE conversation_id=? AND status='proposed' LIMIT 1", (cid,)
    ).fetchone():
        return None
    try:
        tasks = [
            t
            for t in await momentum.tasks(50)
            if t.get("id") is not None and str(t.get("title") or "").strip()
        ]
    except Exception:  # noqa: BLE001 - app down: the usual path answers
        return None
    row = a.conn.execute(
        "SELECT content FROM messages WHERE conversation_id=? AND role='assistant' AND id<? ORDER BY id DESC LIMIT 1",
        (cid, umid),
    ).fetchone()
    reply = str(row["content"]).casefold() if row is not None else ""
    named = [t for t in tasks if re.search(rf"(?<!\w){re.escape(str(t['title']).casefold())}(?!\w)", reply)]
    if len(named) > 1:
        names = " or ".join(str(t["title"]) for t in named[:4])
        return _fixed(
            a, turn_id, cid, f"Which one should I move: {names}? Say move, the name, then the day.",
            cats=[category_for_source("momentum")],
        )  # fmt: skip
    if not named:
        ref = await _referent(a, cid)
        named = [t for t in tasks if ref is not None and str(t["title"]) == ref[0]]
    if len(named) != 1:
        return None
    title = str(named[0]["title"])
    return _proposal(
        a, turn_id, cid, "momentum.set_task_date", {"task_id": named[0]["id"], "due_date": day},
        f"Move {title[:120]} to {day_words(day, today)}? It needs your approval.", tts_recent,
    )  # fmt: skip


async def _follow_up(
    a: Any, turn_id: UUID, cid: str, said_day: str, umid: int, tts_recent: bool
) -> AsyncIterator[Any] | None:
    """ "add a follow-up with them next tuesday": "them" is the one deal the message just before asked about."""
    hub = getattr(a.env, "business_hub", None)
    today = a.clock().date()
    day = _day(said_day, today)
    last = _last_said(a, cid, umid)
    if hub is None or day is None or last is None or not _source_on(a, "business_hub"):
        return None
    asked = app_reads.match(last[0], today)
    if asked is None or asked.tool != "business_hub.deal_status":
        return None
    try:
        hits = find_deals(str(asked.args.get("name", "")), await hub.deals(None, 50))
    except Exception:  # noqa: BLE001 - app down: the usual path answers
        return None
    names = {str(d.get("org_name") or d.get("title") or "").strip() for d in hits} - {""}
    if len(names) != 1:
        return None
    name = names.pop()
    return _proposal(
        a, turn_id, cid, "business_hub.add_task",
        {"title": f"Follow up with {name}"[:200], "kind": "follow_up", "due_date": day},
        f"Add a follow-up with {name[:120]} on {day_words(day, today)}? It needs your approval.", tts_recent,
    )  # fmt: skip


async def _proposal(
    a: Any, turn_id: UUID, cid: str, tool: str, args: dict[str, Any], ask: str, tts_recent: bool
) -> AsyncIterator[Any]:
    """One approval card through the loop's own propose path: tainted, so never run without the user's approval."""
    evs, refusal, dup = await a._propose(turn_id, cid, tool, args, tainted=True, origin="router")
    for ev in evs:
        yield ev
    msg = refusal or ("That is already waiting for your approval." if dup else ask)
    cats = [category_for_source(tool.split(".", 1)[0])]
    for ev in a._reply_events(turn_id, cid, msg, tainted=True, cats=cats):
        yield ev


def _strings(raw: Any) -> list[str]:
    """Every text value in a stored arguments JSON; the raw text itself when it cannot be read."""
    try:
        todo = [json.loads(raw or "{}")]
    except (TypeError, ValueError):
        return [str(raw)]
    out: list[str] = []
    while todo:
        v = todo.pop()
        if isinstance(v, str):
            out.append(v)
        elif isinstance(v, dict):
            todo.extend(v.values())
        elif isinstance(v, list):
            todo.extend(v)
    return out


def _done_today(a: Any) -> tuple[str, list[str]]:
    """What the actions table says was really done today (all conversations). Health and private entries are only
    counted, never quoted; waiting cards are reported as not done."""
    since = int(a.clock().replace(hour=0, minute=0, second=0, microsecond=0).timestamp())
    rows = a.conn.execute(
        "SELECT tool,args_json,preview,status FROM actions WHERE status IN('succeeded','proposed') "
        "AND COALESCE(executed_utc,created_utc)>=? ORDER BY created_utc, rowid",
        (since,),
    ).fetchall()
    # words the user later called a password are never quoted, whatever entry they reached
    held = crisis_history.held_secrets(
        a.conn.execute(
            "SELECT content, categories FROM messages WHERE role='user' AND categories IS NOT NULL"
        )
    )
    done: list[str] = []
    cats: set[str] = set()
    waiting = 0
    for r in rows:
        if r["status"] == "proposed":
            waiting += 1
            continue
        tool = a.registry.get(r["tool"])
        cat = category_for_tool(tool.spec) if tool is not None else "unclassified"
        cats.add(cat)
        full = " ".join(str(r["preview"]).split())
        try:
            private = a._private_capture(r["tool"], tool.spec.args_model.model_validate_json(r["args_json"]))
        except Exception:  # noqa: BLE001 - unknown tool or odd args: do not quote it
            private = "unknown"
        # the whole text is checked, never the shortened line; a preview may itself be shortened, so the arguments too
        texts = [full, *_strings(r["args_json"])]
        said = {c for c in map(content_category.classify, texts) if c is not None}
        cats |= said
        if (
            cat == "health"
            or private is not None
            or said
            or any(holds_secret(t) or hide_secrets(t, held) != t for t in texts)
        ):
            done.append("a private entry")
        else:
            done.append(full[:120])
    more = f"; and {len(done) - SUMMARY_MAX} more" if len(done) > SUMMARY_MAX else ""
    msg = f"Done today: {'; '.join(done[:SUMMARY_MAX])}{more}." if done else NOTHING_DONE
    if waiting:
        msg += f" Waiting for your approval, not done: {waiting}."
    return msg, sorted(cats)


async def _fixed(a: Any, turn_id: UUID, cid: str, text: str, cats: Any = ()) -> AsyncIterator[Any]:
    for ev in a._reply_events(turn_id, cid, text, tainted=True, cats=cats):
        yield ev


async def _card(
    a: Any, turn_id: UUID, cid: str, title: str, when: str, clock: datetime, tts_recent: bool
) -> AsyncIterator[Any]:
    async for ev in a._remind(turn_id, cid, title, when, clock, tts_recent):
        if getattr(ev, "type", "") == "turn_done":
            a._tag(ev.message_id, [category_for_source("momentum")])
        yield ev
