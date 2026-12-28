"""Two plain requests in one sentence, both answered.

"what's on my plate and what's the time", "what's due today, and mark the milk one done". The sentence is taken only when
rules read BOTH halves and at least one of them is a question; anything else keeps its path. No model is called. A write
goes through the router's own reading and the loop's one policy call, so it gets the same approval as when said alone.
"""

from __future__ import annotations

import re
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any
from uuid import UUID

from personal_assistant.agent import router
from personal_assistant.config import user_tz

MAX_CHARS = 300
MAX_JOINTS = 6
DAY_ONLY_TIME = "09:00"
DAY_ONLY_NOTE = "You gave no time, so I put 9 am."
_WRITES = frozenset({"momentum.add_task", "momentum.add_reminder", "momentum.mark_done"})
_READS = frozenset({"time.now", "momentum.goals"})  # router reads with no arguments and a short answer
_JOINT = re.compile(r"[,;]? (?:and then|and also|and|then|also|aur) |[,;] ", re.I)
_LEAD = re.compile(r"^(?:(?:please|also|then|and|can you|could you|hey jarvis|jarvis),? ){1,3}", re.I)
_DUE = re.compile(
    r"^(?:what(?:'s| is)|what do i have|show me what(?:'s| is)|tell me what(?:'s| is)) (?:due|on my plate|on my list)(?: for)?(?: today| tomorrow| this week)?$",
    re.I,
)
_REMINDERS = re.compile(
    r"^(?:(?:what|which) reminders do i have|(?:what are|show(?: me)?|list|tell me) (?:all )?my reminders)(?: set| today)?$",
    re.I,
)
_DECISIONS = re.compile(
    r"^(?:(?:what|which) decisions (?:did i|have i|i) (?:log|logged|make|made|save|saved|record|recorded)"
    r"|(?:what are|show(?: me)?|list|tell me) (?:all )?my (?:logged )?decisions)$",
    re.I,
)
_SUM = re.compile(
    r"^(?:(?:tell me|what(?:'s| is)|calculate|how much is) )?(\d{1,9}) ?(times|x|\*|multiplied by|plus|\+|minus|-|divided by|/) ?(\d{1,9})$",
    re.I,
)
_REQUEST = re.compile(
    r"^(?:log|add|remind me|note that|make a note|show|list|tell me|set (?:a|an|my)|mark|save|remember|what(?:'s| is| are| do))\b",
    re.I,
)
_TASK_ONE = re.compile(r" one$", re.I)


@dataclass(frozen=True)
class Part:
    kind: str  # due | reminders | decisions | say | read | write
    match: router.Match | None = None
    text: str = ""


def _sum(m: re.Match[str]) -> str:
    a, op, b = int(m.group(1)), m.group(2).lower(), int(m.group(3))
    if op in ("divided by", "/"):
        if b == 0:
            return "I can't divide by zero."
        return f"{a} divided by {b} is {a // b if a % b == 0 else round(a / b, 4)}."
    if op in ("plus", "+"):
        return f"{a} plus {b} is {a + b}."
    if op in ("minus", "-"):
        return f"{a} minus {b} is {a - b}."
    return f"{a} times {b} is {a * b}."


def day_only_reminder(m: router.Match, now: datetime) -> router.Match | None:
    """ "remind me on saturday to X" is a reminder for that morning (always shown on a card first), not a silent task.
    None when it has no day, names a part of the day, or 9 am that day has passed."""
    due = m.args.get("due_date")
    if m.kind != "reminder_task" or not due or m.args.get("next_action"):
        return None
    when = f"{due}T{DAY_ONLY_TIME}"
    if when <= now.astimezone(user_tz()).strftime("%Y-%m-%dT%H:%M"):
        return None
    args = {"title": m.args["title"], "when": when}
    return router.Match(
        "momentum.add_reminder", args, "reminder", extra={**m.extra, "card": True, "day_only": True}
    )


def read_part(clause: str, now: datetime) -> Part | None:
    """What one half asks for, by rules, or None."""
    c = _LEAD.sub("", clause.strip(" ,;.?!"))
    c = re.sub(r"^whats\b", "what's", c, flags=re.I)
    if not c:
        return None
    for rx, kind in ((_DUE, "due"), (_REMINDERS, "reminders"), (_DECISIONS, "decisions")):
        if rx.match(c):
            return Part(kind)
    s = _SUM.match(c)
    if s:
        return Part("say", text=_sum(s))
    m = router.route(c, today=now.date(), now=now)
    if not isinstance(m, router.Match) or m.then or m.extra.get("soft"):
        return None
    if m.tool in _READS and not m.args:
        return Part("read", m)
    if m.tool not in _WRITES:
        return None
    if m.kind == "reminder_task":
        if not m.args.get("due_date"):
            return None  # the usual path asks "when should I remind you?"
        m = day_only_reminder(m, now) or m
    if m.lookup == "task":  # "the milk one" names the task by "milk"
        m = replace(m, query=_TASK_ONE.sub("", m.query))
    return Part("write", m)


def _third(t: str, joints: list[re.Match[str]], i: int, now: datetime) -> bool:
    """One of the halves cut at joint `i` holds a request of its own: "add a task to call mom, log my run" is not one
    title."""
    ends = [j.end() for j in joints]
    stops = [*(j.start() for j in joints[1:]), len(t)]
    for k, (a, b) in enumerate(zip(ends, stops, strict=True)):
        clause = _LEAD.sub("", t[a:b].strip(" ,;.?!"))
        if k != i and (
            _REQUEST.match(clause) or isinstance(router.route(clause, now.date(), now), router.Match)
        ):
            return True
    return False


def split(text: str, now: datetime) -> tuple[Part, Part] | None:
    """The two halves, or None unless both are read and at least one is a question."""
    t = " ".join(text.replace("\u2019", "'").split())
    if len(t) > MAX_CHARS:
        return None
    joints = list(_JOINT.finditer(t))[:MAX_JOINTS]
    for i, j in enumerate(joints):
        first = read_part(t[: j.start()], now)
        if first is None:
            continue
        second = read_part(t[j.end() :], now)
        if second is not None and (first.kind != "write" or second.kind != "write"):
            if _third(t, joints, i, now):
                return None  # the path for longer requests does two parts and says the rest is left
            return first, second
    return None


def _day(iso: str) -> str:
    try:
        d = datetime.strptime(iso, "%Y-%m-%d")
    except ValueError:
        return iso
    return f"{d:%a} {d.day} {d:%b}"


def due_text(rows: Any, today: str) -> str:
    rows = [r for r in rows or [] if isinstance(r, dict) and r.get("title")]
    dated = sorted((r for r in rows if r.get("due_date")), key=lambda r: str(r["due_date"]))
    now_due = [str(r["title"]) for r in dated if str(r["due_date"]) == today]
    late = [str(r["title"]) for r in dated if str(r["due_date"]) < today]
    ahead = [f"{r['title']} ({_day(str(r['due_date']))})" for r in dated if str(r["due_date"]) > today]
    out = ["Due today: " + "; ".join(now_due) + "." if now_due else "Nothing in your planner is due today."]
    if late:
        out.append(
            "Overdue: " + "; ".join(late[:5]) + (f" and {len(late) - 5} more." if len(late) > 5 else ".")
        )
    if ahead:
        out.append("Coming up: " + "; ".join(ahead[:3]) + ".")
    return " ".join(out)


def reminders_text(rows: Any, now: datetime) -> str:
    out = []
    for r in rows or []:
        if not isinstance(r, dict) or not r.get("title") or not r.get("due_utc"):
            continue
        if int(r["due_utc"]) <= now.timestamp():
            continue
        at = datetime.fromtimestamp(int(r["due_utc"]), user_tz())
        out.append(f"{r['title']} ({at:%a %H:%M})")
    if not out:
        return "You have no more planner reminders today or tomorrow."
    return (
        "Planner reminders: " + "; ".join(out[:8]) + (f" and {len(out) - 8} more." if len(out) > 8 else ".")
    )


def decisions_text(asst: Any) -> tuple[str, set[str]]:
    """The user's decision journal, general and startup entries only: private ones are counted, never quoted. With the
    categories of the entries quoted, so the saved reply follows the user's consent choices when it is replayed."""
    from personal_assistant.agent.policy import decide
    from personal_assistant.rituals.service import RitualsService

    reg = asst.registry.get("rituals.due")  # the journal's own read policy (kill switch, source switched off)
    if reg is None:
        return "The decision journal is not available on this install.", set()
    s = asst.settings.get_sync()
    d = decide(reg.spec, kill_switch=s.kill_switch, sources=s.sources, tainted=False, origin="router")
    if d.refused:
        return f"I could not read your decisions: {d.reason}.", set()
    svc = getattr(asst.env, "rituals", None) or RitualsService(asst.conn)
    rows = svc.decisions.items(limit=200)
    mine = sorted((r for r in rows if r["category"] in ("general", "startup")), key=lambda r: -int(r["id"]))
    hidden = len(rows) - len(mine)
    note = f" {hidden} private one{'' if hidden == 1 else 's'} not shown here." if hidden else ""
    if not mine:
        return "You have no logged decisions to show." + note, set()
    more = f" and {len(mine) - 5} more" if len(mine) > 5 else ""
    text = "Decisions you logged: " + "; ".join(str(r["decision"]) for r in mine[:5]) + more + "." + note
    return text, {str(r["category"]) for r in mine[:5]}


def log_and_ask(text: str, now: datetime) -> tuple[str, str] | None:
    """("log 7 hours of sleep", "due") for "log 7 hours of sleep and tell me what's due tomorrow": the life logger took
    the whole sentence and the question was never answered. Only a planner question read whole by the rules above."""
    from personal_assistant.agent.daybook import route as ll_route

    t = " ".join(text.replace("\u2019", "'").split())
    if len(t) > MAX_CHARS:
        return None
    for j in list(_JOINT.finditer(t))[:MAX_JOINTS]:
        log = t[: j.start()]
        if ll_route.classify(log) != "log":
            continue
        ask = read_part(t[j.end() :], now)
        if ask is not None and ask.kind in ("due", "reminders"):
            return log, ask.kind
    return None


async def answer_first(asst: Any, turn_id: UUID, cid: str, kind: str, events: list[Any]) -> list[Any]:
    """The planner's answer in front of the life log's own reply to the other half. Reads only, through the usual policy
    call; a crisis card is never added to."""
    from personal_assistant.agent.routing.dispatch import _amend
    from personal_assistant.contracts.events import Crisis, TextDelta, TurnDone
    from personal_assistant.security.consent import category_for_tool

    done = next((e for e in events if isinstance(e, TurnDone)), None)
    tool = asst.registry.get("momentum.tasks" if kind == "due" else "momentum.reminders")
    if done is None or tool is None or any(isinstance(e, Crisis) for e in events):
        return events
    m = router.Match(tool.spec.name, {"limit": 50} if kind == "due" else {}, kind)
    evs, result, pending = await asst._dispatch(
        turn_id,
        cid,
        m.tool,
        tool.spec.args_model.model_validate(m.args),
        tainted=False,
        actor="router",
        origin="router",
    )
    if pending:
        return events
    now = asst.clock()
    if not result.ok:
        line = router.render(m, result, pending)
    elif kind == "due":
        line = due_text(result.data, now.date().isoformat())
    else:
        line = reminders_text(result.data, now)
    _amend(asst, done.message_id, line + "\n\n", "", (category_for_tool(tool.spec),))
    return [*evs, TextDelta(turn_id=turn_id, text=line + "\n\n"), *events]


async def handle(
    asst: Any, turn_id: UUID, cid: str, text: str, source: str, tts_recent: bool = False
) -> AsyncIterator[Any]:
    """Yields nothing when the sentence is not two such requests; else the whole turn."""
    from personal_assistant.agent.loop import result_taints
    from personal_assistant.agent.policy import VoiceClass, voice_class
    from personal_assistant.security.consent import category_for_tool

    now = asst.clock()
    parts = split(text, now)
    if parts is None:
        return
    need = {"due": "momentum.tasks", "reminders": "momentum.reminders"}
    tools = [need.get(p.kind) or (p.match.tool if p.match else None) for p in parts]
    if any(t is not None and asst.registry.get(t) is None for t in tools):
        return  # not on this install: the usual paths say so
    taint = tts_recent or router.has_idiom_lead(text)
    lines: list[str] = []
    cats: set[str] = set()
    quotes = False
    for part, tool in zip(parts, tools, strict=True):
        if part.kind == "say":
            lines.append(part.text)
            continue
        if part.kind == "decisions":
            line, quoted = decisions_text(asst)
            lines.append(line)
            cats |= quoted
            quotes = True
            continue
        assert tool is not None
        match = part.match or router.Match(tool, {"limit": 50} if part.kind == "due" else {}, part.kind)
        resolved = await router.resolve(match, asst.env)
        if not isinstance(resolved, router.Match):
            lines.append(resolved.text if resolved is not None else "I could not do the second part.")
            quotes = True  # it may name tasks
            cats.add(category_for_tool(asst.registry.get(tool).spec))
            continue
        spec = asst.registry.get(resolved.tool).spec
        card = taint or bool(match.extra.get("card")) or bool(match.extra.get("idiom_lead"))
        evs, result, pending = await asst._dispatch(
            turn_id, cid, resolved.tool, spec.args_model.model_validate(resolved.args),
            tainted=card, actor="router", origin="router",
        )  # fmt: skip
        for ev in evs:
            yield ev
        cats.add(category_for_tool(spec))
        quotes = quotes or bool(resolved.extra.get("title")) or result_taints(spec, result)
        if part.kind == "due" and result.ok and not pending:
            line = due_text(result.data, now.date().isoformat())
        elif part.kind == "reminders" and result.ok and not pending:
            line = reminders_text(result.data, now)
        else:
            line = router.render(resolved, result, pending)
        if pending:
            if match.extra.get("day_only"):
                line += " " + DAY_ONLY_NOTE
            if source != "voice":
                sayable = voice_class(spec, origin="router") is VoiceClass.A and asst._yes_covers_card(evs)
                line += " Say yes to approve it." if sayable else " Approve it on the screen."
        lines.append(line)
    for ev in asst._reply_events(turn_id, cid, "\n".join(lines), tainted=quotes, cats=sorted(cats)):
        yield ev
