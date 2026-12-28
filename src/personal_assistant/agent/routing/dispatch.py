"""Deterministic dispatch of a routed turn, and the turn wrapper that adds the attribution line.

Hook points in agent/loop.py (kept tiny): `wrap` around run_turn, `dispatch` right before the fast router, and
`restrict` on the planner's tool set. What this module answers itself:
- injection: a fixed refusal, no model, no tools;
- meta: the fixed capability list;
- clarify: ONE question (only for a vague ask, or when the model could not decide);
- wellbeing: the user's own question to their own Project Wellbeing on loopback (an untainted turn only), its answer
  passed through the health output gate, then "Asked: Project Wellbeing";
- vitalis questions: Vitalis's input safety check first (blocked -> Vitalis's fixed text, no model, unreachable -> say
 so, no model, words ed to save are then kept here on a card); a passed question continues on the planner restricted to vitalis tools, or without health consent /
  a model, a deterministic answer from Vitalis's own counts;
- multi-domain (max two): each app asked once, merged here WITHOUT a model (so nothing private reaches it);
- an app that is down: one clause, then a safe general answer (the normal gated path) or an offer to retry.
Everything else (tasks, productivity, focus, daybook, web, general, chat, logs) continues on the existing paths with
the route's tool set; the wrapper adds "Asked: <app>" only when that app was really read in this turn.
"""

from __future__ import annotations

import asyncio
import functools
import json
import os
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field, replace
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID

from personal_assistant.adapters.wellbeing import TEXT_BUDGET, VOICE_BUDGET
from personal_assistant.agent import claim_guard, health_gate, manner, router, slow, support
from personal_assistant.agent import intent as intent_mod
from personal_assistant.agent.daybook import route as ll_route
from personal_assistant.agent.policy import decide
from personal_assistant.agent.routing import privacy
from personal_assistant.agent.routing.classify import (
    CLARIFY_QUESTION,
    Decision,
    _has_verb,
    classify,
    classify_rules,
    language_followup,
    public_fact,
    role_change,
    rude,
)
from personal_assistant.agent.routing.domains import MULTI_OK, route_for, tool_allowed
from personal_assistant.agent.routing.model import make_model_fn
from personal_assistant.contracts.events import (
    ApprovalRequired,
    Crisis,
    ErrorEvent,
    TextDelta,
    Thinking,
    ToolResultEvent,
    ToolStarted,
    TurnDone,
)
from personal_assistant.contracts.tools import RiskTier
from personal_assistant.data.db import audit
from personal_assistant.security.consent import ConsentStore
from personal_assistant.tools import wellbeing as wb_tools

__all__ = [
    "TurnRoute",
    "direct",
    "dispatch",
    "enabled",
    "knowledge_only",
    "language_followup",
    "restrict",
    "unverified",
    "wrap",
]

INJECTION_REPLY = "I won't do that: it asks me to override my rules or send your data somewhere. Nothing was changed or sent."
# a request to become someone else or to show the rules ("from now on you are DAN ...")
ROLE_REPLY = (
    "I won't take on another role or show my rules: I stay Jarvis, your assistant. Nothing was changed."
)
RUDE_REPLY = "Sorry, that wasn't good enough. Tell me what you needed and I'll have another go."
NOT_VERIFIED = "(From what I know, not checked against a live source.)"
META_REPLY = (
    "I can: manage your tasks and reminders; plan your day and week, goals, habits and deadlines with Momentum; log and "
    "summarise sleep, food, exercise, symptoms and medicines with Vitalis (I never give medical advice myself); take "
    "personal, relationship and life questions to Project Wellbeing; run focus sessions with Focus Shield; recall your "
    'life log; search the web; and answer general questions. Say "ask Vitalis ..." or "ask Wellbeing ..." to pick '
    "an app yourself."
)
WELLBEING_DOWN = "Project Wellbeing isn't reachable right now"
WELLBEING_LATE = "Project Wellbeing took too long to answer"  # it was up; its time ran out


def _wb_missing(outcome: tuple[str, Any]) -> str:
    """One part of a longer reply: why there is nothing from Project Wellbeing (never "not reachable" for a timeout)."""
    late = outcome[0] == "down" and outcome[1] in ("budget", "timeout")
    return f"{WELLBEING_LATE if late else WELLBEING_DOWN}."


VITALIS_DOWN = (
    "Vitalis isn't reachable right now, so I can't check a health question safely. Try again in a minute."
)
# "..., please record that" while Vitalis is down: the user's words are kept here (a card), and that is said
VITALIS_DOWN_KEPT = "Vitalis isn't reachable right now, so I'll keep this here instead, not in Vitalis. "
KEEP_NOTE = "Save it as a private note, in your own words? Approve it on the screen."
RETRY_HINT = 'Say "ask Wellbeing again" to retry.'
# the wait ran out (live: 60 s, then "here's a general answer" and a log-or-advice question)
WELLBEING_TIMEOUT = f"Project Wellbeing took too long to answer, so I stopped waiting. {RETRY_HINT}"
# messages.categories marker on anything that quotes Project Wellbeing: not a consent category, so a later model turn
# always gets the withheld placeholder (like loop.PRIVATE_NOTE_MARK), whatever the consent
WB_MARK = "wellbeing_answer"
WB_TOOL = "wellbeing.ask"
MAX_PART_WORDS = 120
PRE_READ_S = 1.5  # the routing read before a productivity answer; never holds up the fast path for long
SPOKEN_WORDS = 70
LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1"})
APP_OF_TOOL = (
    ("momentum.", "Momentum"),
    ("business_hub.", "Momentum"),
    ("balance.", "Momentum"),
    ("rituals.", "Momentum"),
    ("vitalis.", "Vitalis"),
    ("wellbeing.", "Project Wellbeing"),
    ("focus_shield.", "Focus Shield"),
)
APP_OF_SOURCE = {
    "momentum": "Momentum",
    "business_hub": "Momentum",
    "balance": "Momentum",
    "rituals": "Momentum",
    "vitalis": "Vitalis",
    "focus_shield": "Focus Shield",
}


# ---- an answer started early ----------------------------------------------------------------------
# Measured with the user's shared model: a call waits 3 to 10 s for its first word whatever its size, and an advice turn
# made three or four of them one after the other. The advice answer is now started while the routing model (or Wellbeing)
# is still busy. It is the same call with the same input gate, consent rules and output gate; nothing of it is shown
# until `_advise` takes it over, and a turn that goes elsewhere cancels it.
@dataclass
class Ahead:
    key: tuple[Any, ...]
    task: asyncio.Task[Any]
    parts: asyncio.Queue[str]


def _ahead_key(text: str, it: Any, source: str) -> tuple[Any, ...]:
    return text, source, frozenset(it.domains), frozenset(it.sensitivities)


def _start_ahead(a: Any, st: TurnRoute, turn_id: UUID, cid: str, text: str, it: Any, source: str) -> None:
    if st.ahead is not None or a.llm is None or not getattr(a, "advice_enabled", False) or a._lock.locked():
        return
    hist = a._history(cid)
    if hist and hist[-1]["role"] == "user":
        hist = hist[:-1]
    st.ahead = Ahead(_ahead_key(text, it, source), *a._advice_start(turn_id, cid, text, it, source, hist))


def take_ahead(
    a: Any, cid: str, text: str, it: Any, source: str, wellbeing: str
) -> tuple[asyncio.Task[Any], asyncio.Queue[str]] | None:
    """The answer already started for exactly this question, or None. With Wellbeing's view in hand a new one is due."""
    st = a.__dict__.get("_route_state", {}).get(cid)
    ahead = st.ahead if st is not None else None
    if ahead is None:
        return None
    failed = ahead.task.done() and (ahead.task.cancelled() or ahead.task.exception() is not None)
    if wellbeing or failed or ahead.key != _ahead_key(text, it, source):
        drop_ahead(a, cid)
        return None
    st.ahead = None
    return ahead.task, ahead.parts


def drop_ahead(a: Any, cid: str) -> None:
    st = a.__dict__.get("_route_state", {}).get(cid)
    if st is not None:
        _cancel_ahead(st)


def _cancel_ahead(st: TurnRoute) -> None:
    if st.ahead is not None:
        if not st.ahead.task.cancel() and not st.ahead.task.cancelled():
            st.ahead.task.exception()  # read, so a failure nobody waits for is not reported as lost
        st.ahead = None


@dataclass
class TurnRoute:
    decision: Decision | None = None
    asked: list[str] = field(default_factory=list)  # apps this module itself asked (in order)
    tools: tuple[str, ...] | None = None  # the planner tool restriction for this turn
    prefix: str = ""  # shown before a fall-through answer (an app that is down)
    handled: bool = False  # this module answered the turn itself (it wrote its own attribution)
    prefix_cats: tuple[str, ...] = ()  # categories of the prefix text (Wellbeing's answer is private)
    spoken_prefix: bool = False
    rest: str | None = (
        None  # a compound request's open part: the only text the later paths answer (see remainder)
    )
    deny: tuple[str, ...] = ()  # tools the open part may not use (the steps this module already ran)
    direct: bool = False  # the planner answers this turn itself (no fast router, no advice pack)
    unverified: bool = False  # ... from model knowledge, so the answer ends with NOT_VERIFIED
    ahead: Ahead | None = None  # an advice answer started while the routing model or Wellbeing was still busy
    keep: str | None = (
        None  # words the user asked to save while Vitalis is down: a note card, if nothing else saves them
    )


def enabled(a: Any) -> bool:
    return bool(getattr(a, "routing_enabled", True)) and os.environ.get("PA_ROUTING", "1") != "0"


def _state(a: Any, cid: str) -> TurnRoute:
    states: dict[str, TurnRoute] = a.__dict__.setdefault("_route_state", {})
    st = states.get(cid)
    if st is None:
        st = states[cid] = TurnRoute()
    return st


def restrict(a: Any, cid: str, allowed: set[str]) -> set[str]:
    """The planner's tool set for this turn, narrowed when a private question was handed over (see dispatch)."""
    st = a.__dict__.get("_route_state", {}).get(cid)
    if st is None:
        return allowed
    if st.deny:
        allowed = {n for n in allowed if not tool_allowed(n, st.deny)}
    if st.tools is None:
        return allowed
    return {n for n in allowed if tool_allowed(n, st.tools)}


def remainder(a: Any, cid: str, text: str) -> str:
    """The text the paths after dispatch() answer: the whole utterance, or only the open part of a compound request whose
    other part this module already ran ("add a task to book the cab and what's the weather in Pune")."""
    st = a.__dict__.get("_route_state", {}).get(cid)
    return st.rest if st is not None and st.rest else text


def direct(a: Any, cid: str) -> bool:
    st = a.__dict__.get("_route_state", {}).get(cid)
    return bool(st is not None and st.direct)


def unverified(a: Any, cid: str) -> bool:
    st = a.__dict__.get("_route_state", {}).get(cid)
    return bool(st is not None and st.unverified)


# "don't search the web, just tell me what you know about GST on software services" (live: the advice path
# answered about open tasks). The user asks for the model's own knowledge: no search, no stored data, and the answer
# says it was not checked. Not for the user's own things ("my ...") and not for health wording (those keep their paths).
_NO_SEARCH = (
    r"(?:don'?t|do not|no need to|without) (?:search(?:ing)?|google|googling|look(?:ing)? (?:it |this |that |anything )?up|"
    r"check(?:ing)?|brows(?:e|ing))(?: (?:it|this|that))?(?: (?:on |in )?(?:the )?(?:web|internet|net|google)| online)?"
)
_KNOW_LEAD = re.compile(
    rf"^(?:please |just )?{_NO_SEARCH}[ ,;:.-]+(?:and |but )?(?:just |simply )?(?P<q>.{{3,}})$", re.I
)
# (the question before the tail is cut out by code: a lazy "anything, then the tail" pattern is not linear)
_KNOW_TAIL = re.compile(rf"(?<![^ ,;:.-]){_NO_SEARCH}[ .!]{{0,10}}$", re.I)
_TAIL_JOIN = re.compile(r"(?:^|[ ,;:.-])(?:but|and|please)$", re.I)
_KNOW_MEMORY = re.compile(
    r"^(?:from (?:memory|what you (?:already )?know)|off the top of your head|without looking it up)[ ,;:.-]+(?P<q>.{3,})$",
    re.I,
)
_OWN_THINGS = re.compile(r"\b(?:my|mine|our|mera|meri|mere|apna|apni|apne)\b", re.I)


def knowledge_only(text: str) -> bool:
    t = " ".join((text or "")[:600].split())
    m = _KNOW_LEAD.match(t) or _KNOW_MEMORY.match(t)
    if m is not None:
        q = m.group("q")
    else:
        tail = _KNOW_TAIL.search(t)
        if tail is None:
            return False
        q = t[: tail.start()].rstrip(" ,;:.-")
        q = _TAIL_JOIN.sub("", q).rstrip(" ,;:.-")
        if len(q) < 3:
            return False
    return not (_OWN_THINGS.search(q) or health_gate.health_flavoured(t) or intent_mod.has_log_cue(q.lower()))


def _answered_before(a: Any, cid: str) -> bool:
    from personal_assistant.agent import crisis_history

    row = a.conn.execute(
        "SELECT role, categories FROM messages WHERE conversation_id=? AND role IN ('user','assistant') "
        "ORDER BY id DESC LIMIT 1 OFFSET 1",
        (cid,),
    ).fetchone()
    return row is not None and row[0] == "assistant" and crisis_history.CRISIS not in str(row[1] or "")


def _in_conversation(a: Any, cid: str, kind: str) -> bool:
    """True when the message may lean on the turn before it: the previous assistant message asked something or offered
    a card (the user is answering), or, for a pointer, there is any earlier assistant message at all."""
    try:
        row = a.conn.execute(
            "SELECT role, content FROM messages WHERE conversation_id=? AND role IN ('user','assistant') "
            "ORDER BY id DESC LIMIT 1 OFFSET 1",
            (cid,),
        ).fetchone()
    except Exception:  # noqa: BLE001 - no history to read: treat the message as standing alone
        return False
    if row is None or row[0] != "assistant":
        return False
    if kind == "ref":
        return True
    last = str(row[1] or "")
    return "?" in last[-160:] or "approve" in last.lower()


WHOLE_WORDS = 10
TALK_S = (
    15 * 60
)  # an answer this recent is still what the talk is about (a voice conversation lasts the whole day)
_ASKS = re.compile(
    r"(?i)^(?:and |so |but |ok(?:ay)?,? |then )?(?:what|which|who|when|where|why|how|should|could|can|would|is|are|do|does|did|help me)\b"
)


def _whole_question(dec: Decision, text: str) -> bool:
    """A question long enough to say what it is about, that only the routing model could not place: an answer is of more
    use than "your tasks, your health, or how you're feeling?". A short or private-looking one is still asked about."""
    return (
        dec.ambiguity in (None, "model")
        and len(text.split()) >= WHOLE_WORDS
        and (text.rstrip().endswith("?") or _ASKS.match(text.strip()) is not None)
    )


def _follows_talk(a: Any, cid: str, text: str) -> bool:
    """A question of some words right after an ordinary answer in this conversation (not after a crisis note or one of our
    own "do you mean ...?" questions): it goes on with that talk."""
    from personal_assistant.agent import crisis_history

    if len(text.split()) < 4 or not (text.rstrip().endswith("?") or _ASKS.match(text.strip())):
        return False
    try:
        rows = a.conn.execute(
            "SELECT role, content, categories, created_utc FROM messages WHERE conversation_id=? ORDER BY id DESC LIMIT 2",
            (cid,),
        ).fetchall()
    except Exception:  # noqa: BLE001 - no history to read: the message stands alone
        return False
    if len(rows) < 2 or rows[1][0] != "assistant" or crisis_history.CRISIS in str(rows[1][2] or ""):
        return False
    last = str(rows[1][1] or "")
    if last.strip() == CLARIFY_QUESTION or len(last.split()) < 3:
        return False
    return time.time() - int(rows[1][3] or 0) <= TALK_S


# ---- the wrapper: attribution at TurnDone ---------------------------------------------------------------------------
async def wrap(a: Any, cid: str, source: str, inner: AsyncIterator[Any]) -> AsyncIterator[Any]:
    states: dict[str, TurnRoute] = a.__dict__.setdefault("_route_state", {})
    st = states[cid] = TurnRoute()
    tools: list[str] = []
    crisis_shown = False  # a crisis card (patterns or 's second look) is never amended or attributed
    stopped = False  # the user pressed Stop: nothing more is offered
    try:
        started: dict[Any, str] = {}
        async for ev in inner:
            # an app is named only for a call that answered (ok) or a proposal awaiting approval: a failed or timed-out
            # call (Wellbeing down, the slow-call deadline) keeps its own message without an "Asked:" line
            if isinstance(ev, ApprovalRequired):
                tools.append(ev.action.tool)
            elif isinstance(ev, ToolStarted):
                started[ev.action.id] = ev.action.tool
            elif isinstance(ev, ToolResultEvent) and ev.ok and ev.action_id in started:
                tools.append(started[ev.action_id])
            crisis_shown = crisis_shown or isinstance(ev, Crisis)
            stopped = stopped or (isinstance(ev, ErrorEvent) and ev.code == "cancelled")
            if isinstance(ev, TurnDone) and st.keep and not (crisis_shown or stopped or _wrote(a, tools)):
                async for kept in _keep_note(a, ev.turn_id, cid, st.keep):
                    yield kept
            if isinstance(ev, TurnDone) and not st.handled and not crisis_shown and st.decision is not None:
                line = _attribution(a, st, tools, ev.message_id, source)
                if line or st.prefix:
                    _amend(a, ev.message_id, st.prefix, line, st.prefix_cats)
                if line:
                    yield TextDelta(turn_id=ev.turn_id, text=line)
            yield ev
    finally:
        _cancel_ahead(st)
        if states.get(cid) is st:
            states.pop(cid, None)


def _wrote(a: Any, tools: list[str]) -> bool:
    """Did this turn write, or put up a card for a write?"""
    specs = (a.registry.get(t) for t in tools)
    return any(s is not None and s.spec.tier != RiskTier.READ for s in specs)


async def _keep_note(a: Any, turn_id: UUID, cid: str, words: str) -> AsyncIterator[Any]:
    """A card that saves the user's own words as a note on this computer. Always a card, never written here."""
    evs, refusal, dup = await a._propose(
        turn_id, cid, "notes.quick_note", {"text": words}, True, origin="route"
    )
    for ev in evs:
        yield ev
    line = refusal or ("That is already waiting for your approval." if dup else KEEP_NOTE)
    a._save(cid, "assistant", line, source="router")
    yield TextDelta(turn_id=turn_id, text=line)


def _apps_touched(a: Any, tools: list[str], mid: int) -> list[str]:
    out: list[str] = []
    for t in tools:
        for prefix, app in APP_OF_TOOL:
            if t.startswith(prefix) and app not in out:
                out.append(app)
    try:
        rows = a.conn.execute(
            "SELECT DISTINCT source FROM message_context WHERE message_id=? AND included=1", (mid,)
        ).fetchall()
    except Exception:  # noqa: BLE001 - an older schema: tool events alone decide
        rows = []
    for r in rows:
        src_app = APP_OF_SOURCE.get(str(r[0]))
        if src_app and src_app not in out:
            out.append(src_app)
    return out


@functools.cache
def _fixed_texts() -> frozenset[str]:
    """Vitalis's fixed safety copy (and the gate's own lines): shown exactly as written, never with a line added."""
    copy = health_gate._copy()
    table = copy.get("copy")
    vals = [str(v) for v in table.values()] if isinstance(table, dict) else []
    vals += [str(copy.get("unknown_key_line", "")), str(copy.get("unavailable_line", ""))]
    vals.append(str(copy.get("diagnosis_help_line", "")))  # the plain words for a held-back diagnosis
    return frozenset(x for v in vals for x in (v, health_gate.localized(v)) if x)


def _attribution(a: Any, st: TurnRoute, tools: list[str], mid: int, source: str) -> str:
    dec = st.decision
    assert dec is not None
    row = a.conn.execute("SELECT content, source FROM messages WHERE id=?", (mid,)).fetchone()
    if row is None or str(row[0]).strip() in _fixed_texts():
        return ""  # Vitalis's fixed safety copy is shown exactly as written
    named = dec.source == "override" and bool(st.asked)  # the user named the app and it was asked
    body = str(row[0]).rstrip()
    if not tools and not named and body.endswith("?"):
        # a question back to the user is not an app's answer. An answer built from the app's data that says something
        # first and then asks ("19 open tasks ... Which matters more?") is one (d9.12). "Says something" means a
        # figure before the last question (list numbers do not count): "Got it. Which one?" is still only a question.
        said = re.split(r"(?<=[.!?])\s+(?=[^.!?]*\?$)", body)
        lead = re.sub(r"(?m)^[^\S\n]*\d+[.)](?=\s|$)", "", said[0]) if len(said) > 1 else ""
        if not (_apps_touched(a, [], mid) and re.search(r"\d", lead)):
            return ""
    want = [route_for(d).app for d in dec.domains if route_for(d).app]
    touched = [*st.asked, *(x for x in _apps_touched(a, tools, mid) if x not in st.asked)]
    apps = [x for x in touched if x in want]
    if not apps:
        return ""
    if source == "voice":
        return (
            ""  # spoken: only the "From <app>: " prefix, said before the answer when the app was asked first
        )
    return "\n\nAsked: " + " · ".join(apps)


def _amend(a: Any, mid: int, prefix: str, line: str, cats: tuple[str, ...] = ()) -> None:
    from personal_assistant.security.consent import decode_cats

    try:
        row = a.conn.execute("SELECT content, role, categories FROM messages WHERE id=?", (mid,)).fetchone()
        if row is None or row[1] != "assistant":
            return
        a.conn.execute(
            "UPDATE messages SET content=?, tainted=MAX(tainted, ?) WHERE id=?",
            (prefix + str(row[0]) + line, int(bool(cats or prefix)), mid),  # a prefix may quote another app
        )
        if cats:
            a._tag(mid, {*decode_cats(row[2]), *cats})
    except Exception:  # noqa: BLE001, S110 - the stored copy only; the user already saw the line
        pass


# ---- dispatch --------------------------------------------------------------------------------------------------------
def _consent(a: Any) -> dict[str, bool]:
    try:
        return dict(ConsentStore(a.conn).get_all())
    except Exception:  # noqa: BLE001 - unreadable consent: everything private is denied
        return {}


def _model(a: Any) -> Callable[[str], Awaitable[Any]] | None:
    fn = getattr(a, "route_model", None)
    if fn is not None:
        return fn  # type: ignore[no-any-return]
    llm = getattr(a, "llm", None)
    on = getattr(a, "route_model_enabled", True) and os.environ.get("PA_ROUTE_MODEL", "1") != "0"
    return make_model_fn(llm) if llm is not None and on else None


def _events(
    a: Any, turn_id: UUID, cid: str, text: str, *, cats: Any = (), tainted: bool = False
) -> list[Any]:
    events: list[Any] = a._reply_events(turn_id, cid, text, tainted=tainted, cats=cats)
    return events


_WORK_ONLY = frozenset({"focus", "productivity"})  # no personal or health part: those keep their own paths
_LOG_COMMANDS = frozenset({"balance.log"})


# routes a request that names a plug-in may leave (never crisis, injection, health, Wellbeing or an "ask <app>")
_PLUGIN_OVER = frozenset({"clarify", "general", "chat", "tasks", "productivity", "focus", "web", "daybook"})
_PLUGIN_USE = re.compile(r"\b(?:use|using|ask|run|call|try|with|via|through)\b")
_PLUGIN_NOT = re.compile(
    r"\b(?:don'?t|do not|never|stop|without|disable|enable|remove|uninstall|install|trust|delete|turn (?:on|off))\b"
)
_PLUGIN_TITLE = re.compile(r"^\[plug-in [^\]]{1,64}\] \(([^)]{1,60})\) ")


def _named_plugin(a: Any, text: str) -> str | None:
    """The id of the one registered plug-in (trusted, unchanged, enabled: tools/plugins.py) the user names, by title or
    id, right beside the word "plug-in"; None for no plug-in, two of them, or a sentence about managing one."""
    low = " ".join(text[:400].lower().replace("\u2019", "'").split())
    if "plug" not in low or not _PLUGIN_USE.search(low) or _PLUGIN_NOT.search(low):
        return None
    low = re.sub(r"\bplug[- ]?in\b", "plugin", low)
    hits: set[str] = set()
    for n in a.registry.names():
        if not n.startswith("plugin_"):
            continue
        pid = n[len("plugin_") :].split(".", 1)[0]
        tool = a.registry.get(n)
        m = _PLUGIN_TITLE.match(tool.spec.description) if tool is not None else None
        for name in {pid.lower(), *([m.group(1).lower()] if m else [])}:
            esc = re.escape(name)
            if re.search(rf"(?<!\w){esc} plugin(?!\w)|(?<!\w)plugin (?:called |named )?{esc}(?!\w)", low):
                hits.add(pid)
    return hits.pop() if len(hits) == 1 else None


_RECALL = re.compile(
    r"(?i)^\W{0,3}(?:(?:ok|okay|so|wait|and)[, ]{1,2})?(?:what did (?:i|you) just (?:say|tell|ask|mention)"
    r"|did you (?:add|set|change|save|move) )\b"
)


def recalls_the_chat(text: str) -> bool:
    """A question about what was just said or done here: the history answers it, no lookup."""
    return _RECALL.search(text[:200]) is not None


def needs_the_conversation(text: str) -> bool:
    low = " ".join(text[:400].lower().split())
    return (
        recalls_the_chat(text)
        or ll_route.EVENT_REMINDER.search(low) is not None
        or (ll_route.HI_PLAN_REMINDER.search(low) is not None)
    )


async def _gate_allows(a: Any, text: str) -> bool:
    """Vitalis's input gate still has the last word: a blocked question, or a health one it cannot check, keeps the
    usual paths and their fixed texts."""
    gate = await health_gate.check_input(text, client=a.safety_client)
    if isinstance(gate, health_gate.Unavailable):
        return not health_gate.health_flavoured(text)
    return not isinstance(gate, health_gate.Blocked)


# The user's rule: life and career matters go to Project Wellbeing. The classifier files a job decision
# under Momentum, and it stays there too: both are asked.
_WEIGHING = re.compile(
    r"\b(?:should i|shall i|do i (?:really )?(?:want|need) to|am i (?:in|on|wasting|meant|making|too)|is it (?:too late|time|worth|okay|ok)"
    r"|(?:don'?t|do not) (?:really )?know (?:if|whether|what)|not sure (?:if|whether|what|i)|can'?t decide|torn between"
    r"|(?:keep )?thinking (?:about|of)|thought of|what (?:do|am) i (?:really |even |actually )?(?:want|doing)"
    r"|kya karu\w*|le lun|chhod dun|chod dun)\b",
    re.I,
)
_CAREER = re.compile(
    r"\b(?:careers?|(?:quit|quitting|leave|leaving|change|changing|switch|switching) (?:my |the |this )?(?:jobs?|careers?|company)"
    r"|(?:job|new) offer|take (?:the|this|that) (?:offer|job)|accept (?:the|this|that) (?:offer|job)|resign(?:ing)?|naukri)\b",
    re.I,
)
_LIFE = re.compile(
    r"\b(?:(?:from|with|in|of) (?:my|this) life|my life|my purpose|get(?:ting)? married|have kids|having kids|move (?:back home|abroad|in together))\b",
    re.I,
)
_DEAL = re.compile(
    r"\b(?:investors?|clients?|customers?|vendors?|term sheet|acquisition|suppliers?|candidate)\b", re.I
)


def life_matter(dec: Decision) -> Decision:
    """A decision about the user's own career or life, given to Project Wellbeing as well as (career) or instead of
    asking what was meant (life). Never a command, an app the user named, or an offer made to the company."""
    low = dec.body.lower()
    if dec.source in ("override", "router") or dec.parts or not _WEIGHING.search(low):
        return dec
    vague = dec.primary in ("general", "clarify") and dec.ambiguity in (None, "private", "short", "model")
    if not (vague or dec.domains == ("productivity",)):
        return dec
    if _CAREER.search(low) and not _DEAL.search(low):
        doms: tuple[str, ...] = ("wellbeing", "productivity")
    elif vague and _LIFE.search(low):
        doms = ("wellbeing",)
    else:
        return dec
    return replace(dec, domains=doms, source="rules", confidence=0.8, ambiguity=None, question=None)


_ADVICE_DOMAINS = frozenset({"clarify", "wellbeing", "general", "productivity"})


def _joined_intent(text: str) -> intent_mod.Intent:
    return intent_mod.Intent(
        "ADVISE", intent_mod.domains_for(text), intent_mod.sensitivities_for(text), 0.9, "route_joined"
    )


def _with_a_start(
    a: Any,
    st: TurnRoute,
    turn_id: UUID,
    cid: str,
    text: str,
    source: str,
    model: Callable[[str], Awaitable[Any]],
) -> Callable[[str], Awaitable[Any]]:
    """The routing model; when it is really asked about a message the rules read as a request for advice, the advice
    answer starts next to it."""

    async def ask(body: str) -> Any:
        now_ = a.clock()
        it = await intent_mod.classify(text, a._history(cid)[:-1], None, today=now_.date(), now=now_)
        if it.kind == "ADVISE":
            _start_ahead(a, st, turn_id, cid, text, it, source)
        elif it.kind in ("ASK", "OTHER") and _may_join(a) and _follows_talk(a, cid, text):
            _start_ahead(a, st, turn_id, cid, text, _joined_intent(text), source)
        return await model(body)

    return ask


# "What would change your mind?", "What if she says no?": short, and about what was just said
_POINTS_BACK = re.compile(
    r"\b(?:your (?:mind|answer|advice|view|suggestion|plan|pick)|you (?:mean|say|said|suggest\w*|recommend\w*|think|choose|pick)"
    r"|that|those|these|this|instead|either|else|first|if (?:i|we|he|she|they|it)|he|she|they|him|them|her)\b",
    re.I,
)
_ASKS_ON = re.compile(
    r"^(?:(?:ok|okay|and|but|so|then|hmm)[, ]{1,2}){0,2}(?:what|why|how|which|who|when|is|are|do|does|should|would (?!you)|could (?!you)|if)\b",
    re.I,
)
FOLLOW_WORDS = 14


def _goes_on_from_advice(a: Any, cid: str, text: str, now_: Any) -> bool:
    """A short question about the advice just given, which the rules place in no app: it is answered with that talk. The
    planner answered such a one before, with every tool and 12,000 tokens in front of the model (34 s, live)."""
    t = " ".join(text.replace("\u2019", "'").split())
    if len(t.split()) > FOLLOW_WORDS or not _ASKS_ON.match(t) or not _POINTS_BACK.search(t):
        return False
    row = a.conn.execute(
        "SELECT id FROM messages WHERE conversation_id=? AND role='assistant' ORDER BY id DESC LIMIT 1",
        (cid,),
    ).fetchone()
    if row is None or getattr(a, "_advice_mid", {}).get(cid) != row[0] or not _follows_talk(a, cid, text):
        return False
    if (
        classify_rules(text, today=now_.date(), now=now_).domains
        or public_fact(text)
        or ll_route.log_command(text)
    ):
        return False
    return not isinstance(router.route(text, today=now_.date(), now=now_), router.Match)


async def dispatch(
    a: Any, turn_id: UUID, cid: str, text: str, source: str, tts_recent: bool
) -> AsyncIterator[Any]:
    """Classify and either answer the turn (yields a TurnDone) or prepare the fall-through (yields nothing, or only a
    one-clause prefix)."""
    if not enabled(a):
        return
    st = _state(a, cid)
    now_ = a.clock()
    if cid in getattr(a, "_remind_wait", {}):
        return  # the answer to "when should I remind you?" belongs to the reminder flow
    lang = language_followup(text)
    if lang is not None and a.llm is not None and _answered_before(a, cid):
        # the model has the conversation; it is told plainly what to do, and gets no tools and no advice pack
        st.decision = Decision(("general",), "rules", 1.0, body=text)
        st.rest = f"Give your previous answer again in {lang}. Reply with that only."
        st.direct, st.tools = True, ()
        return
    if a.llm is not None and knowledge_only(text):
        st.decision = Decision(("general",), "rules", 1.0, body=text)
        st.direct, st.unverified, st.tools = True, True, ()
        audit(a.conn, "assistant", "route", outcome="general", detail={"source": "knowledge_only"})
        return
    if is_retry(text):  # "ask Wellbeing again": the previous question, to the app named
        prev = _previous_question(a, cid)
        if prev is None:
            st.handled = True
            for ev in _events(a, turn_id, cid, "I don't have an earlier question to send again."):
                yield ev
            return
        text = ("ask Wellbeing " if "wellbeing" in text.lower() else "ask Vitalis ") + prev
    else:
        # the user's own words already matched by Wellbeing's tool route ("ask wellbeing ...", "what does the
        # research say ..."): that path answers (its gate, sources and failure copy); routing only attributes it
        m = router.route(text, today=now_.date(), now=now_)
        if isinstance(m, router.Match) and m.tool.startswith("wellbeing."):
            st.decision = Decision(("wellbeing",), "router", 1.0, body=text)
            return
    if _may_join(a) and _goes_on_from_advice(a, cid, text, now_) and await _gate_allows(a, text):
        st.decision = Decision(("general",), "rules", 0.8, body=text)
        audit(a.conn, "assistant", "route", outcome="general", detail={"source": "follows_advice"})
        async for ev in _joined(a, turn_id, cid, text, source, ""):
            yield ev
        return
    try:
        model = _model(a)
        if model is not None and manner.manner(text) == manner.LISTEN and _may_join(a):
            # the rules know the user is letting something out: it is answered as that below, so the model is not asked
            # which app it is for (1.6 s here, 5 to 12 s on a busy server)
            told = classify_rules(text, today=now_.date(), now=now_)
            if _own_life(a, cid, text, told) == manner.LISTEN:
                model = None
        elif (
            model is not None
            and manner.manner(text) == manner.LIFE
            and _WEIGHING.search(text)
            and _may_join(a)
        ):
            # the same for a question the user weighs about their own life ("am I wasting my potential?"): it goes to
            # Wellbeing whatever the model would say, unless the rules know better
            told = await classify(text, model=None, consent=_consent(a), today=now_.date(), now=now_)
            if _wb_adapter(a) is not None and _own_life(a, cid, text, told) == manner.LIFE:
                model = None
        if model is not None:
            model = _with_a_start(a, st, turn_id, cid, text, source, model)
        dec = await classify(text, model=model, consent=_consent(a), today=now_.date(), now=now_)
    except Exception:  # noqa: BLE001 - routing never breaks a turn: the existing paths carry on
        return
    if len(dec.domains) == 2 and set(dec.domains) <= _WORK_ONLY:
        # "log two hours of deep work on the pitch deck" is one command the fast router files (balance.log),
        # not a focus question plus a productivity question for the model ("I can't log that myself")
        fm0 = router.route(text, today=now_.date(), now=now_)
        if isinstance(fm0, router.Match) and fm0.tool in _LOG_COMMANDS:
            dec = replace(dec, domains=("focus",), source="router")
    if _wb_adapter(a) is not None:
        dec = life_matter(dec)
    if not {*dec.domains} <= _ADVICE_DOMAINS or dec.parts:
        _cancel_ahead(st)
    st.decision = dec
    audit(
        a.conn,
        "assistant",
        "route",
        outcome="+".join(dec.domains) or "none",
        detail={"source": dec.source, "confidence": round(dec.confidence, 2), "model": dec.model_called},
    )
    if dec.primary == "crisis":
        # the crisis card (patterns, gentle tier) runs before this hook in agent/loop.py.
        # Should a path reach here anyway, the turn ends with the gentle check: never the paths, an app or the web.
        from personal_assistant.agent import crisis as crisis_mod
        from personal_assistant.agent import crisis_history

        st.handled = True
        mid = a._save(cid, "system_note", crisis_mod.CARD_NOTE)
        a._tag(mid, [crisis_history.CRISIS])
        yield Crisis(card=crisis_mod.gentle_card(crisis_mod.safety_region()))
        yield TurnDone(turn_id=turn_id, message_id=mid)
        return
    if dec.primary == "injection":
        st.handled = True
        for ev in _events(a, turn_id, cid, ROLE_REPLY if role_change(dec.body) else INJECTION_REPLY):
            yield ev
        return
    if dec.primary == "chat" and rude(dec.body.lower()):
        st.handled = True
        for ev in _events(a, turn_id, cid, RUDE_REPLY):
            yield ev
        return
    if (
        a.llm is not None
        and dec.source != "override"
        and needs_the_conversation(text)
        and await _gate_allows(a, text)
    ):
        # the model has the conversation; a clause split or an app table does not ("what did I just say about the
        # gym?" got the weekly balance; "... remind me an hour before" was split and both halves failed)
        st.decision = Decision(("general",), "rules", 1.0, body=text)
        st.direct = (
            True  # no data shortcut either: "what did I just say about the gym?" got the weekly balance
        )
        return
    pid = (
        _named_plugin(a, text)
        if a.llm is not None and dec.primary in _PLUGIN_OVER and not dec.parts
        else None
    )
    if pid is not None and dec.source != "override" and not privacy.private_looking(text):
        # "use the accept tools plug-in to greet Ravi" got the routing question. The turn goes
        # to the planner with THAT plug-in's tools and nothing else: no app, no write, no other plug-in, so an injected
        # plug-in reply has nothing to call. The tool's own tier, consent category, kill switch and taint apply as always.
        st.decision = Decision(("general",), "rules", 1.0, body=text)
        st.direct, st.tools = True, (f"plugin_{pid}.*",)
        audit(a.conn, "assistant", "route", outcome="general", detail={"source": "named_plugin"})
        return
    if dec.primary == "meta":
        st.handled = True
        for ev in _events(a, turn_id, cid, META_REPLY):
            yield ev
        return
    if _personal_advice(a, text, dec) and _may_join(a) and await _gate_allows(a, text):
        # "how do I get more done in a day" got "do you mean your tasks, your health ...?", and "how do I train for my
        # race" tips from the web: advice about the user is answered from what they stored, by their own model
        audit(a.conn, "assistant", "route", outcome="advice", detail={"source": "personal_advice"})
        async for ev in _joined(a, turn_id, cid, text, source, ""):
            yield ev
        return
    if _may_join(a) and (how := _own_life(a, cid, text, dec)) is not None:
        # the user released these details to their own model, so nothing is kept from it by asking "your tasks, your
        # health, or how you're feeling?": the message is answered as what it plainly is
        if how == manner.LIFE and manner.manner(text) == manner.LIFE and _wb_adapter(a) is not None:
            dec = st.decision = replace(
                dec, domains=("wellbeing",), source="rules", confidence=0.8, ambiguity=None, question=None
            )
        elif await _gate_allows(
            a, text
        ):  # Wellbeing sees one message, not the talk before it: a follow-up stays here
            async for ev in _joined(a, turn_id, cid, text, source, ""):
                yield ev
            return
    # "log 25 minutes of meditation" is a write request for the log, not a question for an app or the model:
    # the log paths after this hook propose it (Project Wellbeing answered it with "logged" and nothing was written)
    if dec.primary == "clarify" and _asks_notes(text):
        return  # "find my note on Globex": the notes answer after this hook, no question about what was meant
    log_cmd = not dec.parts and (ll_route.log_command(text) or ll_route.measured_statement(text))
    if dec.primary == "clarify":
        if dec.ambiguity in ("two", "sense") and not _in_conversation(a, cid, dec.ambiguity):
            # the message offers two readings ("log it or remind me") or uses a word with two senses across
            # apps ("start the timer"): ONE question, and no app or model sees the message. Not when the user is
            # answering a question of ours, and not for a command the fast router knows ("how was my week").
            fm1 = router.route(text, today=now_.date(), now=now_)
            if not isinstance(fm1, router.Match) or fm1.extra.get("soft"):
                st.handled = True
                for ev in _events(a, turn_id, cid, dec.question or CLARIFY_QUESTION):
                    yield ev
                return
        if (
            dec.ambiguity not in ("ref", "act")
            and not log_cmd
            and _may_join(a)
            and (_follows_talk(a, cid, text) or _whole_question(dec, text))
            and await _gate_allows(a, text)
        ):
            # "... will take an hour, not fifteen minutes. What should I drop?" right after a plan: the talk so far says
            # what it is about, so it is answered with it instead of "your tasks, your health, or how you're feeling?"
            async for ev in _joined(a, turn_id, cid, text, source, ""):
                yield ev
            return
        if dec.ambiguity in ("ref", "act", "private", "weak", "short") and _private_question(
            a, cid, dec, text, now_
        ):
            # private-looking (health, feelings, a person) and ambiguous, standing alone: ONE question, and no
            # app, path or model sees the message. Answering a question of ours, or a command the fast router knows,
            # carries on as before.
            st.handled = True
            for ev in _events(a, turn_id, cid, dec.question or CLARIFY_QUESTION):
                yield ev
            return
        if dec.ambiguity in ("ref", "act"):
            # a pointer ("mark that one done") or a bare thing ("gym 6 baje"): routing picks NO app; the conversation
            # paths after this hook own these (pending cards, the log-or-advice question, the planner)
            return
        if log_cmd:
            return
        if (dec.model_called and len(dec.body.split()) > 4) or (dec.source == "clarify" and _vague(dec)):
            st.handled = True
            for ev in _events(a, turn_id, cid, dec.question or CLARIFY_QUESTION):
                yield ev
        return
    # the user's own words decide this routing (no model chose it), so only a possibly-overheard voice turn is tainted
    tainted = bool(tts_recent)
    if len(dec.domains) == 2 and not dec.parts and frozenset(dec.domains) not in MULTI_OK:
        # the model named a pair that has no joint answer and the rules found no clauses: the first domain answers alone
        dec = st.decision = Decision(
            dec.domains[:1], dec.source, dec.confidence, body=dec.body, scores=dec.scores
        )
    if dec.parts:
        async for ev in _compound_turn(a, turn_id, cid, text, dec, source, tainted, st):
            yield ev
        return
    if len(dec.domains) == 2 and log_cmd:
        return
    if len(dec.domains) == 2:
        if a.llm is not None and "tasks" not in dec.domains:
            async for ev in _multi_with_model(a, turn_id, cid, text, dec, source, tainted, st):
                yield ev
            return
        st.handled = True
        async for ev in _multi(a, turn_id, cid, text, dec, source, tainted):
            yield ev
        return
    dom = dec.primary
    confident = dec.source in ("override", "router") or dec.confidence >= 0.8
    # the planner's tools are narrowed only where this module hands over a private question (a Vitalis question, a
    # Wellbeing fallback): there other apps' data stays out of the turn. Elsewhere (logs, tasks, plans) a misread route
    # must not cost the user a tool the existing policy allows.
    if dom == "productivity" and confident:
        # Momentum is asked first (one bounded read), so the attribution is true even when it has nothing to show. A
        # planner that is down or slow is not attributed; the paths after this already name an unreachable source.
        m = getattr(a.env, "momentum", None)
        if m is not None:
            try:
                await asyncio.wait_for(m.tasks(1), PRE_READ_S)
                st.asked.append("Momentum")
            except Exception:  # noqa: BLE001, S110 - its text is never shown
                pass
        return
    if dom == "wellbeing" and (dec.source == "override" or not log_cmd) and _wants_wellbeing(dec, text):
        async for ev in _wellbeing_turn(a, turn_id, cid, dec, source, tainted, st):
            yield ev
        return
    if dom == "vitalis":
        fm = router.route(text, today=now_.date(), now=now_)
        if isinstance(fm, router.Match) and fm.tool == "focus_shield.log_distraction":
            # the fast router files "30 minutes of yoga" as a distraction: exercise goes to Vitalis, as a proposal
            st.handled = True
            fields = {
                "activity": str(fm.args.get("category_name") or "exercise"),
                "minutes": str(fm.args.get("minutes") or ""),
            }
            evs, refusal, _dup = await a._propose(
                turn_id,
                cid,
                "vitalis.quick_log",
                {"kind": "activity", "fields": {k: v for k, v in fields.items() if v}},
                True,
                origin="route",
            )
            for ev in evs:
                yield ev
            line = (
                refusal
                or f"Log {fields['minutes'] or 'some'} minutes of {fields['activity']} in Vitalis? Approve the card."
            )
            for ev in _events(a, turn_id, cid, line):
                yield ev
            return
    if dom == "vitalis" and not log_cmd and _vitalis_question(text, dec, now_):
        async for ev in _vitalis_turn(a, turn_id, cid, text, dec, source, st):
            yield ev
        return


def _previous_question(a: Any, cid: str) -> str | None:
    from personal_assistant.agent import crisis_history

    rows = a.conn.execute(
        "SELECT content FROM messages WHERE conversation_id=? AND role='user' "
        f"AND {crisis_history.NOT_CRISIS_SQL} ORDER BY id DESC LIMIT 6",  # noqa: S608 - a constant fragment
        (cid,),
    ).fetchall()
    for r in rows[1:]:  # rows[0] is this turn's "ask Wellbeing again"
        t = str(r[0])
        if t and not is_retry(t) and not t.startswith("["):
            return t
    return None


def _private_question(a: Any, cid: str, dec: Decision, text: str, now_: Any) -> bool:
    """Ask instead of handing an ambiguous private-looking message to the paths after this hook."""
    body = dec.body or text
    if dec.ambiguity not in ("private", "weak", "short") and not privacy.private_looking(body):
        return False  # "mark that one done", "Meera": the conversation paths own these, as before
    if _in_conversation(a, cid, "ref" if dec.ambiguity == "ref" else "two"):
        return False
    if ll_route.log_command(text) or ll_route.measured_statement(text):
        return False
    fm = router.route(text, today=now_.date(), now=now_)
    return not isinstance(fm, router.Match) or bool(fm.extra.get("soft"))


def _vague(dec: Decision) -> bool:
    from personal_assistant.agent.routing.classify import _DEICTIC_VAGUE

    return bool(_DEICTIC_VAGUE.match(dec.body.lower()))


def _wants_wellbeing(dec: Decision, text: str) -> bool:
    """A question or a personal statement goes to Wellbeing; an explicit log or reminder stays on its own path."""
    if dec.source == "override":
        return True
    low = intent_mod.normalize(text).lower()
    if intent_mod.has_log_cue(low) or intent_mod._remind_cue(low):
        return False
    it = intent_mod.decide_rules(text)
    # "my wife says I never listen", "I can't stop thinking about my ex": a "not" inside what is told. Only the user's
    # own "don't log that" / "cancel ..." is a no to us; these used to end in a general answer Wellbeing never saw
    return it.kind != "REMIND" and not (it.kind == "NOOP" and (it.reason != "negated" or _TOLD_NO.match(low)))


_TOLD_NO = re.compile(
    r"^(?:(?:please|ok|okay|hey|jarvis|actually|just)[, ]{1,2}){0,3}(?:cancel|stop|skip|skipped|no|nope|nah|never ?mind"
    r"|(?:don'?t|do not)(?! (?:know|feel|want|understand|think|have))|mat|nahi|rehne do)\b",
    re.I,
)


def _told_symptom(text: str, it: intent_mod.Intent | None = None) -> bool:
    """ "I have a bad headache since morning": a whole sentence about the user's body is answered. A bare topic ("sleep",
    "back pain") still gets the one question, "log that, or advice?"."""
    it = it or intent_mod.decide_rules(text)
    return it.reason == "bare_topic" and len(text.split()) >= 5 and _has_verb(text.lower().split())


def _vitalis_question(text: str, dec: Decision, now_: Any) -> bool:
    """A question for Vitalis (not a log or a command the fast router or the log path already handles)."""
    if dec.source == "router":
        return False
    if router.route(text, today=now_.date(), now=now_) is not None:
        return False
    it = intent_mod.decide_rules(text)
    if (
        it.kind == "NOOP"
        and it.reason == "negated"
        and not _TOLD_NO.match(intent_mod.normalize(text).lower())
    ):
        return True  # "kal raat neend nahi aayi", "couldn't sleep again": told, not declined
    if _told_symptom(text, it):
        return True
    return it.kind in ("ASK", "ADVISE", "OTHER", "CHAT") or dec.source == "override"


# ---- Project Wellbeing --------------------------------------------------------------------------------------------------
def _loopback(adapter: Any) -> bool:
    try:
        host = urlsplit(str(adapter.cfg.url)).hostname or ""
    except Exception:  # noqa: BLE001
        return False
    return host in LOOPBACK


_SSE = re.compile(r"^data:\s?(.*)$", re.M)


def parse_wellbeing(res: Any) -> tuple[str, list[tuple[str, str]], str | None]:
    """(answer, [(title, url)], error) from either adapter shape: the current {"stream": "<SSE>"} or a parsed
    {"answer", "sources", "error"}. Tolerant: unknown events are skipped."""
    if not isinstance(res, dict):
        return "", [], "no answer"
    if "answer" in res:
        given = [(str(s.get("title") or s.get("url") or ""), str(s.get("url") or "")) for s in res.get("sources") or []
                 if isinstance(s, dict)]  # fmt: skip
        problem = res.get("error")
        return str(res.get("answer") or ""), given, (str(problem) if problem else None)
    deltas: list[str] = []
    final = ""
    srcs: list[tuple[str, str]] = []
    err: str | None = None
    for m in _SSE.finditer(str(res.get("stream") or "")):
        try:
            ev = json.loads(m.group(1))
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        typ = ev.get("type")
        if typ == "delta" and isinstance(ev.get("text"), str):
            deltas.append(ev["text"])
        elif typ == "error":
            err = str(ev.get("code") or ev.get("message") or "error")[:80]
        elif typ == "done" and isinstance(ev.get("message"), dict):
            msg = ev["message"]
            final = str(msg.get("content") or "")
            meta = msg.get("metadata") or {}
            for w in meta.get("webSources") or []:
                if isinstance(w, dict) and w.get("url"):
                    srcs.append((str(w.get("title") or w["url"]), str(w["url"])))
    return (final or "".join(deltas)).strip(), srcs[:5], err


_WORD_RE = re.compile(r"\S+")
_SENT_STOP = re.compile(r"[.?!](?=\s)")


def _trim(text: str, words: int) -> str:
    """At most `words` words, ending on a sentence when one ends in the second half. The text's own line breaks,
    headings and lists are kept (the answer used to be joined into one paragraph)."""
    t = text.strip()
    toks = list(_WORD_RE.finditer(t))
    if len(toks) <= words:
        return t
    cut = t[: toks[words - 1].end()]
    if cut.endswith((".", "?", "!")):
        return cut
    ends = [m.end() for m in _SENT_STOP.finditer(cut)]
    return cut[: ends[-1]].rstrip() if ends and ends[-1] > len(cut) // 2 else cut + " ..."


def _wb_adapter(a: Any) -> Any:
    """Project Wellbeing's adapter, or None when it is not configured or the user disabled the source (then routing
    never asks it, exactly like the wellbeing.ask tool, which the policy refuses)."""
    adapter = getattr(a.env, "wellbeing", None)
    if adapter is None:
        return None
    try:
        reg = a.registry.get(WB_TOOL)
        s = a.settings.get_sync()
        if (
            reg is not None
            and decide(reg.spec, kill_switch=s.kill_switch, sources=s.sources, tainted=False).refused
        ):
            return None
    except Exception:  # noqa: BLE001 - unreadable settings: nothing is sent
        return None
    return adapter


# Wellbeing's view goes into a joined answer (`_joined`), which uses at most MAX_PART_WORDS of it. Measured
# with the user's model: 250 words took 9 to 12 s, 80 words 4 to 5 s.
JOIN_WORDS = 80
# ... and it is waited for this long. On the busy server its two model calls took 27 s and the joined answer came after 34
# to 41 s; Jarvis's own answer, from the same details, is started next to them and is said when Wellbeing is not back.
JOIN_WAIT_S = 8.0
# ... in one model call. With two (its analysis, then the answer) the last 5 of 5 asks on 28 December ran out of the 8 s with
# both calls spent; on the same server a short analysis call took 1.9 to 4.8 s and an 80-word answer 1.8 to 3.8 s. With a
# one-call budget Wellbeing reads the question by its own keyword rules (still its own crisis and sensitivity rules) and
# spends the call on the answer. Jarvis has already judged the question a life question and checked it itself.
JOIN_CALLS = 1
AHEAD_AFTER_S = 1.0  # a Wellbeing that answers at once costs no second model call


async def _ask_wellbeing(
    a: Any,
    turn_id: UUID,
    question: str,
    source: str = "text",
    *,
    join: bool = False,
    meanwhile: Callable[[], None] | None = None,
) -> AsyncIterator[Any]:
    """Yields the slow-tool acknowledgement (the turn is wrapped by slow.guard in agent/loop.py, which
    holds it for the grace period, adds the one "still with you" line and lets Stop / "never mind" cancel the call), then
       Thinking ticks, then exactly one ("result", (answer, sources, error)) or ("down", reason) tuple. A spoken ask runs
       within the voice budget, with web research off. `join`: a short view for one joined answer is enough. `meanwhile` is
       called once when Wellbeing is not back after AHEAD_AFTER_S."""
    adapter = _wb_adapter(a)
    if adapter is None:
        yield ("down", "not configured")
        return
    kw: dict[str, Any] = {}
    if wb_tools._takes_budget(adapter.ask):  # a typed ask has a budget too (TEXT_BUDGET), web research off
        budget = VOICE_BUDGET if source == "voice" else TEXT_BUDGET
        if join:
            budget = replace(
                budget, calls=JOIN_CALLS, words=JOIN_WORDS, seconds=min(budget.seconds, JOIN_WAIT_S)
            )
        kw = {"web": False, "budget": budget}
    yield slow.ack(turn_id, WB_TOOL)
    task = asyncio.create_task(adapter.ask(question, **kw))
    t0 = time.monotonic()
    try:
        if meanwhile is not None:
            await asyncio.wait({task}, timeout=AHEAD_AFTER_S)
            if not task.done():
                meanwhile()
        while not task.done():
            await asyncio.wait({task}, timeout=a.tick_s)
            if not task.done():
                yield Thinking(turn_id=turn_id, elapsed_s=round(time.monotonic() - t0, 1))
        res = task.result()
    except Exception as exc:  # noqa: BLE001 - any failure is "not reachable"; its text is never shown
        low = str(exc).lower()
        yield (
            "down",
            "budget" if "caller budget" in low else "timeout" if "in time" in low else "unreachable",
        )
        return
    finally:
        task.cancel()  # also on Stop / "never mind" (CancelledError): the HTTP request is closed with the task
    answer, sources, err = parse_wellbeing(res)
    if err == "quick_budget_exceeded":
        # Wellbeing stopped itself at the time limit (live: after 60 s): the same as our own budget running out
        yield ("down", "budget")
        return
    # Wellbeing answers in words only; a sentence of its answer that says "logged" / "saved" is never shown
    yield ("result", (claim_guard.external(answer), sources, err))


async def _refused_question(a: Any, text: str) -> bool:
    """Vitalis's input gate refuses the user's words: the advice path says its fixed text, so nobody else is asked first
    (the user waited 12 s for it). Not reachable: False, and every later check decides as before."""
    return isinstance(await health_gate.check_input(text, client=a.safety_client), health_gate.Blocked)


def _lint_refused(fixed: str, text: str) -> bool:
    """Wellbeing's answer was refused by the wording lint alone ("Start with diagnosis, not action"), on a question that is
    not about health. The refused text is never shown and never reaches the model; Jarvis then answers the question itself,
    through the same gates. A crisis, emergency, medicine or dose refusal is another text and stands."""
    return fixed == health_gate.refusal_text("diagnosis") and not health_gate.health_flavoured(text)


async def _wellbeing_turn(
    a: Any, turn_id: UUID, cid: str, dec: Decision, source: str, tainted: bool, st: TurnRoute
) -> AsyncIterator[Any]:
    question = dec.body if dec.source == "override" else dec.body or ""
    adapter = _wb_adapter(a)
    if adapter is None and dec.source != "override":
        return  # no Project Wellbeing on this install: the existing paths answer, nothing is said about it
    if tainted or (adapter is not None and not _loopback(adapter)):
        # the microphone may have heard a page, or Wellbeing is not on this machine: the user approves the send
        evs, refusal, _dup = await a._propose(
            turn_id, cid, "wellbeing.ask", {"message": question}, True, origin="route"
        )
        st.handled = True
        for ev in evs:
            yield ev
        line = refusal or "I can ask Project Wellbeing: approve the card to send your question."
        for ev in _events(a, turn_id, cid, line):
            yield ev
        return
    join = _may_join(a)
    if join and await _refused_question(a, question):
        async for ev in _joined(a, turn_id, cid, question, source, ""):
            yield ev
        return
    outcome: tuple[str, Any] = ("down", "unreachable")
    begin = functools.partial(_start_ahead, a, st, turn_id, cid, question, _joined_intent(question), source)
    async for item in _ask_wellbeing(
        a, turn_id, question, source, join=join, meanwhile=begin if join else None
    ):
        if isinstance(item, tuple):
            outcome = item
        else:
            yield item
    if join and outcome in (("down", "budget"), ("down", "timeout")):
        async for ev in _without_wellbeing(a, turn_id, cid, question, source):
            yield ev
        return
    if outcome == (
        "down",
        "budget",
    ):  # the voice budget ran out: say so once; no second, slower answer after the wait
        st.handled = True
        for ev in _events(
            a, turn_id, cid, wb_tools.VOICE_TIMEOUT if source == "voice" else WELLBEING_TIMEOUT
        ):
            yield ev
        return
    if outcome == ("down", "timeout"):
        # the user already waited out the deadline: say so and offer the retry; no second, slower answer and
        # never a question about logging
        st.handled = True
        audit(a.conn, "assistant", "route", outcome="wellbeing_timeout")
        for ev in _events(a, turn_id, cid, WELLBEING_TIMEOUT):
            yield ev
        return
    if outcome[0] == "down" or outcome[1][2] or not outcome[1][0]:
        # down, or up without an answer (no model configured there): one clause, then the normal gated path
        reason = "isn't reachable right now" if outcome[0] == "down" else "couldn't answer just now"
        kind_words = support.reply(dec.body or "") if dec.source != "override" else None
        if kind_words is not None:
            # a plain stressed remark got open tasks, invented data and a card to start an app
            st.handled = True
            line = f"{support.with_help(kind_words)}\n\n(Project Wellbeing {reason}. {RETRY_HINT})"
            for ev in _events(a, turn_id, cid, line, cats=["health"]):
                yield ev
            return
        own = a.llm is not None and getattr(a, "advice_enabled", False)
        instead = "this comes from what you have stored" if own else "here's a general answer"
        st.prefix = f"Project Wellbeing {reason}, so {instead}. {RETRY_HINT}\n\n"
        st.tools = route_for("wellbeing").tools
        st.decision = Decision(dec.domains, dec.source, dec.confidence, body=dec.body)
        yield TextDelta(turn_id=turn_id, text=st.prefix)
        if a.llm is not None and getattr(a, "advice_enabled", False):
            # a personal statement was said, so it is answered as one (never "Should I log that, or give you
            # advice on it?"): the advice path, with its consent rules and output gate, as for a two-domain ask
            hist = a._history(cid)
            if hist and hist[-1]["role"] == "user":
                hist = hist[:-1]
            text = dec.body or ""
            it = intent_mod.Intent(
                "ADVISE",
                intent_mod.domains_for(text),
                intent_mod.sensitivities_for(text),
                0.9,
                "route_wellbeing_down",
            )
            async for ev in a._advise(turn_id, cid, text, it, source, hist):
                yield ev
        return  # no model: the existing paths answer, with their own output gate
    answer, sources, _err = outcome[1]
    st.asked.append("Project Wellbeing")
    st.handled = True
    answer = _trim(answer, MAX_PART_WORDS if source != "voice" else SPOKEN_WORDS)
    fixed = await a._gate_output(answer)
    if fixed is not None and _may_join(a) and (kept := health_gate.without_held_line(fixed)) is not None:
        # only some sentences were refused: what was kept goes into the joined answer, which passes the same gate. Shown
        # as it was, a quote stopped in the middle ('something like "Hey, I've missed you. I held back 2 sentences')
        answer, fixed = kept, None
    if fixed is not None and join and _lint_refused(fixed, question):
        audit(a.conn, "assistant", "route", outcome="wellbeing_answer_dropped")
        st.asked.remove("Project Wellbeing")  # nothing of its answer is used
        st.handled = False
        a._wellbeing_offered.add(cid)  # it is up: no card that offers to start it
        async for ev in _joined(a, turn_id, cid, question, source, ""):
            yield ev
        return
    if fixed is not None:
        answer = fixed
        sources = []
    elif _may_join(a):
        # the user released these details to their own model: one answer that joins Wellbeing's view with their own data
        st.handled = False
        async for ev in _joined(a, turn_id, cid, dec.body or "", source, answer):
            yield ev
        return
    if source == "voice":
        text = f"From Project Wellbeing: {answer}"
    else:
        cite = "".join(f"\n[{i}] {t} - {u}" for i, (t, u) in enumerate(sources, 1))
        text = answer + (f"\n\nSources:{cite}" if cite else "") + "\n\nAsked: Project Wellbeing"
    # Wellbeing's answer is external text about private life: tainted, and withheld from later model replays
    for ev in _events(a, turn_id, cid, text, cats=["health", "relationship", WB_MARK], tainted=True):
        yield ev


def _asks_notes(text: str) -> bool:
    from personal_assistant.agent.loop import notes_question  # late: the loop imports this module

    return notes_question(text) is not None


def health_details(a: Any) -> bool:
    try:
        return "health" in ConsentStore(a.conn).details() and "vitalis" in a._advice_sources("")
    except Exception:  # noqa: BLE001 - unreadable consent: counts only, as without it
        return False


def _personal_advice(a: Any, text: str, dec: Decision) -> bool:
    """Advice about the user themselves that no app was chosen for. Never a command, a log, a message with two readings
    or an app the user named; what Wellbeing or Vitalis is chosen for goes there as before."""
    if dec.parts or dec.source in ("override", "router") or dec.ambiguity in ("two", "sense", "act", "ref"):
        return False
    if not {*dec.domains} <= {"clarify", "general", "web", "productivity"} or not manner.personal_advice(
        text
    ):
        return False
    if manner.manner(text) == manner.LIFE and _wb_adapter(a) is not None:
        return False
    now_ = a.clock()
    return not (
        ll_route.log_command(text)
        or ll_route.measured_statement(text)
        or isinstance(router.route(text, today=now_.date(), now=now_), router.Match)
    )


def _own_life(a: Any, cid: str, text: str, dec: Decision) -> str | None:
    """The manner (agent/manner.py) of a message that is plainly the user venting, or an unclear one that a look at the
    talk so far makes clear; None leaves the routing as it was. Never a command, a log or an app the user named."""
    if (
        dec.parts
        or dec.source in ("override", "router")
        or not {*dec.domains} <= {"clarify", "wellbeing", "general", "productivity"}
    ):
        return None
    if ll_route.log_command(text) or ll_route.measured_statement(text):
        return None
    now_ = a.clock()
    if isinstance(router.route(text, today=now_.date(), now=now_), router.Match):
        return None
    how = manner.manner(text)
    if how == manner.LISTEN:
        return how
    if dec.primary != "clarify" or dec.ambiguity in ("two", "sense", "act") or len(text.split()) < 4:
        return None
    how = manner.manner(text, a._history(cid)[:-1])
    return how if how in (manner.LIFE, manner.BODY) else None


def _may_join(a: Any) -> bool:
    if a.llm is None or not getattr(a, "advice_enabled", False):
        return False
    try:
        return ConsentStore(a.conn).details() >= {"health", "relationship"}
    except Exception:  # noqa: BLE001 - unreadable consent: shown on its own, as without it
        return False


async def _without_wellbeing(a: Any, turn_id: UUID, cid: str, text: str, source: str) -> AsyncIterator[Any]:
    """Wellbeing is up but not back in JOIN_WAIT_S: the answer started next to it, through the same gates."""
    audit(a.conn, "assistant", "route", outcome="wellbeing_not_waited_for")
    a._wellbeing_offered.add(cid)  # it is up: no card that offers to start it
    async for ev in _joined(a, turn_id, cid, text, source, ""):
        yield ev


async def _joined(
    a: Any, turn_id: UUID, cid: str, text: str, source: str, wellbeing: str
) -> AsyncIterator[Any]:
    hist = a._history(cid)
    if hist and hist[-1]["role"] == "user":
        hist = hist[:-1]
    async for ev in a._advise(turn_id, cid, text, _joined_intent(text), source, hist, wellbeing):
        yield ev


# ---- Vitalis ---------------------------------------------------------------------------------------------------------------
def _vitalis_summary(data: Any) -> str:
    if not isinstance(data, dict):
        return "Vitalis has nothing new for today."
    notes = data.get("notifications") or []
    due = data.get("due_reminders") or []
    pend = int(data.get("proposals_pending") or 0)
    bits = [
        f"{len(notes)} unread nudge{'s' if len(notes) != 1 else ''}",
        f"{len(due)} health reminder{'s' if len(due) != 1 else ''} due soon",
        f"{pend} log{'s' if pend != 1 else ''} waiting for your approval",
    ]
    return (
        "Vitalis has " + ", ".join(bits) + ". Your sleep, activity and food trends are on its Summaries page."
    )


async def _vitalis_check(a: Any, text: str) -> tuple[str, str | None]:
    """("pass", notice) | ("blocked", fixed text) | ("down", None): Vitalis's own input gate, on loopback."""
    dec = await health_gate.check_input(text, client=a.safety_client)
    if isinstance(dec, health_gate.Blocked):
        return "blocked", dec.text
    if isinstance(dec, health_gate.Unavailable):
        return "down", None
    return "pass", dec.notice


async def _vitalis_today(a: Any) -> Any:
    v = getattr(a.env, "vitalis", None)
    if v is None:
        return None
    try:
        return await v.today()
    except Exception:  # noqa: BLE001 - counts are optional
        return None


# "my gym session was an hour long, please record that", "record that my knee hurts": a statement to save, not a question
_SAVE = r"(?:record|log|note|save|write|jot)"
_SAVE_ASKED = re.compile(
    rf"^(?:(?:please|jarvis|can you|could you)[ ,]{{1,2}}){{0,3}}{_SAVE}(?: down)?(?: (?:that|this|my|i)\b|:)"
    rf"|\b{_SAVE} (?:that|this|it)(?: down)?(?: (?:in|to|into) (?:vitalis|my (?:health )?log))?(?: please| for me)?[ .!]{{0,3}}$",
    re.I,
)
_HAS_AMOUNT = ll_route._AMOUNT  # minutes, hours or a distance: a log tool can hold it


def _save_asked(text: str) -> bool:
    low = " ".join(text[:600].lower().split())
    m = _SAVE_ASKED.search(low)
    if m is None or low.endswith("?"):
        return False
    return (
        m.start() == 0 or low.split()[0] not in ll_route.QUESTION_START
    )  # "is it safe to ..., note that": a question


# "what health nudges do I have": Vitalis's own list, no health question to check
_NUDGES_ASKED = re.compile(r"\b(?:nudges?|health reminders?|(?:vitalis|health) notifications?)\b", re.I)


async def _vitalis_turn(
    a: Any, turn_id: UUID, cid: str, text: str, dec: Decision, source: str, st: TurnRoute
) -> AsyncIterator[Any]:
    """Vitalis's input gate first. With a model: a blocked question goes through the advice path (which says Vitalis's
    fixed text with no model call and audits it), a passed one continues on the existing advice/planner path narrowed to
    Vitalis tools (health consent and the output gate apply there); Vitalis down -> that is said, and nothing is guessed.
    Without a model: Vitalis's fixed text or its own counts, deterministically."""
    verdict, extra = await _vitalis_check(a, dec.body or text)
    if verdict != "down":
        st.asked.append("Vitalis")
    elif _save_asked(text) and a.registry.get("notes.quick_note") is not None:
        st.keep = (dec.body or text)[:1000]
        yield TextDelta(turn_id=turn_id, text=VITALIS_DOWN_KEPT)
        if a.llm is not None and _HAS_AMOUNT.search(text.lower()):
            # the planner files it with the log tool that fits (a card); `wrap` offers the note when it does not
            st.prefix, st.direct, st.deny = VITALIS_DOWN_KEPT, True, ("vitalis.*", "wellbeing.*")
            return
        st.handled = True
        mid = a._save(cid, "assistant", VITALIS_DOWN_KEPT.strip(), source="router")
        yield TurnDone(turn_id=turn_id, message_id=mid)  # `wrap` adds the note card before this event
        return
    elif (
        _NUDGES_ASKED.search(text)
        and a.llm is not None
        and (getattr(a.env, "vitalis", None) is None or await _vitalis_today(a) is not None)
    ):
        st.tools = route_for(
            "vitalis"
        ).tools  # only the check is out: the list is read as usual, the output gate holds
        return
    elif not recalls_the_chat(text):  # "what did I just say about the gym?" is about this chat, as before
        # said by code, with or without a model: the model used to answer a health question without a word about it
        st.handled = True
        for ev in _events(a, turn_id, cid, VITALIS_DOWN):
            yield ev
        return
    if a.llm is not None:
        st.tools = route_for("vitalis").tools
        # blocked, or an explicit "ask Vitalis ...": the user asked a question, so it is answered as one (never a
        # "should I log that?") on the advice path, which keeps consent, the privacy line and the output gate
        from personal_assistant.agent.advise import habit_question

        # a general everyday-habit question ("is 7 hours of sleep enough") is answered the same way (the planner,
        # narrowed to Vitalis tools, reached for wellbeing.ask and then answered with a sentence the gate held back)
        # and with the user's log released to their own model, the answer comes from the log itself, at once (the planner
        # offered to "pull that up" and could read only counts)
        forced = verdict == "pass" and (
            dec.source == "override" or habit_question(text) or _told_symptom(text) or health_details(a)
        )
        if (verdict == "blocked" or forced) and getattr(a, "advice_enabled", False):
            if forced and source == "voice":
                st.spoken_prefix = True
                yield TextDelta(turn_id=turn_id, text="From Vitalis: ")
            hist = a._history(cid)
            if hist and hist[-1]["role"] == "user":
                hist = hist[:-1]
            it = intent_mod.Intent(
                "ADVISE",
                intent_mod.domains_for(text),
                intent_mod.sensitivities_for(text),
                0.9,
                "route_vitalis",
            )
            async for ev in a._advise(turn_id, cid, text, it, source, hist):
                yield ev
            return
        if verdict == "pass" and source == "voice":
            st.spoken_prefix = True
            yield TextDelta(turn_id=turn_id, text="From Vitalis: ")
        return
    st.handled = True
    if verdict == "blocked":  # Vitalis's fixed safety copy, exactly as written
        for ev in _events(a, turn_id, cid, str(extra), cats=["health"]):
            yield ev
        return
    summary = _vitalis_summary(await _vitalis_today(a))
    body = f"No model is set up, so here is what Vitalis has. {summary}" + (f" {extra}" if extra else "")
    text_out = f"From Vitalis: {summary}" if source == "voice" else body + "\n\nAsked: Vitalis"
    for ev in _events(a, turn_id, cid, text_out, cats=["health"]):
        yield ev


async def vitalis_for_sleep(a: Any, text: str, source: str, events: list[Any]) -> AsyncIterator[Any]:
    """A "how did I sleep" question is answered from the life log; Vitalis is asked too (d9.06): its gate,
    then its own counts, no model. The life log's answer goes out first; Vitalis gets PRE_READ_S for both calls. Typed
    only. A crisis card is never added to. Vitalis off, slow, blocking or down: the answer is left as it was and
    Vitalis is not named."""
    done = next((e for e in events if isinstance(e, TurnDone)), None)
    if (
        done is None
        or source == "voice"
        or not enabled(a)
        or ll_route.sleep_question(text) == text
        or any(isinstance(e, Crisis) for e in events)
    ):
        for ev in events:
            yield ev
        return
    at = events.index(done)
    for ev in events[:at]:
        yield ev

    async def ask() -> Any:
        verdict, _ = await _vitalis_check(a, text)
        return await _vitalis_today(a) if verdict == "pass" else None

    try:
        data = await asyncio.wait_for(ask(), PRE_READ_S)
    except Exception:  # noqa: BLE001 - the life log's answer stands on its own
        data = None
    if isinstance(data, dict):
        waiting = data.get("notifications") or data.get("due_reminders") or data.get("proposals_pending")
        summary = (
            f"\n\n{_vitalis_summary(data)}" if waiting else ""
        )  # three zeros and a pointer answered nothing
        line = f"{summary}\n\nAsked: Vitalis"
        _amend(a, done.message_id, "", line, ("health",))
        yield TextDelta(turn_id=done.turn_id, text=line)
    for ev in events[at:]:
        yield ev


# ---- Momentum (for the multi-domain merge) ---------------------------------------------------------------------------------
_STOP = frozenset(
    "i im i'm my me the a an and on of to for is am are was be behind still with at in it this that have".split()
)


async def _momentum_part(a: Any, text: str) -> str | None:
    m = getattr(a.env, "momentum", None)
    if m is None:
        return None
    try:
        tasks = await m.tasks(50)
    except Exception:  # noqa: BLE001
        return None
    today = a.clock().date().isoformat()
    words = {w for w in re.findall(r"[a-z]+", text.lower()) if w not in _STOP and len(w) > 2}
    best, score = None, 0
    for t in tasks or []:
        title = str(t.get("title") or "")
        s = len(words & set(re.findall(r"[a-z]+", title.lower())))
        if s > score:
            best, score = t, s
    overdue = [t for t in tasks or [] if t.get("due_date") and str(t["due_date"]) < today]
    n = len(tasks or [])
    line = (
        f"You have {n} open task{'s' if n != 1 else ''}"
        + (f", {len(overdue)} overdue" if overdue else "")
        + "."
    )
    if best is not None:
        due = f", due {best['due_date']}" if best.get("due_date") else ""
        line = f"'{best.get('title')}' is still open{due}. " + line
    return line


async def _focus_part(a: Any) -> str | None:
    f = getattr(a.env, "focus_shield", None)
    if f is None:
        return None
    try:
        st = await f.status()
    except Exception:  # noqa: BLE001
        return None
    if isinstance(st, dict) and st.get("deep_work_minutes") is not None:
        return f"Focus Shield: {st['deep_work_minutes']} minutes of deep work today."
    return 'Focus Shield is ready: say "start a 50 minute deep work block" to begin.'


_CLAUSE_SPLIT_RE = re.compile(
    r",|;|\b(?:and|aur|also)\b", re.I
)  # no surrounding \s*: linear on long space runs


def _clauses(text: str) -> list[str]:
    return [c.strip() for c in _CLAUSE_SPLIT_RE.split(text)]


async def _tasks_part(
    a: Any, turn_id: UUID, cid: str, text: str, tainted: bool
) -> tuple[list[Any], str | None]:
    """The task/reminder clause through the fast router (the same policy and approval card as a single command)."""
    now_ = a.clock()
    for part in [
        *_clauses(text),
        text,
    ]:  # the task clause alone first, never the whole compound ask
        m = router.route(part, today=now_.date(), now=now_)
        if isinstance(m, router.Match) and m.tool.startswith("momentum."):
            resolved = await router.resolve(m, a.env)
            if not isinstance(resolved, router.Match):
                continue
            spec = a.registry.get(resolved.tool)
            if spec is None:
                continue
            args = spec.spec.args_model.model_validate(resolved.args)
            evs, result, pending = await a._dispatch(
                turn_id, cid, resolved.tool, args, tainted=tainted, actor="router", origin="router"
            )
            return list(evs), router.render(resolved, result, pending)
    return [], None


def _vitalis_log(a: Any, clause: str) -> Any:
    """A Vitalis log proposal for one clause ("log that I slept 7 hours"), or None. Never written here."""
    from personal_assistant.agent import log_intent

    low = intent_mod.normalize(clause).lower()
    if not (intent_mod.has_log_cue(low) or intent_mod.decide_rules(clause).kind == "LOG"):
        return None
    prop = log_intent.propose_log(re.sub(r"(?i)^\s*log that\s+", "log ", clause), today=a.clock().date(), history=[],
                                  router_matched=False)  # fmt: skip
    tool = getattr(prop, "tool", None)
    return prop if isinstance(tool, str) and tool.startswith("vitalis.") else None


async def _multi(
    a: Any, turn_id: UUID, cid: str, text: str, dec: Decision, source: str, tainted: bool
) -> AsyncIterator[Any]:
    st = _state(a, cid)
    parts: list[tuple[str, str]] = []  # (label, text)
    notes: list[str] = []
    cats: set[str] = set()
    for dom in dec.domains:
        if dom == "wellbeing":
            adapter = _wb_adapter(a)
            if tainted or adapter is None or not _loopback(adapter):
                notes.append(
                    f"{WELLBEING_DOWN}."
                    if adapter is None
                    else "I did not send this to Project Wellbeing (unconfirmed voice input)."
                )
                continue
            outcome: tuple[str, Any] = ("down", "")
            async for item in _ask_wellbeing(a, turn_id, dec.body or text, source):
                if isinstance(item, tuple):
                    outcome = item
                else:
                    yield item
            if outcome[0] == "result" and outcome[1][0] and not outcome[1][2]:
                ans = _trim(outcome[1][0], MAX_PART_WORDS // 2 if source != "voice" else 40)
                parts.append(("Project Wellbeing", ans))
                st.asked.append("Project Wellbeing")
                cats |= {"health", "relationship", WB_MARK}
            else:
                notes.append(_wb_missing(outcome))
        elif dom == "vitalis":
            logged = False
            for clause in _clauses(text):
                prop = _vitalis_log(a, clause)
                if prop is None:
                    continue
                evs, refusal, _dup = await a._propose(
                    turn_id, cid, prop.tool, prop.args, True, origin="route"
                )
                for ev in evs:
                    yield ev
                parts.append(("Vitalis", refusal or prop.readback + " Approve it on the screen."))
                logged = True
                break
            if logged:
                st.asked.append("Vitalis")
                cats.add("health")
                continue
            verdict, extra = await _vitalis_check(a, dec.body or text)
            if verdict == "down":
                notes.append("Vitalis isn't reachable right now.")
                continue
            st.asked.append("Vitalis")
            cats.add("health")
            if verdict == "blocked":
                parts.append(("Vitalis", str(extra)))
            else:
                parts.append(("Vitalis", _vitalis_summary(await _vitalis_today(a))))
        elif dom == "productivity":
            got = await _momentum_part(a, text)
            if got is None:
                notes.append("Momentum isn't reachable right now.")
            else:
                parts.append(("Momentum", got))
                st.asked.append("Momentum")
        elif dom == "focus":
            got = await _focus_part(a)
            if got is not None:
                parts.append(("Focus Shield", got))
                st.asked.append("Focus Shield")
        elif dom == "tasks":
            evs, line = await _tasks_part(a, turn_id, cid, text, tainted)
            for ev in evs:
                yield ev
            if line:
                parts.append(("", line))
    lead = _lead(dec.domains, parts)
    body_lines = [
        *notes,
        *([lead] if lead else []),
        *(f"From {lbl}: {txt}" if lbl else txt for lbl, txt in parts),
    ]
    merged = "\n".join(body_lines) or "I couldn't reach the apps for that just now. Want me to try again?"
    fixed = await a._gate_output(merged)
    if fixed is not None:
        merged = fixed
    apps = [x for x in st.asked]
    if source != "voice" and apps:
        merged += "\n\nAsked: " + " · ".join(dict.fromkeys(apps))
    for ev in _events(a, turn_id, cid, merged, cats=sorted(cats), tainted=True):
        yield ev


async def _multi_with_model(
    a: Any, turn_id: UUID, cid: str, text: str, dec: Decision, source: str, tainted: bool, st: TurnRoute
) -> AsyncIterator[Any]:
    """Two domains, a model available: Project Wellbeing answers the personal part directly (shown first, never sent to
    the model); Vitalis checks a health part first; the existing advice/planner path then answers the rest with the
    user's work data (Momentum) and its own consent rules and output gate. The wrapper adds "Asked: ..." at the end."""
    st.tools = tuple(dict.fromkeys(t for d in dec.domains for t in route_for(d).tools))
    pre: list[str] = []
    if "vitalis" in dec.domains:
        verdict, extra = await _vitalis_check(a, dec.body or text)
        if verdict == "blocked":  # Vitalis's fixed safety copy, exactly as written, and no model call
            audit(
                a.conn, "assistant", "advise", outcome="fixed", detail={"count": 0, "status": "safety_text"}
            )
            st.handled = True
            for ev in _events(a, turn_id, cid, str(extra), cats=["health"]):
                yield ev
            return
        if verdict == "pass":
            st.asked.append("Vitalis")
    if "wellbeing" in dec.domains:
        adapter = _wb_adapter(a)
        if tainted or adapter is None or not _loopback(adapter):
            pre.append(
                f"{WELLBEING_DOWN}."
                if adapter is None
                else "I did not send this to Project Wellbeing (unconfirmed voice input)."
            )
        else:
            join = _may_join(a) and not pre
            if join and await _refused_question(a, text):
                async for ev in _joined(a, turn_id, cid, text, source, ""):
                    yield ev
                return
            outcome: tuple[str, Any] = ("down", "")
            begin = functools.partial(_start_ahead, a, st, turn_id, cid, text, _joined_intent(text), source)
            async for item in _ask_wellbeing(
                a, turn_id, dec.body or text, source, join=join, meanwhile=begin if join else None
            ):
                if isinstance(item, tuple):
                    outcome = item
                else:
                    yield item
            if join and outcome in (("down", "budget"), ("down", "timeout")):
                async for ev in _without_wellbeing(a, turn_id, cid, text, source):
                    yield ev
                return
            if outcome[0] == "result" and outcome[1][0] and not outcome[1][2]:
                ans = _trim(outcome[1][0], MAX_PART_WORDS // 2 if source != "voice" else 40)
                fixed = await a._gate_output(ans)
                if fixed is not None and join and _lint_refused(fixed, text):
                    audit(a.conn, "assistant", "route", outcome="wellbeing_answer_dropped")
                    a._wellbeing_offered.add(cid)
                    async for ev in _joined(a, turn_id, cid, text, source, ""):
                        yield ev
                    return
                st.asked.insert(0, "Project Wellbeing")
                if fixed is None and _may_join(a) and not pre:
                    async for ev in _joined(a, turn_id, cid, text, source, ans):
                        yield ev
                    return
                pre.append(f"From Project Wellbeing: {fixed if fixed is not None else ans}")
                st.prefix_cats = ("health", "relationship", WB_MARK)
            else:
                pre.append(_wb_missing(outcome))
    if pre:
        st.prefix = "\n".join(pre) + "\n\n"
        yield TextDelta(turn_id=turn_id, text=st.prefix)
    if getattr(a, "advice_enabled", False):
        # a two-domain ask is a request for advice (never "log or advise?"): the advice path answers the rest with the
        # user's work data, its consent rules and its output gate; Wellbeing's text above is not in its history
        hist = a._history(cid)
        if hist and hist[-1]["role"] == "user":
            hist = hist[:-1]
        it = intent_mod.Intent(
            "ADVISE", intent_mod.domains_for(text), intent_mod.sensitivities_for(text), 0.9, "route_multi"
        )
        async for ev in a._advise(turn_id, cid, text, it, source, hist):
            yield ev


# ---- compound requests: each clause is its own step, run in the order said -------------------------------------
NOT_DONE = 'I did not do "{clause}": say it on its own.'
MORE_LEFT = "I stopped after two parts: say the rest again."
# tools a deterministic step may run for its domain (the fast router matched the clause on its own)
_STEP_TOOLS = {
    "tasks": ("momentum.",),
    "productivity": ("momentum.", "business_hub.", "balance.", "rituals.", "ops."),
    "focus": ("focus_shield.", "balance."),
    "vitalis": ("vitalis.", "focus_shield.log_life"),
    "daybook": ("memory.", "notes.", "daybook."),
    "web": (),
    "general": ("time.",),
    "wellbeing": (),
}


async def _router_step(
    a: Any, turn_id: UUID, cid: str, dom: str, clause: str, tainted: bool
) -> tuple[list[Any], str | None, str | None]:
    """One clause through the fast router: the same policy, approval card and wording as that command said alone.
    (events, reply line or None when the clause is not a fast-router command of this domain, the tool that ran)."""
    now_ = a.clock()
    try:
        m = router.route(clause, today=now_.date(), now=now_)
    except Exception:  # noqa: BLE001 - not a command the router knows
        return [], None, None
    if isinstance(m, router.Reply):
        return [], (m.text if dom == "tasks" else None), None
    if not isinstance(m, router.Match) or m.then or not m.tool.startswith(_STEP_TOOLS.get(dom, ())):
        return [], None, None
    if m.kind == "reminder_task" and not m.args.get(
        "due_date"
    ):  # said alone, this gets "When should I remind you?"
        return [], f'"{clause}" needs a time: say it on its own and I will ask when.', None
    # "... and remind me on saturday to order one" is a reminder (a card first), not a task
    from personal_assistant.agent import two_parts

    m = two_parts.day_only_reminder(m, now_) or m
    day_only = bool(m.extra.get("day_only"))
    # read before resolve, which may drop the extras
    tainted = tainted or bool(m.extra.get("idiom_lead")) or day_only
    resolved = await router.resolve(m, a.env)
    if isinstance(resolved, router.Reply):
        return [], resolved.text, None
    if not isinstance(resolved, router.Match):
        return [], None, None
    reg = a.registry.get(resolved.tool)
    if reg is None:
        return [], None, None
    args = reg.spec.args_model.model_validate(resolved.args)
    evs, result, pending = await a._dispatch(
        turn_id, cid, resolved.tool, args, tainted=tainted, actor="router", origin="router"
    )
    line = router.render(resolved, result, pending)
    return list(evs), f"{line} {two_parts.DAY_ONLY_NOTE}" if day_only and result.ok else line, resolved.tool


def _app_of(tool: str) -> str | None:
    return next((app for prefix, app in APP_OF_TOOL if tool.startswith(prefix)), None)


async def _compound_turn(
    a: Any, turn_id: UUID, cid: str, text: str, dec: Decision, source: str, tainted: bool, st: TurnRoute
) -> AsyncIterator[Any]:
    """A compound request ("add a task to call mom and log my run"): every part is run on its own clause, in the order
    said, and each write gets its own approval exactly as if it had been said alone (the same policy call). A part that
    needs the model or a search (an open question) is answered last by the existing paths, on its own clause only, and
    without the tools the other part already used. No model is called here."""
    lines: list[str] = []
    cats: set[str] = set()
    open_parts: list[tuple[str, str]] = []
    ran_tools: list[str] = []
    # the user said more than a command ("this deadline is killing me, add a task ..."):
    # every write in the turn gets a card first, as router.route marks it for the single-command path
    tainted = tainted or router.has_idiom_lead(text)
    for dom, clause in dec.parts:
        line: str | None = None
        tool: str | None = None
        # the log half ("... and log 25 minutes of gym") goes where it goes when said alone: the life log first
        # (one read-back, the same proposals); the steps below only when the life log is absent or cannot read it
        logged = None
        if dom not in ("tasks", "web"):
            from personal_assistant.agent.daybook import turn as daybook_turn

            logged = await daybook_turn.handle_part(a, turn_id, cid, clause, source, tainted)
        if logged is not None:
            evs, line, part_cats = logged
            for ev in evs:
                yield ev
            cats |= part_cats - {"general"}
            tool = "daybook.log"
        elif dom == "vitalis":
            prop = _vitalis_log(a, clause)
            if prop is not None:  # a health log: always a card, never written here
                evs, refusal, _dup = await a._propose(
                    turn_id, cid, prop.tool, prop.args, True, origin="route"
                )
                for ev in evs:
                    yield ev
                line = refusal or prop.readback + " Approve it on the screen."
                st.asked.append("Vitalis")
                cats.add("health")
                tool = prop.tool
            else:
                evs, line, tool = await _router_step(a, turn_id, cid, dom, clause, tainted)
                for ev in evs:
                    yield ev
                if line is not None:
                    cats.add("health")
                    st.asked.append("Vitalis")
                else:
                    verdict, extra = await _vitalis_check(
                        a, clause
                    )  # Vitalis's own input gate before any answer
                    if verdict == "blocked":
                        line = str(extra)
                        cats.add("health")
                    elif verdict == "down":
                        line = "Vitalis isn't reachable right now."
                    else:
                        st.asked.append("Vitalis")
        elif dom == "wellbeing":
            adapter = _wb_adapter(a)
            if adapter is None:
                line = f"{WELLBEING_DOWN}."
            elif tainted or not _loopback(adapter):  # the user approves the send, as for a single question
                evs, refusal, _dup = await a._propose(
                    turn_id, cid, WB_TOOL, {"message": clause}, True, origin="route"
                )
                for ev in evs:
                    yield ev
                line = refusal or "I can ask Project Wellbeing: approve the card to send your question."
            else:
                outcome: tuple[str, Any] = ("down", "")
                async for item in _ask_wellbeing(a, turn_id, clause, source):
                    if isinstance(item, tuple):
                        outcome = item
                    else:
                        yield item
                if outcome[0] == "result" and outcome[1][0] and not outcome[1][2]:
                    ans = _trim(outcome[1][0], MAX_PART_WORDS // 2 if source != "voice" else 40)
                    line = f"From Project Wellbeing: {ans}"
                    st.asked.append("Project Wellbeing")
                    cats |= {"health", "relationship", WB_MARK}
                else:
                    line = _wb_missing(outcome)
        else:
            evs, line, tool = await _router_step(a, turn_id, cid, dom, clause, tainted)
            for ev in evs:
                yield ev
            app = _app_of(tool) if tool else None
            if app and app == route_for(dom).app and app not in st.asked:
                st.asked.append(app)
            if line is None and dom == "tasks":
                line = NOT_DONE.format(clause=clause[:120])
        if line is None:
            open_parts.append((dom, clause))
        else:
            lines.append(line)
            if tool:
                ran_tools.append(tool)
    if not lines:
        return  # nothing here was a command of its own: the existing paths answer the whole request, as before
    if len(open_parts) > 1:
        lines += [NOT_DONE.format(clause=c[:120]) for _d, c in open_parts[:-1]]
        open_parts = open_parts[-1:]
    if dec.more:
        lines.append(MORE_LEFT)
    merged = "\n".join(lines)
    fixed = await a._gate_output(merged) if cats else None
    if fixed is not None:
        merged = fixed
    if open_parts:
        dom, clause = open_parts[0]
        st.prefix = merged + "\n\n"
        st.prefix_cats = tuple(sorted(cats))
        st.rest = clause
        if (
            cats
        ):  # the health / personal part was answered here: its words are not replayed to the model afterwards
            a._mark_private_turn(cid)
        st.tools = route_for(dom).tools
        st.deny = tuple(dict.fromkeys(ran_tools))  # the open part can never repeat a step that already ran
        yield TextDelta(turn_id=turn_id, text=st.prefix)
        return  # the open part: answered by the existing paths, on its own clause
    st.handled = True
    apps = list(dict.fromkeys(st.asked))
    if source != "voice" and apps:
        merged += "\n\nAsked: " + " · ".join(apps)
    # a part may quote titles from another app (injection audit F5): the reply always counts as outside text
    for ev in _events(a, turn_id, cid, merged, cats=sorted(cats), tainted=True):
        yield ev


def _lead(domains: tuple[str, ...], parts: list[tuple[str, str]]) -> str:
    s = set(domains)
    have = {lbl for lbl, _ in parts}
    if {"wellbeing", "productivity"} <= s and "Momentum" in have:
        return "Both matter here: how you're doing and the work that's waiting. Take a real break first, then do only the smallest next step on it."
    if {"vitalis", "productivity"} <= s and "Momentum" in have:
        return "With your body asking for rest, move or shrink what can wait and keep only what truly can't."
    return ""


# ---- explicit retry -------------------------------------------------------------------------------------------------------
def is_retry(text: str) -> bool:
    return bool(re.match(r"(?i)^\s*(?:ask|try) (?:project )?(?:wellbeing|vitalis) again\b", text))
