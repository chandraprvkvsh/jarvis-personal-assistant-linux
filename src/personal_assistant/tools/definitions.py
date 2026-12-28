"""The typed tools of the first build. No tool exists for messaging, shell, publishing,
deleting other apps' data, or accepting proposals in vitalis or momentum."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from personal_assistant import ports
from personal_assistant.adapters.base import SourceUnavailable
from personal_assistant.adapters.jarvis import find_binary
from personal_assistant.config import user_tz
from personal_assistant.contracts.tools import (
    DataClass,
    RiskTier,
    ToolResult,
    ToolSpec,
    UndoKind,
    UndoToken,
)
from personal_assistant.security import model_audit
from personal_assistant.security.consent import PLACEHOLDER, ConsentStore, category_for_source
from personal_assistant.security.credentials import REFUSAL, holds_secret
from personal_assistant.tools.access import ReminderRef, reminder_instance
from personal_assistant.tools.base import Ctx, FnTool, ToolRegistry, now_utc

R, L, C = RiskTier.READ, RiskTier.LOW, RiskTier.CONFIRM
G, H, MH, B, N, D, W = (
    DataClass.GENERAL,
    DataClass.HEALTH,
    DataClass.MENTAL_HEALTH,
    DataClass.BUSINESS,
    DataClass.NOTES,
    DataClass.DESKTOP,
    DataClass.WEB,
)
NONE, REMOTE, LOCAL = UndoKind.NONE, UndoKind.REMOTE, UndoKind.LOCAL
UNDO_WINDOW_S = 24 * 3600


class Empty(BaseModel):
    pass


class Limit(BaseModel):
    limit: int = Field(default=20, ge=1, le=50)


class Query(BaseModel):
    query: str = Field(min_length=1, max_length=300)
    limit: int = Field(default=5, ge=1, le=10)


def _summ(text: str) -> str:
    return text[:480]


def _ok(summary: str, data: Any = None, **kw: Any) -> ToolResult:
    return ToolResult(ok=True, summary=_summ(summary), data=data, **kw)


def _fail(summary: str) -> ToolResult:
    return ToolResult(ok=False, summary=_summ(summary))


def _need(ctx: Ctx, name: str) -> Any:
    adapter = getattr(ctx.env, name, None)
    if adapter is None:
        raise RuntimeError(f"{name} is not configured")
    return adapter


def _spec(
    name: str,
    desc: str,
    args: type[BaseModel],
    tier: RiskTier,
    dc: DataClass,
    source: str,
    undo: UndoKind = NONE,
    note: str | None = None,
    **kw: Any,
) -> ToolSpec:
    return ToolSpec(
        name=name,
        description=desc,
        args_model=args,
        tier=tier,
        data_class=dc,
        source=source,
        undo=undo,
        undo_note=note,
        **kw,
    )


def _count(res: Any, noun: str) -> str:
    return f"{len(res)} {noun}" if isinstance(res, list) else f"{noun} read"


def _reader(
    name: str,
    desc: str,
    args: type[BaseModel],
    dc: DataClass,
    source: str,
    adapter: str,
    method: str,
    noun: str,
    kwargs: Any = None,
    **kw: Any,
) -> FnTool:
    async def run(a: Any, ctx: Ctx) -> ToolResult:
        res = await getattr(_need(ctx, adapter), method)(**(kwargs(a) if kwargs else {}))
        return _ok(f"{noun}: {_count(res, noun)}" if isinstance(res, list) else f"Read {noun}.", res)

    return FnTool(_spec(name, desc, args, R, dc, source, **kw), run, lambda a: desc)


# ---- argument models ---------------------------------------------------------------------------------
class StageQ(BaseModel):
    stage: str | None = Field(default=None, max_length=40)
    limit: int = Field(default=20, ge=1, le=50)


class StatusQ(BaseModel):
    status: str | None = Field(default=None, max_length=40)
    limit: int = Field(default=20, ge=1, le=50)


class FhTasksQ(BaseModel):
    due_on_or_before: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    limit: int = Field(default=20, ge=1, le=50)


class ChunkRef(BaseModel):
    chunk_id: int


# Health details never go into memory: memory is shared with the model as standing context and has no approval step.
_HEALTH_TEXT = re.compile(
    r"\b(symptoms?|migraines?|headaches?|medicat\w+|medicines?|tablets?|pills?|dosage|doses?|diagnos\w+|prescri\w+"
    r"|blood (?:pressure|sugar|test|report)|hba1c|lab (?:results?|values?|report)|insulin|metformin|sertraline"
    r"|anxiety|depress\w+|panic attacks?|therap(?:y|ist)|insomnia|\d+ ?mg)\b",
    re.IGNORECASE,
)


def remember_refusal(text: str) -> str | None:
    """What memory never holds, whoever asks: the answer to give instead of saving (and no card is made for it)."""
    if holds_secret(text):
        return REFUSAL
    if _HEALTH_TEXT.search(text):
        return "Health details are not saved to memory. Log them in Vitalis instead (it needs your approval)."
    return None


class Remember(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    kind: Literal["fact", "preference"] = "fact"


class Forget(BaseModel):
    memory_id: int


class FhAddTask(BaseModel):
    title: str = Field(min_length=1, max_length=300)
    due_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    kind: Literal["follow_up", "application", "competitor", "other"] = "follow_up"
    deal_id: int | None = None
    org_id: int | None = None
    application_id: int | None = None


class FhComplete(BaseModel):
    task_id: int


class FhInteraction(BaseModel):
    deal_id: int | None = None
    org_id: int | None = None
    contact_id: int | None = None
    kind: Literal["note", "call", "meeting", "other"] = "note"
    occurred_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    summary: str = Field(min_length=1, max_length=1000)


class FgDistraction(BaseModel):
    category_name: str | None = Field(default=None, max_length=60)
    category_id: int | None = None
    minutes: int = Field(ge=1, le=600)
    note: str | None = Field(default=None, max_length=200)


# `partner_time` is the model-facing name; the work app stores it as `relationship_time` (renaming the stored kind needs a
# Work data migration, so it is mapped in `wire_kind`). The old name is still accepted (fast path, old callers). No
# docstring here: a model's docstring becomes its JSON-schema description, which the model reads.
class FgLife(BaseModel):
    kind: Literal["gym", "partner_time"]
    minutes: int | None = Field(default=None, ge=1, le=1440)
    note: str | None = Field(default=None, max_length=200)

    @field_validator("kind", mode="before")
    @classmethod
    def _old_kind(cls, v: Any) -> Any:
        return "partner_time" if v == "relationship_time" else v

    def wire_kind(self) -> str:
        return "relationship_time" if self.kind == "partner_time" else self.kind


class MomAdd(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    next_action: str | None = Field(default=None, max_length=300)
    estimate_min: int | None = Field(default=None, ge=5, le=480)
    due_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    # the Planner's scale: 1 high, 2 normal, 3 low
    priority: int | None = Field(default=None, ge=1, le=3)


class MomDone(BaseModel):
    task_id: int
    actual_min: int | None = Field(default=None, ge=1, le=1440)


class MomSnooze(ReminderRef):
    option: str = Field(default="10m", pattern=r"^(10m|1h|evening|tomorrow)$")


class VitCapture(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class VitQuick(BaseModel):
    kind: Literal["food", "activity", "sleep", "mood", "measurement"]
    fields: dict[str, str] = Field(default_factory=dict, max_length=12)


class DesktopRun(BaseModel):
    text: str = Field(min_length=1, max_length=300)


# ---- approval previews: every argument is said (agent/approval_shown.py checks it) --------------------
PRIORITY_WORDS = {1: "high priority", 2: "normal priority", 3: "low priority"}
_LOOKUP = 50  # the most rows Business Hub gives for one read


def _with(text: str, *bits: str | None) -> str:
    return ", ".join([text, *(b for b in bits if b)])


def _mom_add_preview(a: MomAdd) -> str:
    return _with(
        f"Add momentum task {a.title!r}",
        f"next action: {a.next_action}" if a.next_action else None,
        f"estimate {a.estimate_min} min" if a.estimate_min else None,
        f"due {a.due_date}" if a.due_date else None,
        PRIORITY_WORDS[a.priority] if a.priority else None,
    )


def _mom_done_text(a: MomDone, what: str) -> str:
    return _with(f"Mark {what} done", f"actual time {a.actual_min} min" if a.actual_min else None)


def _fh_add_text(a: FhAddTask, *names: str) -> str:
    kind = "" if a.kind == "follow_up" else f"{a.kind} "
    return _with(f"Add business-hub {kind}task {a.title!r} due {a.due_date or 'n/a'}", *names)


def _fh_inter_text(a: FhInteraction, *names: str) -> str:
    return _with(
        f"Log {a.kind}: {a.summary}", f"dated {a.occurred_date}" if a.occurred_date else None, *names
    )


def _fh_refs(a: FhAddTask | FhInteraction) -> list[str]:
    ids = {k: getattr(a, f"{k}_id", None) for k in ("deal", "org", "contact", "application")}
    return [f"{k} {v}" for k, v in ids.items() if v is not None]


async def _fh_names(a: FhAddTask | FhInteraction, env: Any) -> list[str] | None:
    """The names behind the ids. None when any of them cannot be named: the plain preview (numbers) is used then, and
    it takes a click. Business Hub has no contact read, so a contact is never named."""
    fh = env.business_hub
    app_id = getattr(a, "application_id", None)
    if fh is None or getattr(a, "contact_id", None) is not None:
        return None
    out: list[str] = []
    if a.deal_id is not None or a.org_id is not None:
        deals = await fh.deals(limit=_LOOKUP)
        if a.deal_id is not None:
            title = next((d.get("title") for d in deals if d.get("id") == a.deal_id), None)
            if not title:
                return None
            out.append(f"deal {title}")
        if a.org_id is not None:
            org = next((d.get("org_name") for d in deals if d.get("org_id") == a.org_id), None)
            if not org:
                return None
            out.append(f"organisation {org}")
    if app_id is not None:
        row = next((r for r in await fh.applications(limit=_LOOKUP) if r.get("id") == app_id), None)
        if not row or not row.get("program"):
            return None
        out.append(f"application {row['program']} {row.get('cycle_label') or ''}".strip())
    return out


async def _resolve_fh_add(a: Any, env: Any) -> str | None:
    names = await _fh_names(a, env) if _fh_refs(a) else None
    return _fh_add_text(a, *names) if names else None


async def _resolve_fh_inter(a: Any, env: Any) -> str | None:
    names = await _fh_names(a, env)
    return _fh_inter_text(a, *names) if names else None


async def _resolve_fh_done(a: Any, env: Any) -> str | None:
    if env.business_hub is None:
        return None
    for t in await env.business_hub.tasks(limit=_LOOKUP):
        if t.get("id") == a.task_id and t.get("title"):
            return f"Complete the business-hub task: {t['title']}"
    return None


async def _resolve_snooze(a: Any, env: Any) -> str | None:
    if env.momentum is None:
        return None
    for r in await env.momentum.reminders():
        hit = (
            r.get("id") == a.instance_id
            if a.instance_id is not None
            else r.get("reminder_id") == a.reminder_id
        )
        if hit and r.get("title"):
            return f"Snooze the reminder {r['title']} ({a.option})"
    return None


def _distraction_preview(a: FgDistraction) -> str:
    what = a.category_name or f"category {a.category_id}"
    ref = f"category {a.category_id}" if a.category_name and a.category_id is not None else None
    return _with(f"Log {a.minutes} min of {what}", ref, f"note: {a.note}" if a.note else None)


def _life_preview(a: FgLife) -> str:
    text = f"Log {a.kind}" + (f" {a.minutes} min" if a.minutes else "")
    return _with(text, f"note: {a.note}" if a.note else None)


# ---- builders ----------------------------------------------------------------------------------------
async def _resolve_task_done(a: Any, env: Any) -> str | None:
    if env.momentum is None:
        return None
    for t in await env.momentum.tasks(200):
        if t.get("id") == a.task_id and t.get("title"):
            return _mom_done_text(a, f"task {t['title']}")
    return None


async def _resolve_forget(a: Any, env: Any) -> str | None:
    if env.memory is None:
        return None
    for m in await env.memory.list_items():
        if m.id == a.memory_id and m.text:
            cat = env.memory.categories([m.id]).get(m.id) if hasattr(env.memory, "categories") else "general"
            if cat is None or cat not in {
                "general",
                "startup",
                "finance",
            }:  # private or untagged: the card may be
                return f"Forget a private memory ({cat or 'untagged'}, #{m.id})"  # read aloud or listed to the model
            if not m.share_with_llm:  # its text is kept from the model, and a card's preview can reach it
                return f"Forget the memory held back from the model (#{m.id}, on the Memory page)"
            return f"Forget the memory: {m.text}"
    return None


def build_registry() -> ToolRegistry:
    reg = _build_registry()
    from personal_assistant.agent.prompt import TOOL_DESCRIPTIONS
    from personal_assistant.tools.extra import build_extra, build_more

    build_extra(reg)
    build_more(reg)
    from personal_assistant.tools.access import build_access

    build_access(reg)  # Stage 3 access gaps
    from personal_assistant.tools.wellbeing import build_wellbeing

    build_wellbeing(reg)  # Project Wellbeing: ask/research/status
    from personal_assistant.tools.balance import build_balance

    build_balance(reg)  # balance.week: read-only, per-area consent
    from personal_assistant.tools.daybook import build_daybook

    build_daybook(reg)  # daybook.log / log_health / undo (owner-only) and query / today / rules (READ)
    from personal_assistant.tools.console import build_console

    build_console(reg)  # console.status/start/stop/open
    from personal_assistant.tools.devtools import build_devtools

    build_devtools(reg)  # models.check, trace.scan, voicelog.status, desk.*
    from personal_assistant.tools.voice_pref import build_voice_tools

    build_voice_tools(reg)  # settings.set_voice: router-only, LOW, undoable
    from personal_assistant.agent.quality.about_you import build_about_tools

    build_about_tools(reg)  # profile.set_about: the user's own words only, LOW, undoable
    from personal_assistant.agent.about_me import build_about_me

    build_about_me(
        reg
    )  # memory.import_about_me: the user's about-me file, their own words only, LOW, undoable
    from personal_assistant.tools.rituals import build_rituals

    build_rituals(reg)  # rituals.week_review/due (READ), rituals.add_decision (CONFIRM)
    from personal_assistant.tools.proactive import build_proactive

    build_proactive(reg)  # proactive.digest / proactive.set_budget: owner-only, not model-visible
    from personal_assistant.tools.coverage import build_coverage
    from personal_assistant.tools.momentum_records import build_momentum_records

    build_momentum_records(reg)  # projects, habits, overdue, finished, the user's own notes there (READ only)
    build_coverage(reg)  # focus_shield.inbox, business_hub.deal_status, momentum.time_blocks (READ only)
    for name, desc in TOOL_DESCRIPTIONS.items():
        t = reg.get(name)
        if t is None and name.startswith("desk."):
            continue  # desktop control is off (tools/devtools.desk_enabled): the desk tools do not exist
        assert t is not None and len(desc) <= 300, name
        t.spec = t.spec.model_copy(update={"description": desc})
    from personal_assistant.tools.plugins import build_plugins

    build_plugins(reg)  # LAST: trusted+enabled plug-ins only
    return reg


def _build_registry() -> ToolRegistry:
    reg = ToolRegistry()

    # time / ops
    async def time_now(a: Any, ctx: Ctx) -> ToolResult:
        now = datetime.now(user_tz())
        return _ok(
            now.strftime("%A %d %B %Y, %H:%M IST"),
            {"iso": now.isoformat(), "utc": datetime.now(UTC).isoformat()},
        )

    reg.register(
        FnTool(
            _spec("time.now", "Current date and time.", Empty, R, G, "time"),
            time_now,
            lambda a: "Read the clock",
        )
    )

    async def ops_snap(a: Any, ctx: Ctx) -> ToolResult:
        from personal_assistant.adapters.ops import CARD_SOURCES, NEVER_TO_MODEL

        snap = await _need(ctx, "ops").snapshot()
        pols = ctx.env.settings.get_sync().sources if ctx.env.settings is not None else {}
        conn = getattr(ctx.env.settings, "conn", None)
        consent = ConsentStore(conn) if conn is not None else None
        cards = []
        for c in snap.cards:
            src = CARD_SOURCES.get(c.id)
            pol = pols.get(src) if src else None
            if c.id in NEVER_TO_MODEL or (src is not None and (pol is None or not pol.share_with_llm)):
                continue  # health and other unshared cards never reach the model (the user still sees them)
            if consent is not None:
                cat = category_for_source(src)
                if not consent.allowed(cat):
                    model_audit.record("ops-card", c.id, cat, included=False, reason="consent")
                    cards.append({"id": c.id, "state": "withheld", "items": [PLACEHOLDER]})
                    continue
                model_audit.record("ops-card", c.id, cat, included=True)
            cards.append(
                {
                    "id": c.id,
                    "state": c.state,
                    "items": [f"{i.label}: {i.value}" if i.value else i.label for i in c.items[:6]],
                }
            )
        return _ok("Read the ops board.", cards)

    reg.register(
        FnTool(
            _spec(
                "ops.snapshot", "Compact overview of today, goals, pipeline and focus.", Empty, R, G, "ops"
            ),
            ops_snap,
            lambda a: "Read the ops board",
        )
    )

    # notes / memory reads
    async def notes_search(a: Query, ctx: Ctx) -> ToolResult:
        hits = await _need(ctx, "notes").search(a.query, limit=a.limit, shared_only=True)
        return _ok(f"{len(hits)} note passages.", hits)

    reg.register(
        FnTool(
            _spec("notes.search", "Search the user's ingested notes (full text).", Query, R, N, "notes"),
            notes_search,
            lambda a: f"Search notes for {a.query!r}",
        )
    )

    async def notes_read(a: ChunkRef, ctx: Ctx) -> ToolResult:
        chunk = await _need(ctx, "notes").read(a.chunk_id, shared_only=True)
        return _ok("Read a note passage.", chunk) if chunk else _fail("No such passage.")

    reg.register(
        FnTool(
            _spec("notes.read", "Read one note passage by id.", ChunkRef, R, N, "notes"),
            notes_read,
            lambda a: "Read a note passage",
        )
    )

    async def mem_search(a: Query, ctx: Ctx) -> ToolResult:
        mem = _need(ctx, "memory")
        items = await mem.search(a.query, limit=a.limit, shared_only=True)
        conn = getattr(mem, "conn", None)
        if (
            conn is not None
        ):  # per-category consent: a denied item becomes a placeholder, and the audit notes it
            from personal_assistant.memory.model_view import planner_view
            from personal_assistant.security.consent import ConsentStore, withheld_notice

            store = ConsentStore(conn)
            cats = mem.categories([i.id for i in items])
            notice = withheld_notice(store.denied_counts_all())
            # health/relationship: counts only, even with consent (the advice path's rule, memory/model_view.py)
            items, private = planner_view(items, cats, store)
            data: list[Any] = [i.model_dump() for i in items] + [{"private": line} for line in private]
            n = len(items) + sum(int(line.split(" ", 1)[0]) for line in private)
            if (
                notice
            ):  # never "no memories" when some exist but are withheld: say so, with category counts only
                return _ok(f"{n} memories. {notice}", data)
            return _ok(f"{n} memories.", data)
        return _ok(f"{len(items)} memories.", [i.model_dump() for i in items])

    reg.register(
        FnTool(
            _spec("memory.search", "Search remembered facts.", Query, R, G, "memory"),
            mem_search,
            lambda a: f"Search memories for {a.query!r}",
        )
    )

    # momentum / vitalis / business-hub / focus-shield / wellbeing reads
    reg.register(
        _reader(
            "momentum.tasks",
            "Active tasks in momentum.",
            Limit,
            B,
            "momentum",
            "momentum",
            "tasks",
            "tasks",
            lambda a: {"limit": a.limit},
        )
    )
    reg.register(
        _reader(
            "momentum.goals", "Active goals in momentum.", Empty, B, "momentum", "momentum", "goals", "goals"
        )
    )
    reg.register(
        _reader(
            "momentum.reminders",
            "Reminders due today and tomorrow, with local due times (due_local).",
            Empty,
            B,
            "momentum",
            "momentum",
            "reminders",
            "reminders",
        )
    )
    reg.register(
        _reader(
            "momentum.proposals",
            "Pending momentum proposals (review in UI).",
            Empty,
            B,
            "momentum",
            "momentum",
            "proposals",
            "proposals",
        )
    )
    reg.register(
        _reader(
            "vitalis.today",
            "Health nudges from vitalis.",
            Empty,
            H,
            "vitalis",
            "vitalis",
            "today",
            "health nudges",
        )
    )
    reg.register(
        _reader(
            "business_hub.summary",
            "Business-hub pipeline summary.",
            Empty,
            B,
            "business_hub",
            "business_hub",
            "summary",
            "summary",
        )
    )
    reg.register(
        _reader(
            "business_hub.deals",
            "Deals in business-hub.",
            StageQ,
            B,
            "business_hub",
            "business_hub",
            "deals",
            "deals",
            lambda a: {"stage": a.stage, "limit": a.limit},
        )
    )
    reg.register(
        _reader(
            "business_hub.applications",
            "Applications (Fellowship etc.).",
            StatusQ,
            B,
            "business_hub",
            "business_hub",
            "applications",
            "applications",
            lambda a: {"status": a.status, "limit": a.limit},
        )
    )
    reg.register(
        _reader(
            "business_hub.tasks",
            "Open business-hub tasks and follow-ups; due_on_or_before=today lists the overdue and due ones.",
            FhTasksQ,
            B,
            "business_hub",
            "business_hub",
            "tasks",
            "tasks",
            lambda a: {"due_on_or_before": a.due_on_or_before, "limit": a.limit},
        )
    )
    reg.register(
        _reader(
            "focus_shield.status",
            "Focus pace status.",
            Empty,
            G,
            "focus_shield",
            "focus_shield",
            "status",
            "focus status",
        )
    )
    reg.register(
        _reader(
            "focus_shield.categories",
            "Distraction categories and limits today.",
            Empty,
            G,
            "focus_shield",
            "focus_shield",
            "categories",
            "categories",
        )
    )

    async def web_search(a: Query, ctx: Ctx) -> ToolResult:
        res = await _need(ctx, "web").search(a.query, limit=a.limit)
        return _ok(f"{len(res)} web results.", res)

    reg.register(
        FnTool(
            _spec("web.search", "Search the web via local SearXNG.", Query, R, W, "web"),
            web_search,
            lambda a: f"Web search {a.query!r}",
        )
    )

    async def web_lookup(a: Empty, ctx: Ctx) -> ToolResult:
        # never dispatched: agent/loop.py hands the turn to agent/websearch_auto.run, which searches the user's own words
        return _fail("Web lookups are answered by the assistant itself.")

    from personal_assistant.agent.websearch_auto import LOOKUP_DESCRIPTION, LOOKUP_TOOL

    reg.register(
        FnTool(_spec(LOOKUP_TOOL, LOOKUP_DESCRIPTION, Empty, R, W, "web"), web_lookup, lambda a: "Web lookup")
    )

    from personal_assistant.agent.about_me import guest_block

    # ---- LOW writes ----
    async def remember(a: Remember, ctx: Ctx) -> ToolResult:
        if (no := remember_refusal(a.text)) is not None:
            return ToolResult(ok=False, summary=no)
        if (guests := guest_block(ctx.env.memory)) is not None:
            return guests
        item = await _need(ctx, "memory").create(a.text, kind=a.kind, origin="assistant")
        return _ok(
            f"Remembered: {a.text[:100]}",
            {"id": item.id},
            undo=UndoToken(
                tool="memory.remember", payload={"id": item.id}, expires_utc=now_utc() + UNDO_WINDOW_S
            ),
        )

    async def remember_undo(t: UndoToken, ctx: Ctx) -> ToolResult:
        await _need(ctx, "memory").delete(int(t.payload["id"]))
        return _ok("Forgot it again.")

    reg.register(
        FnTool(
            _spec("memory.remember", "Remember a fact or preference.", Remember, L, G, "memory", LOCAL),
            remember,
            lambda a: f"Remember: {a.text}",
            remember_undo,
        )
    )

    def _remote_undo(adapter: str) -> Any:
        async def undo(t: UndoToken, ctx: Ctx) -> ToolResult:
            await _need(ctx, adapter).undo(t.payload["write_id"])
            return _ok("Undone.")

        return undo

    def _remote_token(tool: str, res: dict[str, Any]) -> UndoToken | None:
        if res.get("write_id") is None:
            return None
        return UndoToken(
            tool=tool,
            payload={"write_id": res["write_id"]},
            expires_utc=int(res.get("undo_until_utc") or now_utc() + UNDO_WINDOW_S),
        )

    async def fh_add(a: FhAddTask, ctx: Ctx) -> ToolResult:
        res = await _need(ctx, "business_hub").add_task(a.model_dump(exclude_none=True), ctx.idempotency_key)
        return _ok(
            f"Added business-hub task: {a.title[:120]}",
            res,
            undo=_remote_token("business_hub.add_task", res),
            link=ports.link("business_hub"),
        )

    reg.register(
        FnTool(
            _spec(
                "business_hub.add_task", "Add a business-hub task.", FhAddTask, L, B, "business_hub", REMOTE
            ),
            fh_add,
            lambda a: _fh_add_text(a, *_fh_refs(a)),
            _remote_undo("business_hub"),
            resolve=_resolve_fh_add,
        )
    )

    async def fh_complete(a: FhComplete, ctx: Ctx) -> ToolResult:
        res = await _need(ctx, "business_hub").complete_task(a.task_id, ctx.idempotency_key)
        return _ok(
            f"Completed business-hub task {a.task_id}.",
            res,
            undo=_remote_token("business_hub.complete_task", res),
        )

    reg.register(
        FnTool(
            _spec(
                "business_hub.complete_task",
                "Mark a business-hub task done.",
                FhComplete,
                L,
                B,
                "business_hub",
                REMOTE,
            ),
            fh_complete,
            lambda a: f"Complete business-hub task {a.task_id}",
            _remote_undo("business_hub"),
            resolve=_resolve_fh_done,
        )
    )

    async def fh_inter(a: FhInteraction, ctx: Ctx) -> ToolResult:
        if a.deal_id is None and a.org_id is None and a.contact_id is None:
            return _fail("Give a deal, organisation or contact.")
        res = await _need(ctx, "business_hub").log_interaction(
            a.model_dump(exclude_none=True), ctx.idempotency_key
        )
        return _ok(
            f"Logged {a.kind}: {a.summary[:100]}",
            res,
            undo=_remote_token("business_hub.log_interaction", res),
        )

    reg.register(
        FnTool(
            _spec(
                "business_hub.log_interaction",
                "Log a note, call or meeting on a deal.",
                FhInteraction,
                L,
                B,
                "business_hub",
                REMOTE,
            ),
            fh_inter,
            lambda a: _fh_inter_text(a, *_fh_refs(a)),
            _remote_undo("business_hub"),
            resolve=_resolve_fh_inter,
        )
    )

    async def fg_dist(a: FgDistraction, ctx: Ctx) -> ToolResult:
        if a.category_name is None and a.category_id is None:
            return _fail("Give a category.")
        try:
            res = await _need(ctx, "focus_shield").log_distraction(
                a.model_dump(exclude_none=True), ctx.idempotency_key
            )
        except SourceUnavailable as exc:  # say why, not "Focus-shield refused that request"
            if "no active category" in str(exc):
                return _fail(
                    "Focus Shield has no distraction category with that name yet. Add it on Focus Shield's limits page, then log it again."
                )
            raise
        return _ok(
            f"Logged {a.minutes} min distraction.",
            res,
            undo=_remote_token("focus_shield.log_distraction", res),
        )

    reg.register(
        FnTool(
            _spec(
                "focus_shield.log_distraction",
                "Log minutes spent on a distraction category.",
                FgDistraction,
                C,  # a life-log write is class A: read-back, then the user's yes
                G,
                "focus_shield",
                REMOTE,
            ),
            fg_dist,
            _distraction_preview,
            _remote_undo("focus_shield"),
        )
    )

    async def fg_life(a: FgLife, ctx: Ctx) -> ToolResult:
        body = {**a.model_dump(exclude_none=True), "kind": a.wire_kind()}
        res = await _need(ctx, "focus_shield").log_life(body, ctx.idempotency_key)
        return _ok(
            f"Logged {a.kind.replace('_', ' ')}.", res, undo=_remote_token("focus_shield.log_life", res)
        )

    reg.register(
        FnTool(
            _spec(
                "focus_shield.log_life", "Log gym or partner time.", FgLife, C, G, "focus_shield", REMOTE
            ),  # class A
            fg_life,
            _life_preview,
            _remote_undo("focus_shield"),
        )
    )

    async def mom_add(a: MomAdd, ctx: Ctx) -> ToolResult:
        # the priority only when said: older Planner fakes take four arguments
        extra = {"priority": a.priority} if a.priority is not None else {}
        res = await _need(ctx, "momentum").add_task(
            a.title, a.next_action, a.estimate_min, a.due_date, **extra
        )
        bits = [f"due {a.due_date}"] if a.due_date else []
        bits += [PRIORITY_WORDS[a.priority]] if a.priority else []
        more = f" ({', '.join(bits)})" if bits else ""
        return _ok(f"Added momentum task: {a.title[:120]}{more} (no undo)", res, link=ports.link("momentum"))

    reg.register(
        FnTool(
            _spec(
                "momentum.add_task",
                "Add a task to momentum.",
                MomAdd,
                L,
                B,
                "momentum",
                NONE,
                "momentum has no delete route",
            ),
            mom_add,
            _mom_add_preview,
        )
    )

    async def mom_snooze(a: MomSnooze, ctx: Ctx) -> ToolResult:
        mom = _need(ctx, "momentum")
        res = await mom.snooze(await reminder_instance(mom, a), a.option)
        return _ok("Snoozed the reminder.", res, link=ports.link("momentum"))

    reg.register(
        FnTool(
            _spec(
                "momentum.snooze_reminder",
                "Snooze a momentum reminder.",
                MomSnooze,
                L,
                B,
                "momentum",
                NONE,
                "no undo",
            ),
            mom_snooze,
            lambda a: f"Snooze reminder {a.label()} ({a.option})",
            resolve=_resolve_snooze,
        )
    )

    # ---- CONFIRM ----
    async def mom_done(a: MomDone, ctx: Ctx) -> ToolResult:
        res = await _need(ctx, "momentum").mark_done(a.task_id, a.actual_min)
        return _ok(f"Marked momentum task {a.task_id} done.", res, link=ports.link("momentum"))

    reg.register(
        FnTool(
            _spec(
                "momentum.mark_done", "Mark a momentum task done.", MomDone, C, B, "momentum", NONE, "no undo"
            ),
            mom_done,
            lambda a: _mom_done_text(a, f"momentum task {a.task_id}"),
            resolve=_resolve_task_done,
        )
    )

    async def forget(a: Forget, ctx: Ctx) -> ToolResult:
        if (guests := guest_block(ctx.env.memory)) is not None:
            return guests
        try:
            await _need(ctx, "memory").delete(a.memory_id)
        except KeyError:
            return ToolResult(ok=False, summary="There is no such memory: it may already be forgotten.")
        return _ok(
            f'Forgot memory {a.memory_id}. Say "undo that" within ten minutes to get it back.',
            undo=UndoToken(
                tool="memory.forget", payload={"id": a.memory_id}, expires_utc=now_utc() + UNDO_WINDOW_S
            ),
        )

    async def forget_undo(t: UndoToken, ctx: Ctx) -> ToolResult:
        try:
            await _need(ctx, "memory").restore(int(t.payload["id"]))
        except KeyError:
            return ToolResult(ok=False, summary="That memory's text is already gone for good.")
        return _ok("Restored: I remember that again.")

    reg.register(
        FnTool(
            # NONE although it can be taken back for ten minutes: the approval stays as strict as for a final delete
            _spec("memory.forget", "Delete a remembered fact.", Forget, C, G, "memory", NONE),
            forget,
            lambda a: f"Forget memory {a.memory_id}",
            undo=forget_undo,
            resolve=_resolve_forget,
        )
    )

    async def vit_cap(a: VitCapture, ctx: Ctx) -> ToolResult:
        res = await _need(ctx, "vitalis").capture(a.text)
        if isinstance(res, dict) and res.get("verified") is False:
            return _ok(
                "Sent the text to vitalis, but I could not confirm it was saved. Check it in vitalis.",
                res,
                link=ports.link("vitalis"),
            )
        return _ok("Sent to vitalis. Review its proposals in vitalis.", res, link=ports.link("vitalis"))

    reg.register(
        FnTool(
            _spec(
                "vitalis.capture",
                "Send free text to vitalis capture.",
                VitCapture,
                C,
                H,
                "vitalis",
                NONE,
                "review in vitalis",
                timeout_s=240.0,
            ),
            vit_cap,
            lambda a: f"Send to vitalis: {a.text}",
        )
    )

    async def vit_q(a: VitQuick, ctx: Ctx) -> ToolResult:
        res = await _need(ctx, "vitalis").quick_log(a.kind, a.fields)
        if isinstance(res, dict) and res.get("verified") is False:  # a 303 alone is not proof of a save
            return _ok(
                f"Sent the {a.kind} log to vitalis, but I could not confirm it was saved. Check it in vitalis.",
                res,
                link=ports.link("vitalis"),
            )
        return _ok(f"Logged {a.kind} in vitalis.", res, link=ports.link("vitalis"))

    reg.register(
        FnTool(
            _spec(
                "vitalis.quick_log",
                "Quick-log food, activity, sleep, mood or a measurement.",
                VitQuick,
                C,
                H,
                "vitalis",
                NONE,
                "no undo",
            ),
            vit_q,
            lambda a: f"vitalis {a.kind}: {a.fields}",
        )
    )

    # wellbeing.ask / wellbeing.research / wellbeing.status: tools/wellbeing.py (build_registry)

    async def desk_run(a: DesktopRun, ctx: Ctx) -> ToolResult:
        res = await _need(ctx, "jarvis").run(a.text)
        return _ok(f"Ran via Jarvis: {a.text[:100]}", res)

    reg.register(
        FnTool(
            _spec(
                "desktop.run",
                "Run a desktop command through Jarvis.",
                DesktopRun,
                C,
                D,
                "desktop",
                NONE,
                "no undo",
                model_callable=find_binary() is not None,
            ),
            desk_run,
            lambda a: f"Jarvis: {a.text}",
        )
    )
    return reg
