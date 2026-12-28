"""Stage 3 access tools: gaps found by the coexistence audit (momentum deadlines/reminders, vitalis logs, business-hub
pipeline, focus-shield inbox/check-in/outreach, wellbeing continuity). Every write goes through the app's own HTTP
surface; reads of live databases are read-only. Tiers: READ for reads, LOW for small undoable or proposal-only
writes, CONFIRM for anything model-parsed or in the health/mental-health data classes."""

from __future__ import annotations

import re
import time
from datetime import date, datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator, model_serializer, model_validator

from personal_assistant import ports
from personal_assistant.adapters.base import SourceUnavailable
from personal_assistant.config import user_tz
from personal_assistant.contracts.tools import (
    DataClass,
    RiskTier,
    ToolResult,
    ToolSpec,
    UndoKind,
    UndoToken,
)
from personal_assistant.tools import repeating
from personal_assistant.tools.base import Ctx, FnTool, ToolRegistry

R, L, C = RiskTier.READ, RiskTier.LOW, RiskTier.CONFIRM
B, G, H = DataClass.BUSINESS, DataClass.GENERAL, DataClass.HEALTH
_LOCAL_DT = r"^\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}$"


def _now() -> datetime:
    """The local time for the "already passed" check (one place, so tests can freeze it)."""
    return datetime.now(user_tz())


def _ok(summary: str, data: Any = None, **kw: Any) -> ToolResult:
    return ToolResult(ok=True, summary=summary[:480], data=data, **kw)


def _fail(summary: str) -> ToolResult:
    return ToolResult(ok=False, summary=summary[:480])


def _need(ctx: Ctx, name: str) -> Any:
    adapter = getattr(ctx.env, name, None)
    if adapter is None:
        raise RuntimeError(f"{name} is not configured")
    return adapter


def _spec(
    name: str, desc: str, args: type[BaseModel], tier: RiskTier, dc: DataClass, source: str, **kw: Any
) -> ToolSpec:
    kw.setdefault("undo", UndoKind.NONE)
    return ToolSpec(
        name=name, description=desc[:300], args_model=args, tier=tier, data_class=dc, source=source, **kw
    )


# ---- momentum ----------------------------------------------------------------------------------------
class Deadlines(BaseModel):
    days: int = Field(default=7, ge=0, le=90)
    include_overdue: bool = True
    limit: int = Field(default=30, ge=1, le=50)


class ReminderRef(BaseModel):
    """Which reminder: `instance_id` (an occurrence from momentum.reminders) or, for a reminder the Planner's reminder
    clock has not picked up yet (listed with id null), its `reminder_id`. Exactly one of the two."""

    instance_id: int | None = None
    reminder_id: int | None = None

    @model_validator(mode="after")
    def _one_ref(self) -> ReminderRef:
        if (self.instance_id is None) == (self.reminder_id is None):
            raise ValueError("give exactly one of instance_id and reminder_id")
        return self

    @model_serializer(mode="wrap")
    def _only_the_ref_given(self, handler: Any) -> dict[str, Any]:
        """Stored and shown arguments keep their old shape: `{"instance_id": 7}`, never a null twin beside it."""
        data: dict[str, Any] = handler(self)
        return {k: v for k, v in data.items() if v is not None or k not in ("instance_id", "reminder_id")}

    def label(self) -> str:
        return (
            str(self.instance_id)
            if self.instance_id is not None
            else f"(not picked up yet) {self.reminder_id}"
        )


async def reminder_instance(mom: Any, ref: ReminderRef) -> int:
    """The occurrence to act on; a reminder with no occurrence yet is picked up in the Planner first."""
    if ref.instance_id is not None:
        return ref.instance_id
    pick = getattr(mom, "pick_up", None)
    if pick is None:
        raise SourceUnavailable(
            "this Planner connection cannot pick up a reminder its reminder clock has not started"
        )
    return int((await pick(ref.reminder_id))["instance_id"])


class MomAck(ReminderRef):
    pass


class MomStopReminder(BaseModel):
    reminder_id: int = Field(ge=1)
    title: str = Field(min_length=1, max_length=200)


class MomDropTasks(BaseModel):
    task_ids: list[int] = Field(min_length=1, max_length=200)
    titles: list[str] = Field(
        min_length=1, max_length=200, description="the name of each task, in the same order"
    )

    @model_validator(mode="after")
    def _paired(self) -> MomDropTasks:
        if len(self.task_ids) != len(self.titles) or len(set(self.task_ids)) != len(self.task_ids):
            raise ValueError("give each task once, with its title")
        return self


def tasks_word(n: int) -> str:
    return "1 task" if n == 1 else f"{n} tasks"


class MomMoveReminder(MomStopReminder):
    when: str = Field(pattern=_LOCAL_DT, description="local date and time, YYYY-MM-DDTHH:MM")
    old_when: str = Field(pattern=_LOCAL_DT, description="the time it has now, shown on the card")


class MomReschedule(BaseModel):
    task_id: int
    when: Literal["next_slot", "tomorrow"] = "next_slot"


class MomReminder(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    when: str = Field(pattern=_LOCAL_DT, description="local date and time, YYYY-MM-DDTHH:MM")
    repeat: str | None = Field(default=None, pattern=repeating.PATTERN, description=repeating.DESCRIPTION)

    @field_validator("repeat")
    @classmethod
    def _repeat_known(cls, v: str | None) -> str | None:
        if v is not None and not repeating.valid(v):
            raise ValueError("name each weekday once")
        return v

    def model_dump(self, **kw: Any) -> dict[str, Any]:
        """A one-off keeps the two arguments it always had (stored cards, read-backs and tests compare them)."""
        out = super().model_dump(**kw)
        if out.get("repeat") is None:
            out.pop("repeat", None)
        return out


MIN_YEAR, MAX_YEAR = 2000, 2100  # anything outside is a typo or a hallucination, never a due date
MAX_AHEAD_YEARS = 5


def valid_calendar_date(value: str) -> str:
    """YYYY-MM-DD that is a real calendar day (no 2027-02-30) in a sane year."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError("use the form YYYY-MM-DD")
    try:
        d = date.fromisoformat(value)
    except ValueError:
        raise ValueError("that is not a real calendar date") from None
    if not MIN_YEAR <= d.year <= MAX_YEAR:
        raise ValueError(f"the year must be between {MIN_YEAR} and {MAX_YEAR}")
    return value


def _years_ahead(d: date, years: int) -> date:
    try:
        return d.replace(year=d.year + years)
    except ValueError:  # 29 February -> 1 March in a non-leap year
        return date(d.year + years, 3, 1)


class MomSetDate(BaseModel):
    task_id: int = Field(ge=1)
    due_date: str = Field(description="exact due date, YYYY-MM-DD (resolve words like 'next Friday' first)")

    @field_validator("due_date")
    @classmethod
    def _real_date(cls, v: str) -> str:
        return valid_calendar_date(v)


def _deadline_line(r: dict[str, Any]) -> str:
    d = r.get("days_left")
    when = "no date" if d is None else f"overdue by {-d} d" if d < 0 else "today" if d == 0 else f"in {d} d"
    return f"{r['title']} ({when})"


def build_momentum_access(reg: ToolRegistry) -> None:
    async def deadlines(a: Deadlines, ctx: Ctx) -> ToolResult:
        rows = await _need(ctx, "momentum").deadlines(a.days, a.include_overdue, a.limit)
        if not rows:
            return _ok(f"No deadlines in the next {a.days} days.", [])
        late = sum(1 for r in rows if r["overdue"])
        head = "; ".join(_deadline_line(r) for r in rows[:4])
        extra = f" ({late} overdue)" if late else ""
        return _ok(f"{len(rows)} deadlines{extra}: {head}", rows)

    reg.register(
        FnTool(
            _spec(
                "momentum.deadlines",
                "Deadlines: active tasks and goals due in the next N days, plus overdue ones, soonest first, with days_left.",
                Deadlines,
                R,
                B,
                "momentum",
            ),
            deadlines,
            lambda a: f"Read deadlines for {a.days} days",
        )
    )

    async def ack(a: MomAck, ctx: Ctx) -> ToolResult:
        mom = _need(ctx, "momentum")
        res = await mom.ack(await reminder_instance(mom, a))
        return _ok(
            "That reminder was already acknowledged." if res.get("already") else "Acknowledged the reminder.",
            res,
            link=ports.link("momentum"),
        )

    reg.register(
        FnTool(
            _spec(
                "momentum.ack_reminder",
                "Acknowledge (dismiss as handled) a momentum reminder by instance_id from momentum.reminders "
                "(reminder_id instead when its id is null).",
                MomAck,
                L,
                B,
                "momentum",
                undo_note="no undo",
            ),
            ack,
            lambda a: f"Acknowledge reminder {a.label()}",
        )
    )

    async def stop_reminder(a: MomStopReminder, ctx: Ctx) -> ToolResult:
        res = await _need(ctx, "momentum").stop_reminder(a.reminder_id, a.title)
        return _ok(f"Stopped the reminder {a.title!r}.", res, link=ports.link("momentum", "reminders"))

    reg.register(
        FnTool(
            _spec(
                "momentum.stop_reminder",
                "Switch a reminder off, repeating ones too. Needs approval.",
                MomStopReminder,
                C,
                B,
                "momentum",
                undo_note="set it again",
                model_callable=False,
            ),
            stop_reminder,
            lambda a: f"Stop the reminder {a.title!r}",
        )
    )

    async def drop_tasks(a: MomDropTasks, ctx: Ctx) -> ToolResult:
        res = await _need(ctx, "momentum").drop_tasks(list(zip(a.task_ids, a.titles, strict=True)))
        return ToolResult(
            ok=True,
            summary=f"Deleted {tasks_word(len(a.task_ids))}. Say undo to restore.",
            data=res,
            link=ports.link("momentum"),
            undo=UndoToken(
                tool="momentum.drop_tasks",
                payload={"task_ids": a.task_ids},
                expires_utc=int(time.time()) + 86400,
            ),
        )

    async def restore_tasks(token: UndoToken, ctx: Ctx) -> ToolResult:
        res = await _need(ctx, "momentum").restore_tasks(list(token.payload["task_ids"]))
        back, left = int(res["restored"]), int(res["left"])
        if not back:
            return _fail("The Planner restored none of them.")
        tail = f" {left} could not be restored." if left else ""
        return ToolResult(ok=True, summary=f"Restored {tasks_word(back)}.{tail}", data={"left": left})

    reg.register(
        FnTool(
            _spec(
                "momentum.drop_tasks",
                "Delete open tasks from the Planner. Needs approval; can be undone.",
                MomDropTasks,
                C,
                B,
                "momentum",
                undo=UndoKind.REMOTE,
                model_callable=False,
            ),
            drop_tasks,
            lambda a: f"Delete {tasks_word(len(a.titles))}: " + "; ".join(a.titles),
            restore_tasks,
        )
    )

    async def move_reminder(a: MomMoveReminder, ctx: Ctx) -> ToolResult:
        when = datetime.strptime(a.when.replace("T", " "), "%Y-%m-%d %H:%M").replace(tzinfo=user_tz())
        if when <= _now():
            return _fail("That time has already passed. Nothing was changed.")
        res = await _need(ctx, "momentum").move_reminder(a.reminder_id, a.title, a.when)
        day, _, clock = a.when.partition("T")
        return _ok(
            f"Moved the reminder {a.title!r} to {day} at {clock}.",
            res,
            link=ports.link("momentum", "reminders"),
        )

    reg.register(
        FnTool(
            _spec(
                "momentum.move_reminder",
                "Move a one-off reminder to a new local date and time. Needs approval.",
                MomMoveReminder,
                C,
                B,
                "momentum",
                undo_note="move it back",
                model_callable=False,
            ),
            move_reminder,
            lambda a: (
                f"Move the reminder {a.title!r} from {a.old_when.replace('T', ' ')} to {a.when.replace('T', ' ')}"
            ),
        )
    )

    async def resched(a: MomReschedule, ctx: Ctx) -> ToolResult:
        res = await _need(ctx, "momentum").reschedule(a.task_id, a.when)
        if not res["proposals"]:
            return _ok(
                "Momentum proposed no new slot: none is free, or that task cannot be moved. Nothing changed.",
                res,
            )
        return _ok(
            f"Momentum proposed a new time for task {a.task_id}. Nothing moves until you accept it in momentum.",
            res,
            link=ports.link("momentum", "capture"),
        )

    reg.register(
        FnTool(
            _spec(
                "momentum.reschedule_task",
                "Ask momentum to propose a new time for a task by task_id (proposal only; the user accepts it in momentum).",
                MomReschedule,
                L,
                B,
                "momentum",
                undo_note="a proposal, nothing changes until accepted",
            ),
            resched,
            lambda a: f"Ask momentum to reschedule task {a.task_id} ({a.when})",
        )
    )

    async def _add_repeating(a: MomReminder, ctx: Ctx) -> ToolResult:
        mom = _need(ctx, "momentum")
        add = getattr(mom, "add_repeating_reminder", None)
        if add is None or not a.repeat:
            return _fail("Repeating reminders are not available with this Planner. Nothing was set.")
        res = await add(a.title, a.when, a.repeat)
        if res.get("status") == "held":
            return _fail("The Planner held that text and saved nothing. Open the Planner to see why.")
        day, _, clock = a.when.partition("T")
        if res.get("reminder_id") is None:
            return _fail("The Planner did not confirm the repeating reminder, so treat it as not set.")
        if not res.get(
            "repeat"
        ):  # an older Planner ignores `repeat` and writes a one-off: say so, never claim more
            return _ok(
                f"This Planner is too old for repeating reminders, so it was set once, for {day} at {clock}.",
                res,
                link=ports.link("momentum", "reminders"),
            )
        return _ok(
            f"Repeating reminder set in the Planner: {repeating.words(a.repeat)} at "
            f"{repeating.clock_words(clock)}, first on {day}.",
            res,
            link=ports.link("momentum", "reminders"),
        )

    def _reminder_preview(a: MomReminder) -> str:
        if a.repeat:
            day, _, clock = a.when.partition("T")
            return f"Add momentum reminder {a.title!r} {repeating.words(a.repeat)} at {clock}, first on {day}"
        return f"Add momentum reminder {a.title!r} at {a.when}"

    async def add_reminder(a: MomReminder, ctx: Ctx) -> ToolResult:
        when = datetime.strptime(a.when.replace("T", " "), "%Y-%m-%d %H:%M").replace(tzinfo=user_tz())
        if when <= _now():
            return _fail("That time has already passed. Give a future date and time.")
        if a.repeat:  # a repeating reminder; `when` is the first time it fires
            return await _add_repeating(a, ctx)
        res = await _need(ctx, "momentum").add_reminder(a.title, a.when)
        if res.get("status") == "held":
            return _fail("The Planner held that text and saved nothing. Open the Planner to see why.")
        if res.get("reminder_id") is not None:
            day, _, clock = a.when.partition("T")
            return _ok(
                f"Reminder set in the Planner for {day} at {clock}.",
                res,
                link=ports.link("momentum", "reminders"),
            )
        if res.get("warning"):
            return _ok(
                f"{res['warning']} The reminder is not active yet.",
                res,
                link=ports.link("momentum", "capture"),
            )
        return _ok(
            "Sent the reminder request to momentum. Accept the reminder proposal in momentum to activate it.",
            res,
            link=ports.link("momentum", "capture"),
        )

    reg.register(
        FnTool(
            _spec(
                "momentum.add_reminder",
                "Add a reminder in momentum at a local date and time (written directly once approved). Needs approval.",
                MomReminder,
                C,
                B,
                "momentum",
                undo_note="remove it on the Planner's Reminders page",
                timeout_s=240.0,
            ),
            add_reminder,
            _reminder_preview,
        )
    )

    async def set_date(a: MomSetDate, ctx: Ctx) -> ToolResult:
        d = date.fromisoformat(a.due_date)
        today = datetime.now(user_tz()).date()
        if d < today:
            return _fail("That date is in the past. Give today or a later date.")
        if d > _years_ahead(today, MAX_AHEAD_YEARS):
            return _fail(f"That date is too far ahead (more than {MAX_AHEAD_YEARS} years).")
        res = await _need(ctx, "momentum").set_task_date(a.task_id, a.due_date)
        if isinstance(res, dict) and res.get("via") == "direct":
            return _ok(f"Due date set to {a.due_date} in momentum.", res, link=ports.link("momentum"))
        if isinstance(res, dict) and res.get("status") == "held":
            return _fail("The Planner held that text and saved nothing. The due date did not change.")
        if isinstance(res, dict) and res.get("warning"):  # kept as a note, but no proposal was made
            return _fail(f"{res['warning']} The due date did not change.")
        return _ok(
            f"Sent the new due date {a.due_date} to momentum as a proposal. Accept it in momentum to apply it.",
            res,
            link=ports.link("momentum", "capture"),
        )

    async def set_date_preview(a: MomSetDate, env: Any) -> str | None:
        if env.momentum is None:
            return None
        for t in await env.momentum.tasks(200):
            if t.get("id") == a.task_id and t.get("title"):
                return f"Set the due date of {t['title']} to {a.due_date}"
        return None

    reg.register(
        FnTool(
            _spec(
                "momentum.set_task_date",
                "Set an existing momentum task's due date to an exact day (task_id from momentum.tasks, due_date YYYY-MM-DD). "
                "Needs approval; the Planner writes it directly (an older Planner keeps a proposal the user accepts).",
                MomSetDate,
                C,
                B,
                "momentum",
                undo_note="set the old date again (or reject the proposal in an older momentum)",
                timeout_s=240.0,
            ),
            set_date,
            lambda a: f"Set momentum task {a.task_id} due date to {a.due_date}",
            resolve=set_date_preview,
        )
    )


# ---- queued actions ---------------------------------------------------------------------------------------
class WithdrawApproval(BaseModel):
    action_id: str = Field(description="id of a queued (awaiting approval) action")

    @field_validator("action_id")
    @classmethod
    def _uuid(cls, v: str) -> str:
        try:
            return str(UUID(v.strip()))
        except ValueError:
            raise ValueError("action_id must be an action id") from None


def build_queue_access(reg: ToolRegistry) -> None:
    async def withdraw(a: WithdrawApproval, ctx: Ctx) -> ToolResult:
        from personal_assistant.agent.actions import ActionError

        approvals = _need(ctx, "approvals")
        try:
            rec = await approvals.reject(UUID(a.action_id), actor="assistant", event="withdraw")
        except ActionError as exc:
            msg = str(exc)
            return _fail(
                "There is no such queued approval." if exc.status == 404 else f"Cannot withdraw it: {msg}."
            )
        return _ok(f"Withdrew the queued approval: {rec.preview}", {"id": str(rec.id), "status": rec.status})

    reg.register(
        FnTool(
            _spec(
                "queue.withdraw",
                "Withdraw (cancel) a queued approval card that is still waiting, by action_id. It can never run afterwards; "
                "ask again to queue it anew. Cannot touch an action that was already approved or run.",
                WithdrawApproval,
                L,
                G,
                "queue",
                undo_note="withdrawn for good; queue the action again if wanted",
            ),
            withdraw,
            lambda a: f"Withdraw queued approval {a.action_id}",
        )
    )


# ---- vitalis (needs the vitalis assistant JSON API; older versions answer 404 and the tools say so) ----
class VitDue(BaseModel):
    hours: int = Field(default=48, ge=1, le=336)
    category: Literal["medication", "appointment", "lab", "other"] | None = None


class VitSymptom(BaseModel):
    symptom: str = Field(min_length=1, max_length=500)
    severity: int | None = Field(default=None, ge=0, le=10)
    body_site: str | None = Field(default=None, max_length=200)
    onset: str | None = Field(default=None, pattern=_LOCAL_DT)
    duration: str | None = Field(default=None, max_length=200)
    notes: str | None = Field(default=None, max_length=1000)


class VitLab(BaseModel):
    analyte: str = Field(min_length=1, max_length=200)
    value: str = Field(min_length=1, max_length=100)
    unit: str | None = Field(default=None, max_length=50)
    range: str | None = Field(default=None, max_length=100)
    flag: str | None = Field(default=None, max_length=20)
    collected: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    lab_name: str | None = Field(default=None, max_length=200)


def _set(a: BaseModel) -> dict[str, Any]:
    return a.model_dump(exclude_none=True)


def build_vitalis_access(reg: ToolRegistry) -> None:
    async def due(a: VitDue, ctx: Ctx) -> ToolResult:
        res = await _need(ctx, "vitalis").reminders_due(a.hours, a.category)
        items = res.get("items") or []
        if not items:
            return _ok(f"No vitalis reminders in the next {a.hours} hours.", [])
        head = "; ".join(f"{i.get('title')} ({i.get('due_local')})" for i in items[:4])
        return _ok(f"{len(items)} vitalis reminders: {head}", items)

    reg.register(
        FnTool(
            _spec(
                "vitalis.reminders_due",
                "Health reminders and appointments due soon in vitalis (medication, appointment, lab).",
                VitDue,
                R,
                H,
                "vitalis",
            ),
            due,
            lambda a: f"Read vitalis reminders for {a.hours} hours",
        )
    )

    async def symptom(a: VitSymptom, ctx: Ctx) -> ToolResult:
        res = await _need(ctx, "vitalis").log_symptom(_set(a))
        cards = res.get("safety_cards") or []
        msg = "Logged the symptom in vitalis."
        if res.get("verified") is False:
            msg = "Sent the symptom to vitalis, but I could not confirm it was saved. Check it in vitalis."
        if cards:
            msg += " Vitalis showed safety guidance: open vitalis to read it."
        return _ok(msg, {"id": res.get("id"), "safety": bool(cards)}, link=ports.link("vitalis"))

    reg.register(
        FnTool(
            _spec(
                "vitalis.log_symptom",
                "Log a symptom in vitalis (text exactly as the user stated it). Needs approval.",
                VitSymptom,
                C,
                H,
                "vitalis",
                undo_note="no undo",
            ),
            symptom,
            lambda a: f"vitalis symptom: {a.symptom}",
        )
    )

    async def lab(a: VitLab, ctx: Ctx) -> ToolResult:
        res = await _need(ctx, "vitalis").log_lab(_set(a))
        msg = "Logged the lab result in vitalis."
        if res.get("verified") is False:
            msg = "Sent the lab result to vitalis, but I could not confirm it was saved. Check it in vitalis."
        return _ok(msg, {"id": res.get("id")}, link=ports.link("vitalis"))

    reg.register(
        FnTool(
            _spec(
                "vitalis.log_lab",
                "Log one lab result line in vitalis, exactly as printed. Needs approval.",
                VitLab,
                C,
                H,
                "vitalis",
                undo_note="no undo",
            ),
            lab,
            lambda a: f"vitalis lab: {a.analyte} {a.value}",
        )
    )


# ---- business-hub (assistant API v1, bearer token; read only) -------------------------------------------
class NoArgs(BaseModel):
    pass


def build_business_access(reg: ToolRegistry) -> None:
    async def pipeline(a: NoArgs, ctx: Ctx) -> ToolResult:
        p = await _need(ctx, "business_hub").pipeline()
        out = p.get("outreach") or {}
        bits = [f"{p.get('open_deals', 0)} open deals"]
        if isinstance(out, dict) and out.get("target") is not None:
            bits.append(f"outreach {out.get('done', 0)} of {out['target']} this week")
        for key, label in (("followups_due", "follow-ups due"), ("stale_deals", "stale deals")):
            if p.get(key):
                bits.append(f"{p[key]} {label}")
        if p.get("deadlines_14d"):
            bits.append(f"{p['deadlines_14d']} deadlines in 14 days")
        return _ok("Business pipeline: " + ", ".join(bits) + ".", p)

    reg.register(
        FnTool(
            _spec(
                "business_hub.pipeline",
                "Business snapshot: deals per stage, weekly outreach progress, follow-ups due, stale deals.",
                NoArgs,
                R,
                B,
                "business_hub",
            ),
            pipeline,
            lambda a: "Read the business pipeline",
        )
    )

    async def deadlines(a: NoArgs, ctx: Ctx) -> ToolResult:
        rows = await _need(ctx, "business_hub").deadlines()
        if not rows:
            return _ok("No application deadlines in the next 14 days.", [])
        late = sum(1 for r in rows if r.get("overdue"))
        head = "; ".join(_deadline_line({"title": r.get("program", "?"), **r}) for r in rows[:4])
        extra = f" ({late} overdue)" if late else ""
        return _ok(f"{len(rows)} application deadlines{extra}: {head}", rows)

    reg.register(
        FnTool(
            _spec(
                "business_hub.deadlines",
                "Application deadlines and next steps due within 14 days, soonest first, overdue included.",
                NoArgs,
                R,
                B,
                "business_hub",
            ),
            deadlines,
            lambda a: "Read business-hub deadlines",
        )
    )


# ---- focus-shield -------------------------------------------------------------------------------------
def build_focus_access(reg: ToolRegistry) -> None:
    async def notify_owner(a: NoArgs, ctx: Ctx) -> ToolResult:
        from personal_assistant.announce.ownership import describe_focus_shield

        via = await _need(ctx, "focus_shield").notify_via()
        return _ok(describe_focus_shield(via), {"notify_via": via})

    reg.register(
        FnTool(
            _spec(
                "focus_shield.notify_via",
                "Read who announces focus-shield reminders: the app (desktop pop-ups) or the assistant (spoken). Read only.",
                NoArgs,
                R,
                G,
                "focus_shield",
            ),
            notify_owner,
            lambda a: "Read the focus-shield notify_via setting",
        )
    )


# ---- momentum: direct edits of one task field ------------------------------------------------
PRIORITY_WORDS = {1: "high", 2: "normal", 3: "low"}


class MomPriority(BaseModel):
    task_id: int = Field(ge=1)
    priority: int = Field(ge=1, le=3, description="1 high, 2 normal, 3 low")


def build_momentum_edit_access(reg: ToolRegistry) -> None:
    async def set_priority(a: MomPriority, ctx: Ctx) -> ToolResult:
        change = getattr(_need(ctx, "momentum"), "set_task_priority", None)
        if change is None:
            return _fail(
                "Changing a task's priority is not available with this Planner. Nothing was changed."
            )
        res = await change(a.task_id, a.priority)
        title = str(res.get("title") or f"task {a.task_id}")[:120]
        return _ok(
            f"Priority of {title} set to {PRIORITY_WORDS[a.priority]}.", res, link=ports.link("momentum")
        )

    async def priority_preview(a: MomPriority, env: Any) -> str | None:
        if env.momentum is None:
            return None
        for t in await env.momentum.tasks(200):
            if t.get("id") == a.task_id and t.get("title"):
                return f"Set the priority of {t['title']} to {PRIORITY_WORDS[a.priority]}"
        return None

    reg.register(
        FnTool(
            _spec(
                "momentum.set_task_priority",
                "Set an existing momentum task's priority (task_id from momentum.tasks; 1 high, 2 normal, 3 low). "
                "Written directly once approved. Needs approval.",
                MomPriority,
                C,
                B,
                "momentum",
                undo_note="set it back the same way",
                # the user's own words only (the router): the model never edits a task it was not asked to (and a
                # set_* tool is model-visible only by a documented exception, tests/advice/test_loop_safety.py)
                model_callable=False,
            ),
            set_priority,
            lambda a: f"Set momentum task {a.task_id} priority to {PRIORITY_WORDS[a.priority]}",
            resolve=priority_preview,
        )
    )


def build_access(reg: ToolRegistry) -> None:
    build_momentum_access(reg)
    build_momentum_edit_access(reg)
    build_queue_access(reg)
    build_vitalis_access(reg)
    build_business_access(reg)
    build_focus_access(reg)
