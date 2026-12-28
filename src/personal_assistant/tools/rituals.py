"""`rituals.week_review`, `rituals.evening`, `rituals.due` (READ), `rituals.add_decision` (CONFIRM) and
`rituals.evening_answer` (CONFIRM, NOT model-callable, only the user's spoken or typed answer during an evening review, proposed by the loop's evening path, can create it).

Model-visible only where safe: general and startup rows. There is deliberately NO tool that reads a relationship item, a
person, a date, a preference, an appreciation, a connection moment or an if-then reminder; those are owner UI, CLI and
voice-direct only. A structural test (tests/rituals/test_consent.py) fails if any registered tool can read those tables.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field

from personal_assistant.contracts.tools import DataClass, RiskTier, ToolResult, ToolSpec, UndoKind
from personal_assistant.rituals.models import RitualError
from personal_assistant.tools.base import Ctx, FnTool, ToolRegistry

NOT_CONFIGURED = "Rituals: unavailable: not configured"


class Empty(BaseModel):
    pass


class AddDecision(BaseModel):
    decision: str = Field(min_length=1, max_length=300)
    options: list[Annotated[str, Field(min_length=1, max_length=120)]] = Field(
        default_factory=list, max_length=6
    )
    # optional; never ask for them before saving, the user can add them later
    confidence: int | None = Field(
        default=None, ge=1, le=99, description="the owner's confidence this works out, percent, only if said"
    )
    check_back_date: str | None = Field(
        default=None, pattern=r"^\d{4}-\d{2}-\d{2}$", description="only if the owner said one"
    )
    category: Literal["general", "startup"] = "general"


class LogDecision(BaseModel):
    """The user's own "log a decision: X" (router only): saved with one yes, details optional."""

    decision: str = Field(min_length=1, max_length=300)
    confidence: int | None = Field(default=None, ge=1, le=99)
    check_back_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")
    category: Literal["general", "startup"] = "general"


class DecisionDetails(BaseModel):
    decision_id: int = Field(ge=1)
    confidence: int | None = Field(default=None, ge=1, le=99)
    check_back_date: str | None = Field(default=None, pattern=r"^\d{4}-\d{2}-\d{2}$")


def _saved(did: int, confidence: int | None, cb: str | None) -> str:
    bits = [f"{confidence}% confident" if confidence else "", f"check back on {cb}" if cb else ""]
    said = ", ".join(b for b in bits if b)
    return f"Saved decision #{did}" + (f" ({said})." if said else ".")


class EveningAnswer(BaseModel):
    question: Literal["well", "open", "letgo"]
    text: str = Field(min_length=1, max_length=1000)
    category: Literal["general", "startup", "health", "relationship"] = "general"


PRIVATE_EVENING = ("health", "relationship")
EVENING_LABELS = {"well": "what went well", "open": "what is still open", "letgo": "what to let go of"}


def evening_answer_preview(a: EveningAnswer) -> str:
    """The approval card's text. A private answer is not repeated (the card may be read aloud)."""
    label = EVENING_LABELS[a.question]
    if a.category in PRIVATE_EVENING:
        return f"Save your private evening answer ({label})"
    startup = ", startup" if a.category == "startup" else ""
    return f"Save your evening answer ({label}{startup}): {a.text}"


def _details_preview(confidence: int | None, cb: str | None) -> str:
    bits = [f"{confidence}% confident" if confidence else "", f"check back {cb}" if cb else ""]
    said = ", ".join(b for b in bits if b)
    return f" ({said})" if said else " (no confidence or check-back date)"


def _service(ctx: Ctx) -> Any:
    svc = getattr(ctx.env, "rituals", None)
    if svc is not None:
        return svc
    conn = getattr(getattr(ctx.env, "memory", None), "conn", None)
    if conn is None:
        return None
    from personal_assistant.rituals.service import RitualsService

    svc = RitualsService(conn)
    ctx.env.rituals = svc  # type: ignore[attr-defined]  # cached for the life of this environment
    return svc


def _spec(
    name: str, desc: str, args: type[BaseModel], tier: RiskTier, *, model_callable: bool = True
) -> ToolSpec:
    return ToolSpec(
        name=name, description=desc, args_model=args, tier=tier, data_class=DataClass.GENERAL,
        source="rituals", undo=UndoKind.NONE, model_callable=model_callable,
    )  # fmt: skip


def build_rituals(reg: ToolRegistry) -> None:
    async def week_review(a: Empty, ctx: Ctx) -> ToolResult:
        svc = _service(ctx)
        if svc is None:
            return ToolResult(ok=False, summary=NOT_CONFIGURED)
        env = ctx.env
        from personal_assistant.rituals.sources import adapter_sources

        srcs = adapter_sources(
            momentum=env.momentum, focus_shield=env.focus_shield, balance=env.balance, now=svc.now()
        )
        rev = await svc.week.start(srcs, persist=False)
        mine = {q: x for q, x in rev["answers"].items() if x["category"] in ("general", "startup")}
        data = {
            "week_start": rev["week_start"],
            "summary": rev["summary"],
            "questions": rev["questions"],
            "answers_so_far": mine,
            "last_weeks": svc.week.history(4, model_safe=True),
        }
        return ToolResult(
            ok=True,
            summary="This week's review summary and your recent answers (private answers withheld).",
            data=data,
        )

    async def evening(a: Empty, ctx: Ctx) -> ToolResult:
        svc = _service(ctx)
        if svc is None:
            return ToolResult(ok=False, summary=NOT_CONFIGURED)
        env = ctx.env
        from personal_assistant.rituals.sources import evening_sources

        srcs = evening_sources(
            momentum=getattr(env, "momentum", None),
            focus_shield=getattr(env, "focus_shield", None),
            now=svc.now(),
        )
        ev = await svc.evening.start(srcs)
        mine = {q: x for q, x in ev["answers"].items() if x["category"] in ("general", "startup")}
        data = {
            "day": ev["day"], "summary": ev["summary"], "questions": ev["questions"], "answers_so_far": mine,
            "last_evenings": svc.evening.history(7, model_safe=True),
        }  # fmt: skip
        return ToolResult(
            ok=True,
            summary="Today's evening review summary and recent answers (private answers withheld).",
            data=data,
        )

    async def evening_answer(a: EveningAnswer, ctx: Ctx) -> ToolResult:
        svc = _service(ctx)
        if svc is None:
            return ToolResult(ok=False, summary=NOT_CONFIGURED)
        try:
            svc.evening.answer(a.question, a.text, a.category)
        except RitualError as e:
            return ToolResult(ok=False, summary=f"Could not save the answer: {e}"[:490])
        return ToolResult(ok=True, summary=f"Saved your evening answer ({EVENING_LABELS[a.question]}).")

    async def due(a: Empty, ctx: Ctx) -> ToolResult:
        svc = _service(ctx)
        if svc is None:
            return ToolResult(ok=False, summary=NOT_CONFIGURED)
        items = svc.due_model_visible()
        data = [{"kind": p.kind, "text": p.text, "priority": p.priority, "id": p.id} for p in items]
        return ToolResult(
            ok=True, summary=f"{len(items)} ritual item{'' if len(items) == 1 else 's'} due today.", data=data
        )

    async def add_decision(a: AddDecision, ctx: Ctx) -> ToolResult:
        svc = _service(ctx)
        if svc is None:
            return ToolResult(ok=False, summary=NOT_CONFIGURED)
        try:
            did = svc.decisions.add_decision(
                a.decision, a.options, a.confidence, a.check_back_date, category=a.category, origin="model"
            )
        except RitualError as e:
            return ToolResult(ok=False, summary=f"Could not save the decision: {e}"[:490])
        return ToolResult(ok=True, summary=_saved(did, a.confidence, a.check_back_date), data={"id": did})

    async def log_decision(a: LogDecision, ctx: Ctx) -> ToolResult:
        svc = _service(ctx)
        if svc is None:
            return ToolResult(ok=False, summary=NOT_CONFIGURED)
        try:
            did = svc.decisions.add_decision(
                a.decision, [], a.confidence, a.check_back_date, category=a.category, origin="owner"
            )
        except RitualError as e:
            return ToolResult(ok=False, summary=f"Could not save the decision: {e}"[:490])
        return ToolResult(ok=True, summary=_saved(did, a.confidence, a.check_back_date), data={"id": did})

    async def decision_details(a: DecisionDetails, ctx: Ctx) -> ToolResult:
        svc = _service(ctx)
        if svc is None:
            return ToolResult(ok=False, summary=NOT_CONFIGURED)
        try:
            svc.decisions.set_details(a.decision_id, confidence=a.confidence, check_back=a.check_back_date)
        except RitualError as e:
            return ToolResult(ok=False, summary=f"Could not update the decision: {e}"[:490])
        row = svc.decisions.get(a.decision_id) or {}
        summary = (
            f"Updated decision #{a.decision_id}"
            + _details_preview(row.get("confidence"), row.get("check_back"))
            + "."
        )
        return ToolResult(ok=True, summary=summary, data={"id": a.decision_id})

    reg.register(
        FnTool(
            _spec(
                "rituals.week_review",
                "This week's review: a counts-only summary, the three questions and the last 4 weeks of the owner's general/startup answers.",
                Empty,
                RiskTier.READ,
            ),
            week_review,
            lambda a: "Read this week's review summary",
        )
    )
    reg.register(
        FnTool(
            _spec(
                "rituals.evening",
                "Today's evening review: a counts-only summary of the day, the three questions and the last 7 evenings of the owner's general/startup answers. Read-only; answers are recorded by the owner.",
                Empty,
                RiskTier.READ,
            ),
            evening,
            lambda a: "Read today's evening review summary",
        )
    )
    reg.register(
        FnTool(
            _spec(
                "rituals.evening_answer",
                "Save the owner's own answer to one evening-review question. Owner only: never offered to the model.",
                EveningAnswer,
                RiskTier.CONFIRM,
                model_callable=False,
            ),
            evening_answer,
            lambda a: evening_answer_preview(a),
        )
    )
    reg.register(
        FnTool(
            _spec(
                "rituals.due",
                "What ritual items are due today (weekly review, decision check-backs). Personal-life items are never included.",
                Empty,
                RiskTier.READ,
            ),
            due,
            lambda a: "Read what is due today",
        )
    )
    reg.register(
        FnTool(
            _spec(
                "rituals.add_decision",
                "Save a decision in the owner's journal: options, the owner's confidence percent and a check-back date.",
                AddDecision,
                RiskTier.CONFIRM,
            ),
            add_decision,
            lambda a: (
                f"Save decision to the journal: {a.decision}"
                + _details_preview(a.confidence, a.check_back_date)
            ),
        )
    )
    reg.register(
        FnTool(
            _spec(
                "rituals.log_decision",
                "Save the owner's own 'log a decision: ...' to the journal (confidence and check-back optional). Owner only.",
                LogDecision,
                RiskTier.CONFIRM,
                model_callable=False,
            ),
            log_decision,
            lambda a: (
                f"Save {'startup ' if a.category == 'startup' else ''}decision to the journal: {a.decision}"
                + _details_preview(a.confidence, a.check_back_date)
            ),
        )
    )
    reg.register(
        FnTool(
            _spec(
                "rituals.decision_details",
                "Add a confidence and/or a check-back date to a decision the owner just logged. Owner only.",
                DecisionDetails,
                RiskTier.LOW,
                model_callable=False,
            ),
            decision_details,
            lambda a: (
                f"Add to decision #{a.decision_id}:" + _details_preview(a.confidence, a.check_back_date)
            ),
        )
    )
