"""What Momentum holds beyond open tasks, goals and reminders: projects, habits, finished and overdue tasks, and what the
owner wrote about themselves there. Read-only database views (adapters/momentum.py `records`); nothing here writes.

`momentum.records` is offered to the model like the other Momentum reads. `momentum.about_me` is not: those notes may be
about health or a relationship, so they are only ever shown to the user, by code (agent/momentum_reads.py).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel

from personal_assistant.contracts.tools import DataClass, RiskTier, ToolResult, ToolSpec, UndoKind
from personal_assistant.tools.base import Ctx, FnTool, ToolRegistry

What = Literal["overdue", "projects", "habits", "done"]


class RecordsQ(BaseModel):
    what: What


class NoArgs(BaseModel):
    pass


def _momentum(ctx: Ctx) -> Any:
    adapter = getattr(ctx.env, "momentum", None)
    if adapter is None:
        raise RuntimeError("momentum is not configured")
    return adapter


def build_momentum_records(reg: ToolRegistry) -> None:
    async def records(a: RecordsQ, ctx: Ctx) -> ToolResult:
        rows = await _momentum(ctx).records(a.what)
        noun = {"overdue": "overdue tasks", "done": "finished tasks"}.get(a.what, a.what)
        return ToolResult(ok=True, summary=f"Momentum {noun}: {len(rows)}.", data=rows)

    async def about(a: NoArgs, ctx: Ctx) -> ToolResult:
        rows = await _momentum(ctx).records("about")
        return ToolResult(ok=True, summary=f"Momentum notes about you: {len(rows)}.", data=rows)

    def spec(name: str, desc: str, args: type[BaseModel], **kw: Any) -> ToolSpec:
        return ToolSpec(
            name=name, description=desc, args_model=args, tier=RiskTier.READ, data_class=DataClass.BUSINESS,
            source="momentum", undo=UndoKind.NONE, **kw,
        )  # fmt: skip

    reg.register(
        FnTool(
            spec(
                "momentum.records",
                "Momentum's projects, habits (repeating reminders), overdue tasks, or tasks finished lately. Use for "
                "'what projects am I working on', 'what are my habits', 'what did I finish this week'.",
                RecordsQ,
            ),
            records,
            lambda a: f"Read Momentum: {a.what}",
        )
    )
    reg.register(
        FnTool(
            spec(
                "momentum.about_me",
                "What the owner wrote about themselves in Momentum.",
                NoArgs,
                model_callable=False,
            ),
            about,
            lambda a: "Read what you wrote about yourself in Momentum",
        )
    )
