"""`proactive.digest` (READ) and `proactive.set_budget` (LOW). Both are owner tools: neither is offered to the model.

The digest text is spoken or shown to the user and is never sent to a model, so a tool that returns it must not be
model-callable (a model call would put the text into a prompt). The budget is a user setting (CLI and API)."""

from __future__ import annotations

import time

from pydantic import BaseModel, Field

from personal_assistant.contracts.tools import DataClass, RiskTier, ToolResult, ToolSpec, UndoKind, UndoToken
from personal_assistant.proactive import view
from personal_assistant.proactive.settings import load_settings, update_settings
from personal_assistant.tools.base import Ctx, FnTool, ToolRegistry


class Empty(BaseModel):
    pass


class SetBudget(BaseModel):
    budget_per_day: int = Field(ge=0, le=50)


def build_proactive(reg: ToolRegistry) -> None:
    async def digest(a: Empty, ctx: Ctx) -> ToolResult:
        conn = getattr(ctx.env.settings, "conn", None)
        if conn is None:
            return ToolResult(ok=False, summary="The digest is not available here.")
        d = await view.preview(conn, ctx.env)
        return ToolResult(ok=True, summary=d.speak_text[:490], data=view.digest_json(d))

    async def set_budget(a: SetBudget, ctx: Ctx) -> ToolResult:
        conn = getattr(ctx.env.settings, "conn", None)
        if conn is None:
            return ToolResult(ok=False, summary="Settings are not available here.")
        prev = load_settings(conn).budget_per_day
        update_settings(conn, int(time.time()), budget_per_day=a.budget_per_day)
        return ToolResult(
            ok=True,
            summary=f"Budget set to {a.budget_per_day} unsolicited announcements per day.",
            undo=UndoToken(
                tool="proactive.set_budget", payload={"previous": prev}, expires_utc=int(time.time()) + 86400
            ),
        )

    async def undo(token: UndoToken, ctx: Ctx) -> ToolResult:
        conn = getattr(ctx.env.settings, "conn", None)
        if conn is None:
            return ToolResult(ok=False, summary="Settings are not available here.")
        prev = token.payload.get("previous")
        if not isinstance(prev, int):  # never invent the old value and call it restored
            return ToolResult(ok=False, summary="The old budget was not recorded, so nothing was changed.")
        update_settings(conn, int(time.time()), budget_per_day=prev)
        return ToolResult(ok=True, summary=f"Budget back to {prev} per day.")

    reg.register(
        FnTool(
            ToolSpec(
                name="proactive.digest",
                description="Compose today's digest (tasks, reminders, calendar, one balance and pipeline note). Owner only.",
                args_model=Empty,
                tier=RiskTier.READ,
                data_class=DataClass.GENERAL,
                source="proactive",
                undo=UndoKind.NONE,
                model_callable=False,
            ),
            digest,
            lambda a: "Compose today's digest",
        )
    )
    reg.register(
        FnTool(
            ToolSpec(
                name="proactive.set_budget",
                description="Set the daily cap on unsolicited announcements. Owner only, never offered to the model.",
                args_model=SetBudget,
                tier=RiskTier.LOW,
                data_class=DataClass.GENERAL,
                source="proactive",
                undo=UndoKind.LOCAL,
                model_callable=False,
            ),
            set_budget,
            lambda a: f"Set the daily announcement budget to {a.budget_per_day}",
            undo,
        )
    )
