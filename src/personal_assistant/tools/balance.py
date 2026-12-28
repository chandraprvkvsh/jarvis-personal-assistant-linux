"""`balance.week`: the user's weekly counts against their own targets, read-only (planner /api/balance)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from personal_assistant.agent.balance_brief import tool_result
from personal_assistant.contracts.tools import DataClass, RiskTier, ToolResult, ToolSpec, UndoKind
from personal_assistant.tools.base import Ctx, FnTool, ToolRegistry


class Empty(BaseModel):
    pass


class BalanceLog(BaseModel):
    kind: Literal["deep_work", "rest"]
    minutes: int = Field(ge=1, le=1440)


_KIND_WORDS = {"deep_work": "deep work", "rest": "rest"}


def _span(minutes: int) -> str:
    """The read-back says what the user said: "2 hours", "90 minutes", "1 hour"."""
    if minutes % 60 == 0:
        h = minutes // 60
        return f"{h} hour{'' if h == 1 else 's'}"
    return f"{minutes} minutes"


def build_balance(reg: ToolRegistry) -> None:
    async def week(a: Empty, ctx: Ctx) -> ToolResult:
        adapter = ctx.env.balance
        if adapter is None:
            return ToolResult(ok=False, summary="Balance: unavailable: not configured")
        rep = await adapter.snapshot()
        if not rep.available:
            return ToolResult(ok=False, summary=f"Balance: unavailable: {rep.reason}"[:490])
        assert rep.week is not None
        return tool_result(
            rep.week
        )  # full local result; the loop filters it per consent category for the model

    reg.register(
        FnTool(
            ToolSpec(
                name="balance.week",
                description="This week's counts against the owner's own targets (startup, body, relationship, rest), facts only.",
                args_model=Empty,
                tier=RiskTier.READ,
                data_class=DataClass.BUSINESS,  # per-row consent is applied inside the loop; HEALTH here would force approval
                source="balance",
                undo=UndoKind.NONE,
            ),
            week,
            lambda a: "Read this week's Balance counts",
        )
    )

    async def log(a: BalanceLog, ctx: Ctx) -> ToolResult:
        """ "log deep work 90 minutes" is a Balance entry in the Planner, not a note."""
        from personal_assistant.adapters.base import SourceUnavailable
        from personal_assistant.config import user_tz

        adapter = ctx.env.balance
        if adapter is None:
            return ToolResult(ok=False, summary="Balance: unavailable: not configured")
        day = datetime.now(user_tz()).date().isoformat()
        try:
            res = await adapter.log(a.kind, a.minutes, day)
        except SourceUnavailable as exc:
            return ToolResult(ok=False, summary=f"Not logged: {exc}"[:490])
        return ToolResult(
            ok=True,
            summary=f"Logged {_KIND_WORDS[a.kind]} for {a.minutes} minutes in the Planner's Balance.",
            data=res,
        )

    reg.register(
        FnTool(
            ToolSpec(
                name="balance.log",
                description="Log deep work or rest minutes for today in the Planner's Balance.",
                args_model=BalanceLog,
                tier=RiskTier.CONFIRM,  # read-back first, written only after the user's yes
                data_class=DataClass.BUSINESS,
                source="balance",
                undo=UndoKind.NONE,
                undo_note="remove the entry on the Planner's Balance page",
            ),
            log,
            lambda a: f"Log {_span(a.minutes)} of {_KIND_WORDS[a.kind]} to the Planner's Balance",
        )
    )
