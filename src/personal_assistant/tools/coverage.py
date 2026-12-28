"""Three READ tools for app features that had no tool.

- focus_shield.inbox: Focus Shield's unread notices (kind and title only; a notice's body never leaves the app here).
- business_hub.deal_status: one deal by name: stage, how long, next step. Read from the same deal list as
  business_hub.deals; closed deals are looked at only when no open deal matches.
- momentum.time_blocks: today's committed time blocks from the Planner (read-only database view).

All three are READ tools in their app's existing data class and source, so the source switches, the kill switch, the
taint rules and the consent categories that already cover those apps cover these too. None writes anything.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from personal_assistant.agent import fuzzy
from personal_assistant.config import user_tz
from personal_assistant.contracts.tools import DataClass, RiskTier, ToolResult, ToolSpec, UndoKind
from personal_assistant.tools.base import Ctx, FnTool, ToolRegistry

MATCH_MIN = 0.55  # the fast path's own bar for "this title is what was said" (agent/fuzzy.pick)
MAX_MATCHES = 3


class NoArgs(BaseModel):
    pass


class InboxQ(BaseModel):
    limit: int = Field(default=20, ge=1, le=20)


class DealQ(BaseModel):
    name: str = Field(min_length=2, max_length=80)


def _spec(name: str, desc: str, args: type[BaseModel], dc: DataClass, source: str) -> ToolSpec:
    return ToolSpec(
        name=name, description=desc, args_model=args, tier=RiskTier.READ, data_class=dc, source=source,
        undo=UndoKind.NONE,
    )  # fmt: skip


def _need(ctx: Ctx, name: str) -> Any:
    adapter = getattr(ctx.env, name, None)
    if adapter is None:
        raise RuntimeError(f"{name} is not configured")
    return adapter


def _deal_text(d: dict[str, Any]) -> str:
    return f"{d.get('title') or ''} {d.get('org_name') or ''}".strip()


def find_deals(name: str, rows: Any) -> list[dict[str, Any]]:
    """The deals whose title or organisation is what was said: the best match and any others as close, at most three."""
    deals = [d for d in rows if isinstance(d, dict)] if isinstance(rows, list) else []
    ranked = [(s, d) for s, d in fuzzy.rank(name, deals, _deal_text) if s >= MATCH_MIN]
    if not ranked:
        return []
    best = ranked[0][0]
    return [d for s, d in ranked if s >= best - 0.12][:MAX_MATCHES]


def _slim_deal(d: dict[str, Any]) -> dict[str, Any]:
    nxt = d.get("next_task")
    return {
        "id": d.get("id"),
        "title": d.get("title"),
        "org_name": d.get("org_name"),
        "stage": d.get("stage"),
        "stage_changed_utc": d.get("stage_changed_utc"),
        "next_task": {"title": nxt.get("title"), "due_date": nxt.get("due_date")}
        if isinstance(nxt, dict)
        else None,
    }


def build_coverage(reg: ToolRegistry) -> None:
    async def inbox(a: InboxQ, ctx: Ctx) -> ToolResult:
        rows = await _need(ctx, "focus_shield").inbox(True, a.limit)
        items = [
            {"kind": r.get("kind"), "title": r.get("title"), "created_utc": r.get("created_utc")}
            for r in rows
            if isinstance(r, dict)
        ]
        if not items:
            return ToolResult(ok=True, summary="Focus Shield has no unread notices.", data=[])
        return ToolResult(ok=True, summary=f"Focus Shield: {len(items)} unread notices.", data=items)

    reg.register(
        FnTool(
            _spec(
                "focus_shield.inbox",
                "Focus Shield's unread notices (check-in due, weekly review ready, over-limit alerts): kind and title.",
                InboxQ,
                DataClass.GENERAL,
                "focus_shield",
            ),
            inbox,
            lambda a: "Read the Focus Shield inbox",
        )
    )

    async def deal_status(a: DealQ, ctx: Ctx) -> ToolResult:
        fh = _need(ctx, "business_hub")
        open_rows = await fh.deals(None, 50)
        found = find_deals(a.name, open_rows)
        if not found:  # a deal that was won or lost still has a status
            for stage in ("won", "lost"):
                found = find_deals(a.name, await fh.deals(stage, 50))
                if found:
                    break
        data = {
            "query": a.name,
            "matches": [_slim_deal(d) for d in found],
            "open": [str(d.get("title") or "")[:80] for d in open_rows if isinstance(d, dict)][:10]
            if not found
            else [],
        }
        if not found:
            return ToolResult(ok=True, summary="No business-hub deal matches that name.", data=data)
        head = "; ".join(f"{d.get('title')}: {d.get('stage')}" for d in found)
        return ToolResult(ok=True, summary=f"Business-hub deal status: {head}"[:480], data=data)

    reg.register(
        FnTool(
            _spec(
                "business_hub.deal_status",
                "Status of ONE business-hub deal, lead or investor by name: stage, days in stage, next step. Use for "
                "'what's the status of <name>' / 'where are we with <name>'.",
                DealQ,
                DataClass.BUSINESS,
                "business_hub",
            ),
            deal_status,
            lambda a: f"Read the business-hub deal status for {a.name!r}",
        )
    )

    async def time_blocks(a: NoArgs, ctx: Ctx) -> ToolResult:
        rows = await _need(ctx, "momentum").time_blocks_today()
        blocks = [
            {k: r.get(k) for k in ("title", "start_local", "end_local", "status", "kind")}
            for r in rows
            if isinstance(r, dict)
        ]
        data = {"blocks": blocks, "now_local": datetime.now(user_tz()).strftime("%H:%M")}
        n = len(blocks)
        return ToolResult(
            ok=True, summary=f"{n} time block{'' if n == 1 else 's'} on today's plan.", data=data
        )

    reg.register(
        FnTool(
            _spec(
                "momentum.time_blocks",
                "Today's time blocks on the Planner's calendar (committed and done), with local start and end times.",
                NoArgs,
                DataClass.BUSINESS,
                "momentum",
            ),
            time_blocks,
            lambda a: "Read today's time blocks",
        )
    )
