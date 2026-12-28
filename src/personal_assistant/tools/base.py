"""Tool plumbing: environment, context, registry, and a function-backed Tool."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from pydantic import BaseModel

from personal_assistant.contracts.tools import ToolResult, ToolSpec, UndoToken


@dataclass
class ToolEnv:
    """Everything tools may touch. Fields are filled by app wiring; tests inject fakes."""

    momentum: Any = None
    vitalis: Any = None
    business_hub: Any = None
    business_hub_screen: Any = (
        None  # adapters.business_hub.BusinessHubScreen (checks web queries before they are sent)
    )
    focus_shield: Any = None
    wellbeing: Any = None
    jarvis: Any = None
    balance: Any = None  # adapters.balance.BalanceAdapter (read-only planner /api/balance)
    daybook: Any = None  # adapters.daybook.DaybookAdapter; None: the old single-entry LOG path
    balance_ledger: Any = None  # Planner copy ledger (tests inject one; default: the state dir)
    vitalis_ledger: Any = None  # the same for Vitalis copies (its forms have no Idempotency-Key either)
    clock: Any = (
        None  # () -> aware datetime: the assistant's own clock (set by Assistant; None: the wall clock)
    )
    memory: Any = None  # memory.store.MemoryStore
    notes: Any = None  # data.search.NotesSearch
    ops: Any = None  # OpsService
    approvals: Any = None  # agent.actions.ApprovalsImpl (set by build_runtime; queue.withdraw needs it)
    web: Any = None  # web search client
    web_extra: Any = None  # adapters.open_sources.OpenSources (Wikipedia, Open-Meteo, safe page reads)
    settings: Any = None  # memory.store.SettingsStore (source policies)
    breakers: dict[str, Any] = field(default_factory=dict)  # source -> CircuitBreaker (status endpoint)
    # -> the Planner reminders Jarvis itself spoke or notified in the last hours and that are still open
    # (set by announce.service.AnnouncerService; None when no announcer runs). The router's "snooze that" reads it.
    announced_reminders: Any = None


@dataclass
class Ctx:
    """Concrete ToolContext (turn_id, idempotency_key, tainted) plus the environment."""

    turn_id: UUID
    idempotency_key: str
    tainted: bool
    env: ToolEnv = field(default_factory=ToolEnv)
    source: str = "text"  # "voice" when the turn was spoken: a slow tool may answer within a shorter budget


RunFn = Callable[[Any, Ctx], Awaitable[ToolResult]]
UndoFn = Callable[[UndoToken, Ctx], Awaitable[ToolResult]]


PREVIEW_CHARS = 300
CUT = "..."


def fit_preview(text: str) -> str:
    """At most PREVIEW_CHARS; a cut is always marked, never silent."""
    return text if len(text) <= PREVIEW_CHARS else text[: PREVIEW_CHARS - len(CUT)] + CUT


class FnTool:
    def __init__(
        self,
        spec: ToolSpec,
        run: RunFn,
        preview: Callable[[Any], str],
        undo: UndoFn | None = None,
        resolve: Callable[[Any, Any], Awaitable[str | None]] | None = None,
    ) -> None:
        self._resolve = resolve
        self.spec = spec
        self._run = run
        self._preview = preview
        self._undo = undo

    def preview(self, args: BaseModel) -> str:
        return fit_preview(self._preview(args))

    async def resolved_preview(self, args: BaseModel, env: Any) -> str:
        """The preview with ids replaced by the title they point at (what the user actually approves). Falls back
        to the plain preview when the lookup fails or finds nothing."""
        if self._resolve is not None:
            try:
                text = await self._resolve(args, env)
            except Exception:
                text = None
            if text:
                return fit_preview(text)
        return self.preview(args)

    async def run(self, args: BaseModel, ctx: Ctx) -> ToolResult:
        return await self._run(args, ctx)

    async def undo(self, token: UndoToken, ctx: Ctx) -> ToolResult:
        if self._undo is None:
            return ToolResult(ok=False, summary="This action cannot be undone.")
        return await self._undo(token, ctx)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, FnTool] = {}

    def register(self, tool: FnTool) -> None:
        if tool.spec.name in self._tools:
            raise ValueError(f"duplicate tool {tool.spec.name}")
        self._tools[tool.spec.name] = tool

    def get(self, name: str) -> FnTool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def model_tools(self, platform: str) -> list[FnTool]:
        return [t for t in self._tools.values() if t.spec.model_callable and platform in t.spec.platforms]

    def openai_schemas(self, platform: str, allowed: set[str] | None = None) -> list[dict[str, Any]]:
        out = []
        for t in self.model_tools(platform):
            if allowed is not None and t.spec.name not in allowed:
                continue
            schema = t.spec.args_model.model_json_schema()
            schema.pop("title", None)
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": t.spec.name.replace(".", "__"),
                        "description": t.spec.description,
                        "parameters": schema,
                    },
                }
            )
        return out


def wire_name(name: str) -> str:
    return name.replace(".", "__")


def from_wire_name(name: str) -> str:
    return name.replace("__", ".", 1)


def now_utc() -> int:
    return int(time.time())
