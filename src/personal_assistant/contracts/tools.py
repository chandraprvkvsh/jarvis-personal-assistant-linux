"""Tool registry contract. FROZEN. Owner: SCAFFOLD."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal, Protocol, runtime_checkable
from uuid import UUID

from pydantic import BaseModel, Field


class RiskTier(StrEnum):
    READ = "read"
    LOW = "low"
    CONFIRM = "confirm"


class DataClass(StrEnum):
    GENERAL = "general"
    HEALTH = "health"
    MENTAL_HEALTH = "mental_health"
    BUSINESS = "business"
    NOTES = "notes"
    DESKTOP = "desktop"
    WEB = "web"


class UndoKind(StrEnum):
    NONE = "none"
    REMOTE = "remote"
    LOCAL = "local"


class ToolSpec(BaseModel, frozen=True):
    name: str = Field(pattern=r"^[a-z_]+\.[a-z_]+$")
    description: str = Field(max_length=300)
    args_model: type[BaseModel]
    tier: RiskTier
    data_class: DataClass
    source: str  # policy key
    undo: UndoKind
    undo_note: str | None = None
    model_callable: bool = True
    timeout_s: float = 30.0
    platforms: frozenset[str] = frozenset({"linux", "darwin"})


class UndoToken(BaseModel):
    tool: str
    payload: dict[str, Any]
    expires_utc: int


class ToolResult(BaseModel):
    ok: bool
    summary: str = Field(max_length=500)  # shown to the user, written by us, not the model
    data: Any = None  # always wrapped as DATA before it reaches the model
    undo: UndoToken | None = None
    link: str | None = None
    withheld: bool = False


class ActionRecord(BaseModel):
    id: UUID
    turn_id: UUID
    tool: str
    args: dict[str, Any]
    preview: str
    tier: RiskTier
    status: Literal["proposed", "approved", "rejected", "running", "succeeded", "failed", "undone", "expired"]
    result: ToolResult | None = None
    created_utc: int
    decided_utc: int | None = None


@runtime_checkable
class ToolContext(Protocol):
    """Minimal per-call context. SCAFFOLD ASSUMPTION: the plan names ToolContext but does not define it."""

    turn_id: UUID
    idempotency_key: str
    tainted: bool


@runtime_checkable
class Tool(Protocol):
    spec: ToolSpec

    def preview(self, args: BaseModel) -> str: ...

    async def run(self, args: BaseModel, ctx: ToolContext) -> ToolResult: ...

    async def undo(self, token: UndoToken, ctx: ToolContext) -> ToolResult: ...
