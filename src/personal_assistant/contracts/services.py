"""Service protocols consumed by routers, UI and voice. FROZEN. Owner: SCAFFOLD."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Literal, Protocol, runtime_checkable
from uuid import UUID

from pydantic import BaseModel, Field

from personal_assistant.contracts.events import ChatEvent
from personal_assistant.contracts.ops import OpsSnapshot
from personal_assistant.contracts.settings import AppSettings
from personal_assistant.contracts.tools import ActionRecord


class MemoryItem(BaseModel):
    """Mirrors the `memories` table."""

    id: int
    text: str = Field(max_length=500)
    kind: Literal["fact", "preference"]
    origin: Literal["user", "assistant"]
    pinned: bool = False
    share_with_llm: bool = True
    created_utc: int
    updated_utc: int


class DocSource(BaseModel):
    """Mirrors the `doc_sources` table."""

    id: int
    path: str
    globs: str = "*.md,*.txt,*.pdf,*.docx"
    enabled: bool = True
    share_with_llm: bool = True
    last_scan_utc: int | None = None


class IngestStatus(BaseModel):
    """SCAFFOLD ASSUMPTION: the plan gives only 'status' for IngestService."""

    source_id: int | None = None
    running: bool = False
    documents: int = 0
    chunks: int = 0
    skipped: int = 0
    errors: int = 0
    last_scan_utc: int | None = None


@runtime_checkable
class AssistantService(Protocol):
    def run_turn(
        self, conversation_id: str, text: str, *, source: Literal["text", "voice"], tts_recent: bool = False
    ) -> AsyncIterator[ChatEvent]: ...

    async def cancel(self, turn_id: UUID) -> None: ...


@runtime_checkable
class ApprovalService(Protocol):
    async def pending(self) -> list[ActionRecord]: ...

    async def approve(self, action_id: UUID) -> ActionRecord: ...

    async def reject(self, action_id: UUID) -> ActionRecord: ...


@runtime_checkable
class ActionLog(Protocol):
    async def recent(self, limit: int = 100) -> list[ActionRecord]: ...

    async def undo(self, action_id: UUID) -> ActionRecord: ...


@runtime_checkable
class OpsService(Protocol):
    async def snapshot(self, *, refresh: bool = False) -> OpsSnapshot: ...


@runtime_checkable
class MemoryService(Protocol):
    """list/create/update/delete MemoryItem."""

    async def list_items(self, *, include_deleted: bool = False) -> list[MemoryItem]: ...

    async def create(self, text: str, *, kind: Literal["fact", "preference"] = "fact") -> MemoryItem: ...

    async def update(
        self,
        memory_id: int,
        *,
        text: str | None = None,
        pinned: bool | None = None,
        share_with_llm: bool | None = None,
    ) -> MemoryItem: ...

    async def delete(self, memory_id: int) -> None: ...


@runtime_checkable
class IngestService(Protocol):
    """list_sources/add_source/update_source/scan/status."""

    async def list_sources(self) -> list[DocSource]: ...

    async def add_source(self, path: str, *, globs: str | None = None) -> DocSource: ...

    async def update_source(
        self, source_id: int, *, enabled: bool | None = None, share_with_llm: bool | None = None
    ) -> DocSource: ...

    async def scan(self, source_id: int) -> IngestStatus: ...

    async def status(self) -> list[IngestStatus]: ...


@runtime_checkable
class SettingsService(Protocol):
    async def get(self) -> AppSettings: ...

    async def put(self, s: AppSettings) -> AppSettings: ...


class Services(BaseModel, arbitrary_types_allowed=True):  # app.state.services
    assistant: AssistantService
    approvals: ApprovalService
    actions: ActionLog
    ops: OpsService
    memory: MemoryService
    ingest: IngestService
    settings: SettingsService
