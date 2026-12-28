"""Ops board contract. FROZEN. Owner: SCAFFOLD."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class OpsItem(BaseModel):
    """One row on a card. SCAFFOLD ASSUMPTION: the plan names OpsItem but gives no fields."""

    label: str
    value: str | None = None
    detail: str | None = None
    link: str | None = None


class OpsCard(BaseModel):
    id: str
    title: str
    state: Literal["ok", "stale", "unavailable"]
    reason: str | None = None  # required in practice when state != "ok"
    items: list[OpsItem] = Field(default_factory=list)
    link: str | None = None
    fetched_utc: int


class OpsSnapshot(BaseModel):
    cards: list[OpsCard]
    generated_utc: int
