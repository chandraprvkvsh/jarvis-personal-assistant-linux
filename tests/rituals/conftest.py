# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Rituals tests: in-memory assistant DB, a fake clock (UTC), no sockets, no real data."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from personal_assistant.data.db import connect
from personal_assistant.rituals.service import RitualsService

CANARY = "CANARY-REL-9c41e7"
TUESDAY = datetime(2026, 12, 22, 10, 0, tzinfo=UTC)  # week starts Monday 2026-12-21


class Clock:
    def __init__(self, dt: datetime = TUESDAY) -> None:
        self.dt = dt

    def __call__(self) -> datetime:
        return self.dt

    def advance(self, days: int = 0, hours: int = 0) -> None:
        self.dt += timedelta(days=days, hours=hours)

    def at(self, hour: int) -> None:
        self.dt = self.dt.replace(hour=hour, minute=0)


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture
def conn():
    return connect(":memory:")


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def svc(conn, clock):
    return RitualsService(conn, clock=clock, tz=UTC)
