"""A fake planner for the Balance adapter: synthetic data only."""

from __future__ import annotations

from typing import Any

import httpx

from personal_assistant.adapters.balance import BalanceAdapter
from personal_assistant.adapters.base import SourceCfg


def row(metric, area, target, done, *, planned=0, met=False, available=True, label="x"):
    return {"metric": metric, "area": area, "label": label, "target": target, "done": done, "planned": planned,
            "met": met, "available": available, "sentence": "ignored " + label, "note": ""}  # fmt: skip


def week_json(**over: Any) -> dict[str, Any]:
    d: dict[str, Any] = {
        "schema_version": 1,
        "week": {"start": "2026-12-14", "end": "2026-12-20", "tz": "UTC"},
        "today": "2026-12-18",
        "days_left": 3,
        "rows": [
            row("deep_work", "startup", 4, 3),
            row("outreach", "startup", 10, None, available=False),
            row("exercise", "body", 3, 0),
            row("sleep", "body", 5, 2),
            row("quality_time", "relationship", 2, 1),
            row("rest", "rest", 1, 1, met=True),
        ],
        "summary": "x",
        "early_warning": None,
        "suggestions": [],
        "sources": [],
    }
    d.update(over)
    return d


class FakePlanner:
    def __init__(self, body: Any = None, *, status: int = 200, raw: bytes | None = None, health: int = 200):
        self.body, self.status, self.raw, self.health = (
            week_json() if body is None else body,
            status,
            raw,
            health,
        )
        self.paths: list[str] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.paths.append(f"{request.method} {request.url.path}")
        assert "authorization" not in request.headers
        if request.url.path == "/api/health":
            return httpx.Response(self.health, json={"status": "ok"})
        if request.url.path == "/api/balance":
            if self.raw is not None:
                return httpx.Response(
                    self.status, content=self.raw, headers={"content-type": "application/json"}
                )
            return httpx.Response(self.status, json=self.body)
        return httpx.Response(404)

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handler)

    def adapter(self) -> BalanceAdapter:
        return BalanceAdapter(SourceCfg.default("momentum"), transport=self.transport())
