"""business-hub adapter (port 8767), coded against contracts/http_schemas/business_hub_assistant_v1.json."""

from __future__ import annotations

from typing import Any

import httpx

from personal_assistant.adapters.base import (
    BAD_ANSWER,
    JsonApi,
    SourceCfg,
    SourceUnavailable,
    as_object,
    as_rows,
)


class BusinessHubAdapter:
    def __init__(
        self, cfg: SourceCfg | None = None, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self.cfg = cfg or SourceCfg.default("business_hub")
        self.read_api = JsonApi(self.cfg.url, self.cfg.token_file, transport)  # existing /api/summary token
        self.api = JsonApi(
            self.cfg.url + "/api/assistant/v1", self.cfg.write_token_file, transport
        )  # separate token

    async def summary(self) -> Any:
        return await self.read_api.request("GET", "/api/summary")

    async def pipeline(self) -> dict[str, Any]:
        return as_object(await self.api.request("GET", "/pipeline"))

    async def deadlines(self) -> list[dict[str, Any]]:
        return as_rows(await self.api.request("GET", "/deadlines"), "deadlines")

    async def deals(self, stage: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        return as_rows(
            await self.api.request("GET", "/deals", params={"stage": stage, "limit": limit}), "deals"
        )

    async def applications(self, status: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        return as_rows(
            await self.api.request("GET", "/applications", params={"status": status, "limit": limit}),
            "applications",
        )

    async def tasks(
        self, status: str = "open", due_on_or_before: str | None = None, limit: int = 20
    ) -> list[dict[str, Any]]:
        return as_rows(
            await self.api.request(
                "GET",
                "/tasks",
                params={"status": status, "due_on_or_before": due_on_or_before, "limit": limit},
            ),
            "tasks",
        )

    async def add_task(self, body: dict[str, Any], key: str) -> dict[str, Any]:
        return as_object(
            await self.api.request("POST", "/tasks", json=body, headers={"Idempotency-Key": key}), write=True
        )

    async def complete_task(self, task_id: int, key: str) -> dict[str, Any]:
        return as_object(
            await self.api.request(
                "POST", f"/tasks/{int(task_id)}/complete", json={}, headers={"Idempotency-Key": key}
            ),
            write=True,
        )

    async def log_interaction(self, body: dict[str, Any], key: str) -> dict[str, Any]:
        return as_object(
            await self.api.request("POST", "/interactions", json=body, headers={"Idempotency-Key": key}),
            write=True,
        )

    async def undo(self, write_id: int | str) -> None:
        try:
            await self.api.request(
                "POST",
                f"/writes/{int(write_id)}/undo",
                json={},
                headers={"Idempotency-Key": f"undo-{write_id}"},
            )
        except SourceUnavailable as exc:
            raise SourceUnavailable(f"undo failed: {exc}") from None


class BusinessHubScreen:
    """Asks Business Hub whether texts quote its data. A POST that computes and writes nothing, so it is kept apart from the
    adapter's writes (like adapters/vitalis_safety.py) and no uncertain-write rule applies to it."""

    def __init__(
        self, cfg: SourceCfg | None = None, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        cfg = cfg or SourceCfg.default("business_hub")
        self.api = JsonApi(cfg.url + "/api/assistant/v1", cfg.write_token_file, transport)

    async def screen(self, texts: list[str]) -> list[list[str]]:
        """For each text, the kinds of CRM data it quotes (contact, business, amount)."""
        data = as_object(await self.api.request("POST", "/screen", json={"texts": texts}))
        rows = data.get("matches")
        if not isinstance(rows, list) or not all(
            isinstance(r, list) and all(isinstance(k, str) for k in r) for r in rows
        ):
            raise SourceUnavailable(BAD_ANSWER)
        return rows
