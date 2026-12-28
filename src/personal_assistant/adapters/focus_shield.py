"""focus-shield adapter (port 8768), coded against contracts/http_schemas/focus_shield_assistant_v1.json."""

from __future__ import annotations

import re
from typing import Any

import httpx

from personal_assistant.adapters.base import JsonApi, SourceCfg, SourceUnavailable, as_object, as_rows


class FocusShieldAdapter:
    def __init__(
        self, cfg: SourceCfg | None = None, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self.cfg = cfg or SourceCfg.default("focus_shield")
        self.public = JsonApi(self.cfg.url, None, transport)
        self.api = JsonApi(self.cfg.url + "/api/assistant/v1", self.cfg.write_token_file, transport)

    async def status(self) -> Any:
        return await self.public.request("GET", "/api/status", auth=False)  # no token needed, Host check only

    async def categories(self) -> list[dict[str, Any]]:
        return as_rows(await self.api.request("GET", "/categories"), "categories")

    async def inbox(self, unread_only: bool = True, limit: int = 20) -> list[dict[str, Any]]:
        return as_rows(
            await self.api.request(
                "GET", "/inbox", params={"unread_only": str(unread_only).lower(), "limit": limit}
            ),
            "items",
        )

    async def log_distraction(self, body: dict[str, Any], key: str) -> dict[str, Any]:
        return as_object(
            await self.api.request("POST", "/distraction-logs", json=body, headers={"Idempotency-Key": key}),
            write=True,
        )

    async def log_life(self, body: dict[str, Any], key: str) -> dict[str, Any]:
        return as_object(
            await self.api.request("POST", "/life-logs", json=body, headers={"Idempotency-Key": key}),
            write=True,
        )

    async def undo(self, write_id: int | str) -> None:
        await self.api.request(
            "POST", f"/writes/{int(write_id)}/undo", json={}, headers={"Idempotency-Key": f"undo-{write_id}"}
        )

    async def notify_via(self) -> str:
        """Who shows focus-shield's reminders: "desktop" (the app pops them up) or "assistant" (inbox only, we speak).
        Read from the app's own settings page over HTTP (there is no JSON field for it); anything unclear raises, and
        the ownership contract treats that as "the app owns it" so a reminder is never spoken twice."""
        html = await self.public.request("GET", "/settings", auth=False, raw=True)
        m = re.search(r'<select[^>]*name="notify_via"[^>]*>(.*?)</select>', str(html), re.S)
        chosen = re.findall(r'<option value="(desktop|assistant)"\s+selected', m.group(1)) if m else []
        if len(chosen) != 1:
            raise SourceUnavailable("could not read the focus-shield notify_via setting")
        return str(chosen[0])
