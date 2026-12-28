"""`/api/v1/plugins`: READ-ONLY state for the console page. There is deliberately no POST/PUT/DELETE and no WebSocket:
trusting and enabling happen only in `pa plugins` (a structural test enforces it). Ids, titles, owner-visible texts and
states only; never tokens. Plug-in output appears only on `/{id}/last-result`: the OWNER-ONLY view (protocol 1.1
`owner_text` and the plug-in's own error messages), which the model never sees. It needs the session (AuthMiddleware) AND
a request from the console page itself (allowed Origin or `Sec-Fetch-Site: same-origin`), is never cached, and its text
must be rendered as text (textContent), never as HTML."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any, TypeVar

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from personal_assistant.plugins.catalog import PluginCatalog, PluginInfo, default_catalog
from personal_assistant.plugins.manifest import ID_RE, display_name
from personal_assistant.security.auth import COOKIE, api_guard, origin_ok

router = APIRouter(prefix="/api/v1/plugins", dependencies=[Depends(api_guard)])
STATUS_TIMEOUT_S = 10.0  # reading manifests, hashing code and expanding calendars happens off the event loop
T = TypeVar("T")


async def _off_loop(fn: Callable[[], T]) -> T:
    try:
        return await asyncio.wait_for(asyncio.to_thread(fn), STATUS_TIMEOUT_S)
    except TimeoutError:
        raise HTTPException(504, "reading plug-in state took too long; try `pa plugins list`") from None


def _catalog(request: Request) -> PluginCatalog:
    cat = getattr(request.app.state, "plugin_catalog", None)
    return cat if isinstance(cat, PluginCatalog) else default_catalog()


def _row(cat: PluginCatalog, i: PluginInfo) -> dict[str, Any]:
    m = i.manifest
    row: dict[str, Any] = {
        "id": i.id,
        "status": i.status,
        "enabled": i.enabled,
        "trusted": i.pinned,
        "error": i.error,
    }
    if m is not None:
        row.update(
            title=m.title,
            version=m.version,
            description=m.description,
            transport=m.transport.kind,
            network=list(m.network),
            granted=list(i.granted),
            tools=[
                {
                    "name": display_name(m.id, t.name),
                    "description": t.description,
                    "tier": t.tier.value,
                    "category": t.category,
                    "effective_category": cat.effective_category(m.id, t.category),
                }
                for t in m.tools
            ],
            sources=[
                {
                    "name": f"{m.id}.{s.name}",
                    "description": s.description,
                    "category": s.category,
                    "effective_category": cat.effective_category(m.id, s.category),
                }
                for s in m.sources
            ],
        )
    return row


@router.get("")
async def list_plugins(request: Request) -> dict[str, Any]:
    cat = _catalog(request)
    host = getattr(request.app.state, "plugin_host", None)
    warn, rows = await _off_loop(
        lambda: (cat.root_error() or cat.state.error, [_row(cat, i) for i in cat.infos()])
    )
    return {
        "plugins": rows,
        "warning": warn,
        "runtime": host.status() if host is not None else [],
        "manage": "pa plugins show|trust|enable|disable <id>",
    }


@router.get("/context-sources")
async def context_sources() -> dict[str, Any]:
    """Status of the built-in calendar and notes-vault sources (counts, warnings, one-line errors; never contents)."""
    from personal_assistant.sources.calendar_ics import CalendarSource
    from personal_assistant.sources.notes_vault import NotesVault

    def read() -> dict[str, Any]:
        cal = CalendarSource.from_env()
        vault = NotesVault.from_env()
        return {
            "calendar": cal.status() if cal is not None else {"configured": False},
            "notes_vault": vault.status() if vault is not None else {"configured": False},
        }

    return await _off_loop(read)


def _from_console_page(request: Request) -> bool:
    """Our own page, not another site or a stray `curl`: an allowed Origin, or a same-origin browser fetch. A same-user
    process can forge these headers (the boundary the session cookie already has)."""
    h = request.headers
    return origin_ok(h.get("origin")) or (h.get("sec-fetch-site") or "").lower() == "same-origin"


@router.get("/{pid}/last-result")
async def last_result(pid: str, request: Request, response: Response) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    if not _from_console_page(request):
        raise HTTPException(403, "only the console page can read this")
    validate = getattr(request.app.state, "validate_session", None)
    if validate is not None and not validate(request.cookies.get(COOKIE)):
        raise HTTPException(401, "unauthorised")
    cat = _catalog(request)
    if not ID_RE.match(pid):
        raise HTTPException(404, "no such plug-in")

    def read() -> dict[str, Any] | None:
        return cat.last_result(pid) if pid in cat.ids() else None

    body = await _off_loop(read)
    if body is None:
        raise HTTPException(404, "no such plug-in")
    return {"id": pid, "tools": body["tools"], "note": "for you only: never sent to the assistant"}


@router.get("/{pid}")
async def one_plugin(pid: str, request: Request) -> dict[str, Any]:
    cat = _catalog(request)
    if not ID_RE.match(pid):
        raise HTTPException(404, "no such plug-in")

    def read() -> dict[str, Any] | None:
        return _row(cat, cat.info(pid)) if pid in cat.ids() else None

    row = await _off_loop(read)
    if row is None:
        raise HTTPException(404, "no such plug-in")
    return row
