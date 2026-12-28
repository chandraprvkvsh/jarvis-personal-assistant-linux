"""`/api/v1/services`: the Services panel's endpoints (the panel UI itself belongs to the app/installer agent).

GET  /api/v1/services                  {source, services: [{name, title, kind, state, color, detail, last_error, hint,
                                        port, url, pid, restarts, start_at_login}]}  (always 200)
GET  /api/v1/services/doctor           preflight findings: [{service, check, level, message, hint}]
POST /api/v1/services/{name}/up|down|restart     asks the jarvis.service manager; 409 when it is not running

Same guard as every /api/v1 route (session; POST needs an allowed Origin and the CSRF header). A POST is the user's own
click: audited, and `up`/`restart` are refused while the kill switch is on. No secret value ever appears in a reply.
The assistant itself (`assistant`) is not stopped or restarted from its own page.
"""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request

from personal_assistant.security.auth import api_guard
from personal_assistant.services import daemon
from personal_assistant.services.catalogue import NAME_RE, CatalogueError, load

router = APIRouter(prefix="/api/v1/services", dependencies=[Depends(api_guard)])
MAX_BODY = 16 * 1024
SELF = "assistant"
ACTIONS = ("up", "down", "restart")


@router.get("")
async def services() -> dict[str, Any]:
    from personal_assistant.services.cli import current_status

    try:
        cat = load()
    except CatalogueError as e:
        return {"source": "error", "error": " ".join(str(e).split())[:300], "services": []}
    source, rows = await asyncio.to_thread(current_status, cat)
    return {"source": source, "services": rows}


@router.get("/doctor")
async def doctor() -> dict[str, Any]:
    from personal_assistant.services import preflight

    try:
        cat = load()
    except CatalogueError as e:
        return {"error": " ".join(str(e).split())[:300], "findings": []}
    findings = await asyncio.to_thread(preflight.run, cat, None)
    return {"findings": [f.__dict__ for f in findings]}


async def _kill_on(request: Request) -> bool:
    try:
        return bool((await request.app.state.services.settings.get()).kill_switch)
    except Exception:  # noqa: BLE001
        return True  # cannot tell: fail closed


async def _capped(request: Request) -> None:
    declared = request.headers.get("content-length")
    if declared is not None and (not declared.isdigit() or int(declared) > MAX_BODY):
        raise HTTPException(413, "request body too large")
    seen = 0
    async for chunk in request.stream():
        seen += len(chunk)
        if seen > MAX_BODY:
            raise HTTPException(413, "request body too large")


@router.post("/{name}/{action}")
async def act(name: str, action: str, request: Request) -> dict[str, Any]:
    if action not in ACTIONS or not NAME_RE.match(name):
        raise HTTPException(404, "unknown service or action")
    await _capped(request)
    try:
        load().get(name)
    except CatalogueError as e:
        raise HTTPException(404, str(e)) from None
    if name == SELF and action != "up":
        raise HTTPException(
            409, "this is the assistant you are using; restart it with: pa services restart assistant"
        )
    if action != "down" and await _kill_on(request):
        raise HTTPException(409, "the kill switch is on; nothing starts until it is turned off")
    reply = await asyncio.to_thread(daemon.request, {"op": action, "names": [name]}, timeout=180)
    rt = getattr(request.app.state, "runtime", None)
    if rt is not None:
        from personal_assistant.data.db import audit

        outcome = "ok" if reply and reply.get("ok") else "refused"
        audit(rt.conn, "user", f"services.{action}", outcome=f"{name}: {outcome}", detail={"via": "api"})
    if reply is None:
        raise HTTPException(
            409, "the Jarvis manager is not running; start it: systemctl --user start jarvis.service"
        )
    if not reply.get("ok"):
        raise HTTPException(409, str(reply.get("error", "refused"))[:300])
    rows = [r for r in reply.get("services", []) if r.get("name") in (reply.get("names") or [name])]
    return {"ok": True, "op": action, "names": reply.get("names", []), "services": rows}
