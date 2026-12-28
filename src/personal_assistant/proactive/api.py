"""`/api/v1/proactive`: read-only status and a digest preview for the console page. Settings are changed only through
the user's CLI (`pa proactive ...`); there is deliberately no write route here. POST /preview needs the usual Origin and
CSRF check (api_guard) but changes nothing."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request

from personal_assistant.proactive import view
from personal_assistant.security.auth import api_guard

router = APIRouter(prefix="/api/v1/proactive", dependencies=[Depends(api_guard)])


def _rt(request: Request) -> Any:
    rt = getattr(request.app.state, "runtime", None)
    if rt is None:
        raise HTTPException(501, "the assistant runtime is not running")
    return rt


@router.get("/status")
async def get_status(request: Request) -> dict[str, Any]:
    return view.status(_rt(request).conn)


@router.post("/preview")
async def post_preview(request: Request) -> dict[str, Any]:
    rt = _rt(request)
    return view.digest_json(await view.preview(rt.conn, getattr(rt, "env", None)))
