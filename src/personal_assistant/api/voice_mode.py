"""`GET|POST /api/v1/voice/mode`: the console header's Wake phrase / Push-to-talk / Muted control.

Same guard as every /api/v1 route: a session (AuthMiddleware), and for POST an allowed Origin plus the double-submit
CSRF header (api_guard). POST is the user's click, rate-limited to RATE_MAX per RATE_WINDOW_S per app, and calls
the code `pa voice set mode` / `pa voice mute` call (appshell.voicemode). It never starts the voice service.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict

from personal_assistant.appshell import voicemode
from personal_assistant.security.auth import api_guard

router = APIRouter(prefix="/api/v1/voice", dependencies=[Depends(api_guard)])
RATE_MAX = 10
RATE_WINDOW_S = 60.0
_LOCK = threading.Lock()


class ModeBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["wake", "ptt", "muted"]


class PauseBody(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    paused: bool


def _limited(request: Request, now: float | None = None) -> bool:
    t = time.monotonic() if now is None else now
    with _LOCK:
        q: deque[float] | None = getattr(request.app.state, "voice_mode_hits", None)
        if q is None:
            q = deque()
            request.app.state.voice_mode_hits = q
        while q and t - q[0] > RATE_WINDOW_S:
            q.popleft()
        if len(q) >= RATE_MAX:
            return True
        q.append(t)
        return False


@router.get("/mode")
async def get_mode() -> dict[str, Any]:
    return await asyncio.to_thread(lambda: voicemode.read(voicemode._request))


@router.get("/state")
async def get_state(request: Request) -> JSONResponse:
    """What the voice is doing right now, for the console's core (it asks about once a second). Read-only, and only two of
    the fields the overview already shows: one state word and the mute flag. No transcript, device or guest detail."""
    from personal_assistant.web.ui import voice_field

    v = await voice_field(request.app.state) or {}
    return JSONResponse(
        {"state": v.get("state"), "muted": v.get("muted")}, headers={"Cache-Control": "no-store"}
    )


@router.post("/mode")
async def post_mode(body: ModeBody, request: Request) -> dict[str, Any]:
    if _limited(request):
        raise HTTPException(429, "Too many changes; wait a minute.")
    try:
        return await asyncio.to_thread(lambda: voicemode.set_mode(body.mode, voicemode._request))
    except voicemode.ModeError as e:
        raise HTTPException(409, str(e)) from None


@router.post("/stop")
async def post_stop() -> dict[str, Any]:
    """Stop talking: the same as `pa voice stop`. Never rate-limited, and it changes no setting."""
    r = await asyncio.to_thread(lambda: voicemode._request("stop"))
    return {"stopped": r.get("ok") is True}


@router.post("/pause")
async def post_pause(body: PauseBody, request: Request) -> dict[str, Any]:
    """Pause or resume Jarvis. Pausing is never rate-limited: it is the safe direction."""
    if not body.paused and _limited(request):
        raise HTTPException(429, "Too many changes; wait a minute.")
    try:
        return await asyncio.to_thread(lambda: voicemode.set_paused(body.paused, voicemode._request))
    except voicemode.ModeError as e:
        raise HTTPException(409, str(e)) from None
