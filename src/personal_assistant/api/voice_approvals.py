"""Voice-approval API (builder P, additive). Same guard as the other API routes, so only the authenticated UI session
(or the native daemon's session) can read the on-screen code or use the physical channels.

`GET /api/v1/approvals/active` -> {action_id, code_visible_on_screen, code?, expires_utc, buttons}. The code is returned only
here, only while the answer window is open, with `Cache-Control: no-store` and only to a request from the UI's own origin.
The UI should show Approve / Reject buttons (`buttons`) and treat the code as optional.
`POST /api/v1/voice-approvals/approve|reject` is the HTTP twin of `pa approve` (approves only the challenged action).
`GET|PUT /api/v1/voice-approvals/settings` holds `mode` (standard|convenience|yes), `enabled`, `show_code_on_screen`,
`natural_yes` (off by default).
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import BaseModel

from personal_assistant.agent.voice_approval import CONVENIENCE_RISKS, PhysicalRefused
from personal_assistant.security.auth import COOKIE, api_guard
from personal_assistant.security.auth import ORIGINS as ALLOWED_ORIGINS

router = APIRouter(prefix="/api/v1", dependencies=[Depends(api_guard)])


def _mgr(request: Request) -> Any:
    m = getattr(request.app.state, "voice_approvals", None)
    if m is None:
        raise HTTPException(501, "voice approvals are not running")
    return m


class SettingsPatch(BaseModel):
    enabled: bool | None = None
    mode: Literal["standard", "convenience", "yes"] | None = None
    show_code_on_screen: bool | None = None
    # off unless set here. "yes sir" / "yeah go ahead" /
    # "haan kar do" then also answer a class A yes-or-no challenge (agent/voice_approval.py NATURAL_YES).
    natural_yes: bool | None = None


def _settings_view(m: Any) -> dict[str, Any]:
    return {"settings": m.config().model_dump(), "convenience_risks": CONVENIENCE_RISKS}


def _is_ui(request: Request) -> bool:
    """The code is shown only to the page itself: a browser fetch from our origin. A same-user process can forge
    these headers (the same-user boundary the session cookie already has); a plain `curl` cannot ask by accident."""
    h = request.headers
    return h.get("origin") in ALLOWED_ORIGINS or h.get("sec-fetch-site") == "same-origin"


@router.get("/approvals/active")
async def active(request: Request, response: Response) -> dict[str, Any]:
    response.headers["Cache-Control"] = "no-store"
    out: dict[str, Any] = _mgr(request).active_view(reveal_code=_is_ui(request))
    return out


@router.post("/voice-approvals/approve")
async def approve(request: Request) -> dict[str, Any]:
    try:
        rec = await _mgr(request).approve_active("http")
    except PhysicalRefused as exc:
        raise HTTPException(409, exc.reason) from None
    return {"ok": True, "status": rec.status}


@router.post("/voice-approvals/reject")
async def reject(request: Request) -> dict[str, Any]:
    try:
        rec = await _mgr(request).reject_active()
    except PhysicalRefused as exc:
        raise HTTPException(409, exc.reason) from None
    return {"ok": True, "status": rec.status}


@router.post("/session/revoke")
async def revoke_session(request: Request) -> dict[str, bool]:
    """End the caller's own session (`pa approve` drops the short-lived session it logged in with)."""
    sessions = getattr(request.app.state, "sessions", None)
    if sessions is not None:
        sessions.revoke(request.cookies.get(COOKIE))
    return {"ok": True}


@router.get("/voice-approvals/settings")
async def get_settings(request: Request) -> dict[str, Any]:
    return _settings_view(_mgr(request))


@router.put("/voice-approvals/settings")
async def put_settings(body: SettingsPatch, request: Request) -> dict[str, Any]:
    m = _mgr(request)
    m.update_config(body.model_dump(exclude_none=True))
    return _settings_view(m)
