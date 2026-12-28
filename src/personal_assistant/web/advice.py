"""`/settings/advice` (Advice mode setup) and `GET /api/v1/advice/status`. Owner: advice step 2.

The setup page is the user's own surface: it sits behind the session middleware and `SecureRoute` (Origin and CSRF on
every POST), and it refuses a change while the screen is locked or its lock
state is unknown. It is not a tool, not on the chat WebSocket, and not
reachable from `console_nl` or the router. The status endpoint is read-only and returns categories, the host CLASS and
a `needs_setup` flag, never the address.
"""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from personal_assistant import llm_host
from personal_assistant.security import advice_setup as adv
from personal_assistant.security.auth import api_guard
from personal_assistant.security.consent import PURPOSES
from personal_assistant.web.render import render
from personal_assistant.web.security import PageError, SecureRoute

router = APIRouter(route_class=SecureRoute)
api_router = APIRouter(prefix="/api/v1/advice", dependencies=[Depends(api_guard)])


def _conn(request: Request) -> Any:
    rt = getattr(request.app.state, "runtime", None)
    if rt is None:
        raise PageError(
            503, "Not available", "Advice setup needs the real assistant; it is off in demo mode."
        )
    return rt.conn


async def _refuse_if_locked(request: Request) -> None:
    """Refused while the screen is locked, and FAIL CLOSED when the lock state cannot be read (unknown or an error): a
    change here releases private context to a model host, so "can't tell" must not count as "unlocked". The terminal
    (`pa advice setup|revoke`) still works when this machine cannot report its lock state."""
    probe = getattr(request.app.state, "advice_probe", None)
    if probe is None:
        probe = getattr(getattr(request.app.state, "voice_approvals", None), "probe", None)
    if probe is None:
        from personal_assistant.announce.sysstate import SystemProbe

        probe = SystemProbe()
    try:
        locked, _src = await asyncio.to_thread(probe.locked)
    except Exception:  # noqa: BLE001 - an unreadable lock state is unknown, and unknown is refused below
        locked = None
    if locked is True:
        raise PageError(
            403, "Screen is locked", "Unlock the screen to change Advice mode. Nothing was changed."
        )
    if locked is not False:
        raise PageError(
            403,
            "Screen lock state unknown",
            "This computer cannot tell whether the screen is locked, so Advice mode cannot be changed here. "
            "Use `pa advice setup` or `pa advice revoke` in a terminal. Nothing was changed.",
        )


async def _page(request: Request, status: int = 200, **extra: Any) -> HTMLResponse:
    st = adv.status(_conn(request))
    host = llm_host.current()
    return await render(
        request,
        "advice.html",
        status,
        active="settings",
        title="Advice mode",
        crumbs=[("Assistant", "/"), ("Settings", "/settings"), ("Advice mode", None)],
        st=st,
        host=host,
        host_label=adv.host_label(llm_host.current_class()),
        warning=adv.clear_text_warning(llm_host.current_class()),
        categories=adv.ADVICE_CATEGORIES,
        **extra,
    )


@router.get("/settings/advice", response_class=HTMLResponse)
async def advice_page(request: Request) -> Response:
    return await _page(request)


@router.post("/settings/advice")
async def advice_save(request: Request) -> Response:
    conn = _conn(request)
    await _refuse_if_locked(request)
    form = await request.form()
    chosen = {c for c in adv.ADVICE_CATEGORIES if form.get(f"cat_{c}") == "on"}
    confirm = form.get("confirm")
    purposes = {p for p in PURPOSES if form.get(f"purpose_{p}") == "on"}
    try:
        adv.apply_setup(
            conn, chosen, confirm if isinstance(confirm, str) else "", actor="user", purposes=purposes
        )
    except adv.AdviceSetupError as exc:
        return await _page(request, 422, error=str(exc))
    return RedirectResponse("/settings/advice?m=saved", status_code=303)


@router.post("/settings/advice/revoke")
async def advice_revoke(request: Request) -> Response:
    conn = _conn(request)
    await _refuse_if_locked(request)
    adv.revoke(conn, actor="user")
    return RedirectResponse("/settings/advice?m=saved", status_code=303)


@api_router.get("/status")
async def advice_status(request: Request) -> dict[str, Any]:
    st = adv.status_for_app(request.app.state)
    return {
        "categories": st["categories"],
        "purposes": st.get("purposes", []),
        "effective": st["effective"],
        "host_class": st["host_class"],
        "needs_setup": st["needs_setup"],
        "reason": st["reason"],
        "badge": st["badge"],
        "banner": st["banner"],
    }
