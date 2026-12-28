"""`/api/v1/console/...`: the Console page's endpoints. Same guard as every other /api/v1 route: a session, and for
POST an allowed Origin plus the double-submit CSRF header. A POST is the user's own click, so it does not go through
the model approval queue; it is audited, and start is refused while the kill switch is on."""

from __future__ import annotations

import asyncio
import weakref
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from personal_assistant.console import ConsoleConfigError, ConsoleError, Supervisor, get_supervisor
from personal_assistant.console.registry import ID_RE
from personal_assistant.console.supervisor import Status
from personal_assistant.security.auth import api_guard

router = APIRouter(prefix="/api/v1/console", dependencies=[Depends(api_guard)])
MAX_BODY = 16 * 1024  # start/stop need no body at all; anything larger is refused before it is read in full
SELF_ID = "assistant"  # the console runs inside the assistant, so its own tile is "this app"


def _sup(request: Request) -> Supervisor:
    try:
        return get_supervisor(request.app.state)
    except ConsoleConfigError as e:
        raise _config_refusal(e) from None


def _config_refusal(e: ConsoleConfigError) -> HTTPException:
    """A bad config.toml is the user's file to fix, not a server fault: 409 with the one-line reason (never 500)."""
    return HTTPException(409, f"console configuration error: {' '.join(str(e).split())}"[:400])


def _row(sup: Supervisor, st: Status) -> dict[str, Any]:
    svc = sup.registry.get(st.id)
    if (
        svc.id == SELF_ID
    ):  # this request is being served by the assistant: it is up, and not ours to start or stop
        st = Status(svc.id, "running", "this app (you are here)", None, st.url, st.port)
    return {
        "self": svc.id == SELF_ID,
        "id": st.id,
        "title": svc.title,
        "kind": svc.kind,
        "state": st.state,
        "detail": st.detail,
        "port": st.port,
        "url": st.url if st.state == "running" and not svc.externally_managed else None,
        "enabled": svc.enabled,
        "managed": svc.managed,
        "startable": bool(svc.argv or svc.docker) and svc.id != SELF_ID and not svc.externally_managed,
        "risk": svc.risk,
        "needs_model": svc.needs_model,
        "consent_category": svc.consent_category,
    }


@router.get("/services")
async def services(request: Request, response: Response) -> list[dict[str, Any]]:
    """Always 200: a bad PA_CONSOLE_PORT_OFFSET or config shows as `error` rows (and an X-Console-Warning header),
    not as a server error that would blank the page."""
    try:
        sup = get_supervisor(request.app.state)
    except ConsoleConfigError as e:
        msg = " ".join(str(e).split())
        response.headers["X-Console-Warning"] = msg[:300]
        return [_config_row(msg)]
    states = await asyncio.to_thread(sup.status, "all")
    warns = [st.detail for st in states if st.state == "error"][:1] + list(sup.registry.warnings)
    if warns:
        response.headers["X-Console-Warning"] = " | ".join(w.replace("\n", " ") for w in warns)[:400]
    return [_row(sup, st) for st in states]


def _config_row(msg: str) -> dict[str, Any]:
    return {
        "id": "config",
        "title": "Console configuration",
        "kind": "tool",
        "state": "error",
        "detail": msg[:300],
        "port": None,
        "url": None,
        "enabled": False,
        "managed": "console",
        "startable": False,
        "risk": "low",
        "needs_model": False,
        "consent_category": "general",
        "self": False,
    }


@router.get("/models")
async def models(request: Request) -> dict[str, Any]:
    """Read-only model check (the `models.check` adapter). Only status, model name, milliseconds and a short reason
    leave this function: no key, no URL, no settings. Paused (not run) while the kill switch is on or unreadable."""
    if await _kill_on(request):
        return {
            "status": "paused",
            "reachable": False,
            "model": None,
            "latency_ms": None,
            "reason": "The kill switch is on, so the model check is paused.",
        }
    from personal_assistant.adapters.model_harness import ModelHarnessAdapter

    adapter = getattr(request.app.state, "model_harness", None) or ModelHarnessAdapter()
    try:
        r = await adapter.check()
    except Exception:  # noqa: BLE001 - a failed check is an answer, not a server error
        r = {"status": "fail", "reason": "The model check could not run."}
    ms = r.get("latency_ms")
    model = r.get("model")
    return {
        "status": r.get("status")
        if r.get("status") in ("ok", "fail", "not_installed", "refused")
        else "fail",
        "reachable": bool(r.get("reachable")),
        "model": model[:80] if isinstance(model, str) else None,
        "latency_ms": ms if isinstance(ms, int) else None,
        "reason": " ".join(str(r.get("reason") or "").split())[:240],
    }


async def _kill_on(request: Request) -> bool:
    try:
        return bool((await request.app.state.services.settings.get()).kill_switch)
    except Exception:
        return True  # cannot tell: fail closed


async def _read_capped(request: Request) -> None:
    """Refuse a body over MAX_BODY (413) without reading it all. The body itself is never used."""
    declared = request.headers.get("content-length")
    if declared is not None and (not declared.isdigit() or int(declared) > MAX_BODY):
        raise HTTPException(413, "request body too large")
    seen = 0
    async for chunk in request.stream():
        seen += len(chunk)
        if seen > MAX_BODY:
            raise HTTPException(413, "request body too large")


_LOCKS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, asyncio.Lock]] = (
    weakref.WeakKeyDictionary()
)


def _async_lock(sid: str) -> asyncio.Lock:
    """One asyncio lock per service id and event loop (the server has one loop; a test client may have several):
    concurrent clicks queue here, not in worker threads. The Supervisor's own locks are the real guarantee."""
    per_loop = _LOCKS.setdefault(asyncio.get_running_loop(), {})
    return per_loop.setdefault(sid, asyncio.Lock())


async def _act(request: Request, sid: str, verb: str) -> dict[str, Any]:
    if not ID_RE.match(sid):
        raise HTTPException(404, "unknown service")
    await _read_capped(request)
    if sid == SELF_ID:
        raise HTTPException(
            409, "this is the assistant you are using; it is not started or stopped from here"
        )
    sup = _sup(request)
    try:
        sup.registry.get(sid)
        async with _async_lock(sid):
            if verb == "start":
                kill = await _kill_on(request)  # read after the wait, so a queued start sees the switch now
                res = await asyncio.to_thread(lambda: sup.start(sid, kill_switch=kill))
            else:
                res = await asyncio.to_thread(sup.stop, sid)
    except ConsoleConfigError as e:  # config.toml broken while the app runs (start/stop re-read it)
        raise _config_refusal(e) from None
    except ConsoleError as e:
        raise HTTPException(404 if "unknown" in str(e) or "valid" in str(e) else 400, str(e)) from None
    rt = getattr(request.app.state, "runtime", None)
    if rt is not None:
        from personal_assistant.data.db import audit

        audit(
            rt.conn,
            "user",
            f"console.{verb}",
            outcome=f"{sid}: {'ok' if res.ok else res.status.state}",
            detail={"via": "api"},
        )
    if not res.ok:
        raise HTTPException(409, res.message)
    return {"ok": True, "message": res.message, "service": _row(sup, res.status)}


@router.post("/services/{sid}/start")
async def start(sid: str, request: Request) -> dict[str, Any]:
    return await _act(request, sid, "start")


@router.post("/services/{sid}/stop")
async def stop(sid: str, request: Request) -> dict[str, Any]:
    return await _act(request, sid, "stop")
