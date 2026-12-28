"""Web search settings: GET/POST /api/v1/settings/web_search and POST .../test (session + Origin + CSRF on
every non-GET via security.auth.api_guard). The settings screen (app shell) shows TOGGLE_TEXT next to the switch."""

from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, StrictBool

from personal_assistant.adapters.base import SourceUnavailable
from personal_assistant.agent import websearch as ws
from personal_assistant.security.auth import api_guard

router = APIRouter(prefix="/api/v1/settings/web_search", dependencies=[Depends(api_guard)])


class Toggle(BaseModel):
    enabled: StrictBool


class TestPress(BaseModel):
    pressed: StrictBool = False  # the settings screen's labelled button sends true (TEST_BUTTON)


def _rt(request: Request) -> Any:
    rt = getattr(request.app.state, "runtime", None)
    if rt is None:
        raise HTTPException(501, "not available in fake mode")
    return rt


def _view(rt: Any) -> dict[str, Any]:
    web = getattr(rt.env, "web", None)
    return {
        "enabled": ws.enabled(rt.conn),
        "toggle_text": ws.TOGGLE_TEXT,
        "leaves_machine": ws.LEAVES_MACHINE,
        "wikipedia": ws.wiki_line(),
        "searxng": getattr(web, "base_url", None),
        "rate_limit_per_hour": ws.RATE_PER_HOUR,
        "searches_last_hour": ws.searches_last_hour(rt.conn),
        "test_button": ws.TEST_BUTTON,
        "kill_switch": ws.kill_switch_on(rt.assistant),
    }


@router.get("")
async def get_web_search(request: Request) -> dict[str, Any]:
    return _view(_rt(request))


@router.post("")
async def set_web_search(body: Toggle, request: Request) -> dict[str, Any]:
    rt = _rt(request)
    ws.set_enabled(rt.conn, body.enabled)
    return _view(rt)


@router.post("/test")
async def test_web_search(request: Request, body: TestPress | None = None) -> dict[str, Any]:
    """One fixed, neutral query ('connection test') to SearXNG; counts against the hourly limit. While web search is off
    it runs only when the user pressed the labelled button ({"pressed": true}); never while the kill switch is on."""
    rt = _rt(request)
    if ws.kill_switch_on(rt.assistant):
        raise HTTPException(409, ws.KILL_LINE)
    if not ws.enabled(rt.conn) and not (body is not None and body.pressed):
        raise HTTPException(
            409, f"Web search is off. Press '{ws.TEST_BUTTON}' to send one test search anyway."
        )
    web = getattr(rt.env, "web", None)
    # a test is recorded only when it ends, so the ones still running are counted too
    state = request.app.state
    running: int = getattr(state, "web_tests_running", 0)
    if ws.searches_last_hour(rt.conn) + running >= ws.RATE_PER_HOUR:
        return {
            "ok": False,
            "latency_ms": 0,
            "result_count": 0,
            "engines_down": [],
            "error": "rate limit reached",
        }
    state.web_tests_running = running + 1
    try:
        return await _run_test(rt, web)
    finally:
        state.web_tests_running -= 1


async def _run_test(rt: Any, web: Any) -> dict[str, Any]:
    t0 = time.monotonic()
    try:
        if web is None:
            raise SourceUnavailable("web search is not configured")
        res = await web.query(ws.TEST_QUERY)
    except Exception as exc:  # noqa: BLE001 - a connection test reports any failure, never a 500
        ms = int((time.monotonic() - t0) * 1000)
        ws.record(rt.conn, "test", None, ok=False, ms=ms)
        return {
            "ok": False,
            "latency_ms": ms,
            "result_count": 0,
            "engines_down": [],
            "error": str(exc) if isinstance(exc, SourceUnavailable) else "web search is not reachable",
        }
    ms = int((time.monotonic() - t0) * 1000)
    ws.record(rt.conn, "test", None, res, ok=bool(res.results), ms=ms)
    return {
        "ok": bool(res.results),
        "latency_ms": ms,
        "result_count": len(res.results),
        "engines_down": res.engines_down[:10],
        "error": None if res.results else "no results (every search engine may be refusing SearXNG)",
    }
