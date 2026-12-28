"""Jinja environment and the shared page context (nav, appearance, CSRF token, flash, kill switch)."""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from fastapi import Request
from fastapi.responses import HTMLResponse
from jinja2 import Environment, FileSystemLoader, select_autoescape

from personal_assistant.config import assistant_name
from personal_assistant.contracts.services import Services
from personal_assistant.contracts.settings import AppSettings
from personal_assistant.security.advice_setup import status_for_app as advice_status_for
from personal_assistant.web.security import csrf_token

log = logging.getLogger("personal_assistant.web")
HERE = Path(__file__).resolve().parent

NAV_GROUPS = (
    (
        "Cockpit",
        (
            ("/console", "Console", "console"),
            ("/", "Chat", "chat"),
            ("/ops", "Tracker", "ops"),
            ("/briefing", "Briefing", "briefing"),
            ("/search", "Notes search", "search"),
            ("/log", "Log", "log"),
        ),
    ),
    (
        "Control",
        (
            ("/approvals", "Approvals", "approvals"),
            ("/actions", "Actions", "actions"),
            ("/routines", "Routines", "routines"),
        ),
    ),
    ("Knowledge", (("/memory", "Memory", "memory"), ("/data", "Data", "data"))),
    ("System", (("/settings", "Settings", "settings"), ("/doctor", "Doctor", "doctor"))),
)
NAV = tuple(item for _group, items in NAV_GROUPS for item in items)
LABELS = {key: label for _href, label, key in NAV}
LABELS["onboarding"] = "Set up"

FLASH = {
    "saved": "Saved.",
    "approved": "Approved. The action ran.",
    "rejected": "Rejected. Nothing was done.",
    "undone": "Undone.",
    "added": "Added.",
    "deleted": "Deleted.",
    "scanned": "Scan finished.",
    "killed": "Kill switch is ON: the assistant will not act.",
    "revived": "Kill switch is off.",
}


def _ago(then: int | None, now: int | None = None) -> str:
    if not then:
        return "never"
    seconds = max(0, (now or int(time.time())) - int(then))
    if seconds < 90:
        return "just now"
    if seconds < 5400:
        return f"{round(seconds / 60)} min ago"
    if seconds < 172800:
        return f"{round(seconds / 3600)} h ago"
    return f"{round(seconds / 86400)} days ago"


def _stamp(value: int | None) -> str:
    return datetime.fromtimestamp(int(value), UTC).strftime("%Y-%m-%d %H:%M UTC") if value else ""


_env = Environment(
    loader=FileSystemLoader(HERE / "templates"),
    autoescape=select_autoescape(["html"], default=True),
    trim_blocks=True,
    lstrip_blocks=True,
)
_env.filters["ago"] = _ago
_env.filters["stamp"] = _stamp


def _crumbs(active: str, title: str | None) -> list[tuple[str, str | None]]:
    """Breadcrumb trail: Home, then the section, then (when a page names itself) the page."""
    trail: list[tuple[str, str | None]] = [(assistant_name(), "/")]
    label = LABELS.get(active)
    if label and active != "chat":
        trail.append((label, None))
    elif active == "chat":
        trail.append(("Chat", None))
    elif title:
        trail.append((title, None))
    return trail


def services_of(request: Request) -> Services:
    services: Services = request.app.state.services
    return services


async def settings_of(request: Request) -> AppSettings:
    try:
        return await services_of(request).settings.get()
    except Exception:  # noqa: BLE001 - a broken settings service must not break the error page too
        log.exception("could not read settings")
        return AppSettings()


async def render(request: Request, template: str, status: int = 200, **context: Any) -> HTMLResponse:
    settings = await settings_of(request)
    pending = 0
    try:
        pending = len(await services_of(request).approvals.pending())
    except Exception:  # noqa: BLE001
        log.exception("could not count approvals")
    flash = FLASH.get(request.query_params.get("m", ""))
    page = _env.get_template(template).render(
        nav=NAV,
        nav_groups=NAV_GROUPS,
        crumbs=context.pop("crumbs", None) or _crumbs(context.get("active", ""), context.get("title")),
        fake=bool(getattr(request.app.state, "fake", False)),
        path=request.url.path,
        appearance=settings.appearance,
        kill_switch=settings.kill_switch,
        pending_count=pending,
        csrf=csrf_token(request),
        advice=advice_status_for(request.app.state),
        flash=flash,
        assistant_name=assistant_name(),  # page title, sidebar brand and breadcrumb root say "Jarvis"
        **context,
    )
    return HTMLResponse(page, status_code=status)


async def error_page(request: Request, status: int, title: str, message: str) -> HTMLResponse:
    return await render(request, "error.html", status, active="", title=title, message=message)
