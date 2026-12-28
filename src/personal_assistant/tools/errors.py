"""Plain-language failure messages for tool errors (no stack traces, no secrets)."""

from __future__ import annotations

import asyncio

import httpx

from personal_assistant.adapters.base import SourceUnavailable, plain_reason
from personal_assistant.adapters.sqlite_ro import Unavailable

NAMES = {
    "momentum": "momentum",
    "vitalis": "vitalis",
    "business_hub": "business-hub",
    "focus_shield": "focus-shield",
    "wellbeing": "project-wellbeing",
    "web": "web search",
    "notes": "notes",
    "desktop": "Jarvis",
}


def describe_failure(exc: BaseException, source: str, tool: str = "") -> str:
    """One short sentence a person can act on. The first words name the app."""
    app = NAMES.get(source, source)
    cap = app[:1].upper() + app[1:]
    if isinstance(exc, SourceUnavailable | Unavailable):
        return plain_reason(str(exc), app)
    if isinstance(exc, TimeoutError | asyncio.TimeoutError | httpx.TimeoutException):
        return f"{cap} did not answer in time. It may still have worked; check before retrying."
    if isinstance(exc, httpx.HTTPError | ConnectionError | OSError):
        return f"{cap} is not reachable right now."
    if isinstance(exc, RuntimeError) and "not configured" in str(exc):
        return f"{cap} is not set up here. Run pa doctor."
    return f"{tool or app} failed unexpectedly ({type(exc).__name__}). Details are in the audit log."
