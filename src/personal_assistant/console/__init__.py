"""Jarvis Console: one local front door to start, stop, check and open every app and tool."""

from __future__ import annotations

from typing import Any

from personal_assistant.console.registry import (
    ConsoleConfigError,
    ConsoleError,
    Registry,
    Service,
    load_registry,
)
from personal_assistant.console.supervisor import Result, Status, Supervisor

__all__ = [
    "ConsoleConfigError",
    "ConsoleError",
    "Registry",
    "Result",
    "Service",
    "Status",
    "Supervisor",
    "get_supervisor",
    "load_registry",
]

_default: Supervisor | None = None


def get_supervisor(state: Any = None) -> Supervisor:
    """One Supervisor per process (so child processes are reaped by the one that spawned them). An app passes its
    `app.state`; tests set `state.console` to a Supervisor of their own."""
    global _default
    if state is not None:
        sup = getattr(state, "console", None)
        if sup is None:
            sup = state.console = Supervisor()
        return sup
    if _default is None:
        _default = Supervisor()
    return _default
