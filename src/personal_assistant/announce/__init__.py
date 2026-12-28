"""Proactive speech: probe -> policy -> deliver (builder N). See announce/policy.py for the rules.

`install(app, runtime, notifier)` mounts the API, creates the service and stores it on `app.state.announcer` (where
/ws/voice finds it). The integrator starts `app.state.announcer.run(stop)` next to the briefing and routines tasks.
"""

from __future__ import annotations

from typing import Any

from personal_assistant.announce.service import AnnouncerService


def build_announcer(runtime: Any, notifier: Any = None, **kw: Any) -> AnnouncerService:
    briefing = getattr(runtime, "briefing", None)
    return AnnouncerService(
        runtime.conn,
        runtime.env,
        app_settings=runtime.settings,
        assistant=runtime.assistant,
        notifier=notifier if notifier is not None else getattr(briefing, "notifier", None),
        briefing_cfg=briefing.config if briefing is not None else None,
        **kw,
    )


def install(app: Any, runtime: Any, notifier: Any = None) -> AnnouncerService:
    from personal_assistant.announce.api import router
    from personal_assistant.proactive.api import router as proactive_router

    svc = build_announcer(runtime, notifier)
    svc.clock_watch = reminder_clock_watch
    app.state.announcer = svc
    app.include_router(router)
    app.include_router(proactive_router)  # GET /api/v1/proactive/status, POST /preview (read-only)
    return svc


def reminder_clock_watch() -> str:
    """Once a tick, restart the console's Planner reminder clock if the console started it and it died (at most
    3 times an hour; see Supervisor.ensure_running). A no-op when the console did not start it."""
    from personal_assistant.console.registry import load_registry
    from personal_assistant.console.supervisor import Supervisor

    reg = load_registry()
    if "reminders" not in reg.ids():
        return "no reminder clock in the registry"
    return Supervisor(reg).ensure_running("reminders")


__all__ = ["AnnouncerService", "build_announcer", "install", "reminder_clock_watch"]
