"""Rituals and relationship support for the Jarvis Console. All data is local; nothing here calls a model.

`due_today(now)` is the function the proactive-digest agent calls. It uses the service bound with `bind()` and returns
an empty list when none is bound, so a missing wiring can never nag. `bind_runtime(rt)` is the one wiring point: the app
(`create_app`) and every CLI entry point that builds a runtime call it, so the digest, the API, the planner tools, `pa
rituals` and the advice pack all use the SAME service.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from personal_assistant.rituals.models import RitualPrompt
from personal_assistant.rituals.service import RitualsService

__all__ = [
    "RitualPrompt", "RitualsService", "bind", "bind_runtime", "bound", "commit_delivered", "due_today", "select_today",
]  # fmt: skip

_default: RitualsService | None = None


def bind(service: RitualsService | None) -> None:
    global _default
    _default = service


def bound() -> RitualsService | None:
    return _default


def bind_runtime(rt: Any) -> RitualsService | None:
    """One service per runtime: reuse `rt.env.rituals` when set, else build it on the runtime's DB; put it on the env (the
    planner tools read it there) and bind it. None (and nothing bound) when the runtime has no DB connection."""
    env = getattr(rt, "env", None)
    svc = getattr(env, "rituals", None) if env is not None else None
    if not isinstance(svc, RitualsService):
        conn = getattr(rt, "conn", None)
        if conn is None:
            return None
        svc = RitualsService(conn)
        if env is not None:
            env.rituals = svc
    bind(svc)
    return svc


def due_today(now: datetime | None = None, *, mark: bool = True) -> list[RitualPrompt]:
    """Prompts due today. `mark=True` (delivery): quiet hours, daily cap and interruption budget applied, each returned
    once. `mark=False` (a preview): a plain listing with no side effects. `now` must be a datetime (or None)."""
    if _default is None:
        return []
    if mark:
        return _default.due_today(now)
    return _default.due_today(now, mark=False)


def select_today(now: datetime | None = None) -> list[RitualPrompt]:
    """What the digest would carry (quiet hours, cap, budget applied) without marking anything."""
    if _default is None:
        return []
    return _default.select_today(now)


def commit_delivered(ids: list[str] | tuple[str, ...], now: datetime | None = None) -> int:
    """Mark these prompt ids as shown: call only after the digest carrying them was delivered."""
    if _default is None or not ids:
        return 0
    return _default.commit_delivered(ids, now)
