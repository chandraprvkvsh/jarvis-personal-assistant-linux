"""`/api/v1/announcer` (additive): settings, live state and a fixed test line. Same guard as the other API routes."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from personal_assistant.security.auth import api_guard

router = APIRouter(prefix="/api/v1/announcer", dependencies=[Depends(api_guard)])


class AnnouncerPatch(BaseModel):
    """Every field optional; `kinds` and `budget` merge into the current values."""

    enabled: bool | None = None
    kinds: dict[str, bool] | None = None
    budget: dict[str, int] | None = None
    headphones_only_names: bool | None = None
    headphones: str | None = Field(default=None, pattern="^(auto|yes|no)$")
    health_neutral: bool | None = None
    privacy_mode: bool | None = None
    speak_routine_results: bool | None = None
    suggestions_per_day: int | None = None
    response_window_s: float | None = None
    meeting_ignore_apps: list[str] | None = None
    followup_digest_time: str | None = None
    pace_time: str | None = None


def _svc(request: Request) -> Any:
    s = getattr(request.app.state, "announcer", None)
    if s is None:
        raise HTTPException(501, "announcer is not running")
    return s


def _view(s: Any) -> dict[str, Any]:
    import time

    st = s.state.snapshot(time.time())
    return {
        "settings": s.settings().model_dump(mode="json"),
        "quiet_hours": dict(
            zip(("start", "end"), s._quiet(), strict=True)
        ),  # reused from the briefing settings
        "state": {
            "dnd_until_utc": st["dnd_until"],
            "muted_kinds": st["muted"],
            "spoken_last_24h": len(st["spoken_log"]),
            "suggestions_last_24h": len(st["suggest_shown"]),
            "announcements": s.store.counts(),
            "system": {
                "dnd": s.last_sys.dnd,
                "locked": s.last_sys.locked,
                "meeting": s.last_sys.meeting,
                "headphones": s.last_sys.headphones,
                "how": dict(s.last_sys.detail),
            },  # fmt: skip
            "voice_clients": len(s.clients.clients),
            "learned": s.learned_view(),
        },
    }


@router.get("")
async def get_announcer(request: Request) -> dict[str, Any]:
    return _view(_svc(request))


@router.put("")
async def put_announcer(body: AnnouncerPatch, request: Request) -> dict[str, Any]:
    s = _svc(request)
    try:
        s.update_settings(body.model_dump(exclude_none=True))
    except ValueError as exc:
        raise HTTPException(422, str(exc)[:200]) from None
    return _view(s)


class ResetLearned(BaseModel):
    kind: str | None = Field(default=None, max_length=40)  # None: forget everything learned


@router.post("/learned/reset")
async def reset_learned(body: ResetLearned, request: Request) -> dict[str, Any]:
    s = _svc(request)
    s.reset_learned(body.kind)
    return _view(s)


@router.post("/test")
async def test_announcer(request: Request) -> dict[str, str]:
    s = _svc(request)
    if s.app_settings.get_sync().kill_switch:
        raise HTTPException(409, "kill switch is on")
    return await s.speak_test()  # type: ignore[no-any-return]
