"""`/api/v1/reminders`: the console's view of reminders that FIRED and are not handled,
with Done and Snooze (10 minutes by default). Same guard as every /api/v1 route (session + Origin + CSRF on writes).

Read: the Planner's database, read-only (instances due in the last 6 hours that are pending, claimed or delivered).
Writes: through the Planner's own routes (/instances/{id}/ack and /snooze, after /reminders/{id}/pickup when needed), so the Planner's status is the one record
of "handled"; the announcer's matching row is marked too, so the voice does not repeat what the console handled."""

from __future__ import annotations

import time
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from personal_assistant.adapters.base import SourceUnavailable
from personal_assistant.announce.ownership import reminder_owner
from personal_assistant.security.auth import api_guard

router = APIRouter(prefix="/api/v1/reminders", dependencies=[Depends(api_guard)])
FIRED_WINDOW_S = 6 * 3600
SNOOZE_OPTIONS = ("10m", "1h", "evening", "tomorrow")


class SnoozeBody(BaseModel):
    option: str = Field(default="10m", pattern="^(10m|1h|evening|tomorrow)$")


def _momentum(request: Request) -> Any:
    rt = getattr(request.app.state, "runtime", None)
    mom = getattr(getattr(rt, "env", None), "momentum", None)
    if mom is None:
        from personal_assistant.adapters.base import source_cfgs
        from personal_assistant.adapters.momentum import MomentumAdapter
        from personal_assistant.config import user_tz

        mom = MomentumAdapter(source_cfgs()["momentum"], tz=str(user_tz()))
    return mom


def _audit(request: Request, event: str, outcome: str) -> None:
    rt = getattr(request.app.state, "runtime", None)
    if rt is None:
        return
    from personal_assistant.data.db import audit

    try:
        audit(rt.conn, "user", event, tool="console.reminders", outcome=outcome, detail={})
    except Exception:  # noqa: BLE001, S110 - the audit row is best effort; the action already happened
        pass


async def fired(mom: Any, now: float | None = None) -> list[dict[str, Any]]:
    """Open fired reminders, newest first (ids, titles, times; nothing else). `instance_id` is None when the Planner's
    reminder clock has not picked the reminder up; it is then answered by `reminder_id`."""
    t = time.time() if now is None else now
    rows = await mom.due_since(int(t - FIRED_WINDOW_S))
    out = [
        {"instance_id": None if r.get("id") is None else int(r["id"]),
         "reminder_id": None if r.get("reminder_id") is None else int(r["reminder_id"]), "title": str(r.get("title", "")), "due_utc": int(r["due_utc"]),
         "due_local": str(r.get("due_local", "")), "status": str(r.get("status", ""))}
        for r in rows if (r.get("id") is not None or r.get("reminder_id") is not None) and int(r["due_utc"]) <= t
    ]  # fmt: skip
    out.sort(key=lambda r: (-int(str(r["due_utc"])), -int(str(r["instance_id"] or 0))))
    return out


@router.get("/fired")
async def fired_list(request: Request) -> dict[str, Any]:
    mom = _momentum(request)
    try:
        items = await fired(mom)
    except SourceUnavailable as e:
        raise HTTPException(503, f"the Planner cannot be read: {e}") from None
    age = None
    fn = getattr(mom, "reminder_clock_age", None)
    if fn is not None:
        try:
            age = await fn()
        except Exception:  # noqa: BLE001
            age = None
    return {
        "items": items,
        "clock": {
            "running": reminder_owner(age) == "app",
            "heartbeat_age_s": None if age is None else round(age),
        },
    }


def _mark_announcer(request: Request, iid: int, state: str, rid: int | None = None) -> None:
    svc = getattr(request.app.state, "announcer", None)
    if svc is None:
        return
    try:
        for r in svc.store.by_state("pending") + svc.store.by_state("queued"):
            if r.kind != "reminder.due":
                continue
            seen = r.payload.get("instance_id")
            if seen == iid or (rid is not None and seen is None and r.payload.get("reminder_id") == rid):
                svc.store.transition(r.key, state, reason="handled in the console")
    except Exception:  # noqa: BLE001, S110 - the Planner is the record; this only keeps the voice quiet
        pass


async def _done(request: Request, iid: int | None, rid: int | None = None) -> dict[str, Any]:
    mom = _momentum(request)
    try:
        iid = await _occurrence(mom, iid, rid)
        res = await mom.ack(iid)
    except SourceUnavailable as e:
        _audit(request, "reminder_done", "failed")
        raise HTTPException(503, str(e)) from None
    _mark_announcer(request, iid, "acked", rid)
    _audit(request, "reminder_done", "ok")
    return {"ok": True, "already": bool(res.get("already"))}


async def _snooze(request: Request, option: str, iid: int | None, rid: int | None = None) -> dict[str, Any]:
    mom = _momentum(request)
    try:
        iid = await _occurrence(mom, iid, rid)
        await mom.snooze(iid, option)
    except SourceUnavailable as e:
        _audit(request, "reminder_snooze", "failed")
        raise HTTPException(503, str(e)) from None
    _mark_announcer(request, iid, "snoozed", rid)
    _audit(request, "reminder_snooze", "ok")
    return {"ok": True, "option": option}


async def _occurrence(mom: Any, iid: int | None, rid: int | None) -> int:
    """The occurrence to act on; a reminder the Planner's clock has not picked up is picked up first."""
    return iid if iid is not None else int((await mom.pick_up(rid))["instance_id"])


@router.post("/{instance_id}/done")
async def done(instance_id: int, request: Request) -> dict[str, Any]:
    return await _done(request, instance_id)


@router.post("/{instance_id}/snooze")
async def snooze(instance_id: int, request: Request, body: SnoozeBody | None = None) -> dict[str, Any]:
    return await _snooze(request, (body or SnoozeBody()).option, instance_id)


@router.post("/unpicked/{reminder_id}/done")
async def done_unpicked(reminder_id: int, request: Request) -> dict[str, Any]:
    return await _done(request, None, reminder_id)


@router.post("/unpicked/{reminder_id}/snooze")
async def snooze_unpicked(
    reminder_id: int, request: Request, body: SnoozeBody | None = None
) -> dict[str, Any]:
    return await _snooze(request, (body or SnoozeBody()).option, None, reminder_id)
