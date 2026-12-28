"""HTML pages: chat, ops, approvals, actions, memory, data, settings, doctor, theme.css. Owner: C.

Every page reads and writes through `request.app.state.services` (the frozen contracts), so
`pa serve --fake` shows the whole UI. Optional hooks on `app.state` (set by the real app, see the
checkpoint notes): `model_status` and
`doctor_results`, each a value or a callable returning one.
"""

from __future__ import annotations

import inspect
import re
import time
from datetime import date, datetime
from typing import Any
from urllib.parse import quote
from uuid import UUID
from zoneinfo import ZoneInfo

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse, Response

from personal_assistant import ports
from personal_assistant.agent.actions import ActionError
from personal_assistant.config import assistant_name, user_tz
from personal_assistant.contracts.ops import OpsCard, OpsItem
from personal_assistant.contracts.settings import AppSettings, Countdown
from personal_assistant.data.db import audit
from personal_assistant.web import appearance
from personal_assistant.web.render import HERE, render, services_of, settings_of
from personal_assistant.web.security import PageError, SecureRoute

router = APIRouter(route_class=SecureRoute)

STALE_AFTER_S = 300
# Card ids in the order. The ops service (A) is expected to use these ids.
CARD_ORDER = (
    ("today", "Today"),
    ("goals", "Goals"),
    ("reminders", "Reminders, next 24 hours"),
    ("health", "Health nudges"),
    ("pipeline", "Pipeline"),
    ("fellowship", "Countdown"),
    ("focus", "Focus pace"),
    ("wellbeing", "Wellbeing"),
    ("assistant", "Assistant"),
)


def app_links() -> dict[str, str]:
    return {"momentum": ports.link("momentum"), "vitalis": ports.link("vitalis")}


SOURCE_INFO = {
    "momentum": ("Momentum", "Tasks, goals, reminders and your day plan."),
    "business_hub": ("Business-hub", "Pipeline, applications and follow-ups."),
    "focus_shield": ("Focus-shield", "Distraction minutes, gym and time logs."),
    "notes": ("Notes and documents", "The folders you add under Documents below."),
    "vitalis": ("Vitalis (health)", "Food, sleep, mood and measurements. Health data: off by default."),
    "wellbeing": ("Project wellbeing", "Mental-health conversations. Sensitive: off by default."),
    "web": ("Web search", "Search queries leave this machine. Off by default."),
    "desktop": (
        "Desktop control (Jarvis)",
        "Lets the assistant ask Jarvis to act on your desktop. Off by default.",
    ),
}
SENSITIVE = {"vitalis", "wellbeing"}


# --------------------------------------------------------------------------- helpers


def _uuid(text: str) -> UUID:
    try:
        return UUID(text)
    except ValueError:
        raise PageError(404, "Not found", "There is no such item.") from None


def _int(text: str) -> int:
    if not (text.isascii() and text.isdigit() and len(text) <= 12):
        raise PageError(404, "Not found", "There is no such item.")
    return int(text)


async def _form(request: Request) -> dict[str, str]:
    raw = await request.form()
    return {k: v for k, v in raw.items() if isinstance(v, str)}


def _wants_json(request: Request) -> bool:
    return "application/json" in request.headers.get("accept", "")


def _done(request: Request, path: str, code: str, payload: dict[str, Any] | None = None) -> Response:
    if _wants_json(request):
        return JSONResponse({"ok": True, **(payload or {})})
    return RedirectResponse(f"{path}?m={code}", status_code=303)


async def _hook(request: Request, name: str, default: Any) -> Any:
    value = getattr(request.app.state, name, None)
    if value is None:
        return default
    if callable(value):
        value = value()
        if inspect.isawaitable(value):
            value = await value
    return value


async def model_status(request: Request) -> dict[str, Any]:
    """{host, model, remote, ok, last_delay_s}: where prompts go. Set by the real app; no credentials here."""
    fallback: dict[str, Any] = {
        "host": None,
        "model": None,
        "remote": False,
        "ok": None,
        "last_delay_s": None,
        "reported": False,
    }
    if getattr(request.app.state, "fake", False):
        fallback = {
            "host": "127.0.0.1",
            "model": "fake-model",
            "remote": False,
            "ok": True,
            "last_delay_s": 1.2,
            "reported": True,
        }
    info = dict(await _hook(request, "model_status", fallback))
    info.setdefault("reported", True)
    return info


# --------------------------------------------------------------------------- static files and theme


@router.get("/static/{path:path}")
async def static_file(request: Request, path: str) -> Response:
    root = (HERE / "static").resolve()
    target = (root / path).resolve()
    if not target.is_relative_to(root) or not target.is_file():
        raise PageError(404, "Not found", "There is no such file.")
    media = {
        ".js": "text/javascript",
        ".css": "text/css",
        ".svg": "image/svg+xml",
        ".png": "image/png",
        ".woff2": "font/woff2",
    }.get(target.suffix)
    return FileResponse(target, media_type=media, headers={"Cache-Control": "no-cache"})


@router.get("/theme.css")
async def theme_css(request: Request) -> Response:
    a = (await settings_of(request)).appearance
    tag = appearance.etag(a)
    if request.headers.get("if-none-match") == tag:
        return Response(status_code=304, headers={"ETag": tag, "Cache-Control": "no-cache"})
    return Response(
        appearance.css_text(a), media_type="text/css", headers={"ETag": tag, "Cache-Control": "no-cache"}
    )


# --------------------------------------------------------------------------- chat


@router.get("/", response_class=HTMLResponse)
async def chat(request: Request) -> Response:
    _demo_assistant(request)
    return await render(request, "chat.html", active="chat")


@router.get("/spoken")
async def spoken(request: Request) -> Response:
    """Where "show me" lands: the chat page on the newest spoken conversation, its last answer in view. Fixed path, no
    parameter: the login link may only land on known pages (security/auth.py LANDING)."""
    conn = getattr(getattr(request.app.state, "runtime", None), "conn", None)
    row = None
    if conn is not None:
        row = conn.execute(
            "SELECT id FROM conversations WHERE id LIKE 'voice-%' ORDER BY updated_utc DESC, id DESC LIMIT 1"
        ).fetchone()
    return RedirectResponse(f"/?c={quote(str(row[0]), safe='')}" if row else "/", status_code=303)


def _demo_assistant(request: Request) -> None:
    """In `pa serve --fake` only: swap the echo assistant for a scripted one that shows markdown, tool steps,
    source links and an approval card. A test or caller that scripted its own assistant is left alone."""
    from personal_assistant.contracts.fakes import FakeAssistantService
    from personal_assistant.web import fixtures

    if not getattr(request.app.state, "fake", False):
        return
    svc = services_of(request)
    current = svc.assistant
    if type(current) is FakeAssistantService and current.script is None:
        svc.assistant = fixtures.demo_assistant(svc.approvals)


# --------------------------------------------------------------------------- ops


def _card_view(card: OpsCard, title: str, now: int) -> dict[str, Any]:
    state = card.state
    reason = card.reason
    if state == "ok" and now - card.fetched_utc > STALE_AFTER_S:
        state, reason = "stale", reason or f"last updated {round((now - card.fetched_utc) / 60)} min ago"
    if state != "ok" and not reason:
        reason = "no reason was given"
    return {
        "id": card.id,
        "title": title,
        "state": state,
        "reason": reason,
        "rows": card.items,
        "link": card.link,
        "fetched_utc": card.fetched_utc,
    }


def _fellowship_card(settings: AppSettings, now: int) -> OpsCard:
    for c in settings.countdowns:
        try:
            target = date.fromisoformat(c.date)
        except ValueError:
            continue
        today = datetime.fromtimestamp(now, user_tz()).date()
        days = (target - today).days
        value = (
            f"{days} days"
            if days > 1
            else "1 day"
            if days == 1
            else "today"
            if days == 0
            else f"{-days} days ago"
        )
        return OpsCard(
            id="fellowship",
            title="Countdown",
            state="ok",
            items=[OpsItem(label=c.label, value=value, detail=f"{c.date} ({user_tz().key})")],
            fetched_utc=now,
        )
    return OpsCard(
        id="fellowship",
        title="Countdown",
        state="unavailable",
        reason="no countdown date is set (Settings)",
        fetched_utc=now,
    )


async def _assistant_card(request: Request, settings: AppSettings, now: int) -> OpsCard:
    pending = len(await services_of(request).approvals.pending())
    model = await model_status(request)
    items = [
        OpsItem(label="Pending approvals", value=str(pending), link="/approvals"),
        OpsItem(label="Kill switch", value="ON" if settings.kill_switch else "off"),
    ]
    if model.get("reported"):
        ok = model.get("ok")
        items.append(
            OpsItem(
                label="Model",
                value="reachable" if ok else "not reachable" if ok is False else "unknown",
                detail=f"{model.get('host')}",
            )
        )
        if model.get("last_delay_s") is not None:
            items.append(OpsItem(label="Last reply delay", value=f"{model['last_delay_s']} s"))
    return OpsCard(
        id="assistant", title="Assistant", state="ok", items=items, link="/settings", fetched_utc=now
    )


async def _cards(request: Request, *, refresh: bool) -> list[dict[str, Any]]:
    now = int(time.time())
    settings = await settings_of(request)
    by_id: dict[str, OpsCard] = {}
    problem: str | None = None
    try:
        by_id = {c.id: c for c in (await services_of(request).ops.snapshot(refresh=refresh)).cards}
    except Exception as exc:  # noqa: BLE001
        problem = f"the ops service failed ({type(exc).__name__})"
    views = []
    for cid, title in CARD_ORDER:
        card = by_id.get(cid)
        if card is None and cid == "fellowship":
            card = _fellowship_card(settings, now)
        if card is None and cid == "assistant":
            card = await _assistant_card(request, settings, now)
        if card is None:
            card = OpsCard(
                id=cid,
                title=title,
                state="unavailable",
                reason=problem or "the ops service did not report this card",
                fetched_utc=now,
            )
        views.append(_card_view(card, title, now))
    return views


@router.get("/ops", response_class=HTMLResponse)
async def ops(request: Request) -> Response:
    return await render(request, "ops.html", active="ops", cards=await _cards(request, refresh=False))


@router.get("/ops/cards/{card_id}", response_class=HTMLResponse)
async def ops_card(request: Request, card_id: str) -> Response:
    refresh = request.query_params.get("refresh") == "1"
    for view in await _cards(request, refresh=refresh):
        if view["id"] == card_id:
            return await render(request, "_card_fragment.html", card=view)
    raise PageError(404, "Not found", "There is no such card.")


# --------------------------------------------------------------------------- approvals and actions


@router.get("/approvals", response_class=HTMLResponse)
async def approvals(request: Request) -> Response:
    from personal_assistant.agent.forget_view import forget_text

    services = services_of(request)
    pending = await services.approvals.pending()
    rt = getattr(request.app.state, "runtime", None)
    forgets = (
        {a.id: await forget_text(rt.conn, services.memory, a) for a in pending} if rt is not None else {}
    )
    return await render(
        request, "approvals.html", active="approvals", pending=pending, forgets=forgets, links=app_links()
    )


async def _decide(request: Request, action_id: str, verb: str) -> Response:
    service = services_of(request).approvals
    ident = _uuid(action_id)
    try:
        record = await (service.approve(ident) if verb == "approve" else service.reject(ident))
    except KeyError:
        raise PageError(404, "Not found", "That approval no longer exists.") from None
    return _done(
        request,
        "/approvals",
        "approved" if verb == "approve" else "rejected",
        {"status": record.status, "summary": record.result.summary if record.result else None},
    )


@router.post("/approvals/{action_id}/approve")
async def approve(request: Request, action_id: str) -> Response:
    return await _decide(request, action_id, "approve")


@router.post("/approvals/{action_id}/reject")
async def reject(request: Request, action_id: str) -> Response:
    return await _decide(request, action_id, "reject")


VIA_LABELS = {
    "click": "Click in the app",
    "voice_yes": "Voice: yes",
    "voice_code": "Voice: code",
    "notification": "Notification button",
    "hotkey": "Hotkey or pa approve",
}


def _approval_vias(request: Request, ids: list[str]) -> dict[str, str]:
    """How each approved action was approved, from the audit log's `approval.decided` rows (read only)."""
    runtime = getattr(request.app.state, "runtime", None)
    if runtime is None or not ids:
        return {}
    import json

    out: dict[str, str] = {}
    try:
        marks = ",".join("?" * len(ids))
        rows = runtime.conn.execute(
            f"SELECT action_id, detail_json FROM audit_log WHERE event='approval.decided' AND action_id IN ({marks})",  # noqa: S608
            ids,
        ).fetchall()
        for r in rows:
            via = (json.loads(r[1] or "{}") or {}).get("via")
            if isinstance(via, str):
                out[str(r[0])] = via
    except Exception:  # noqa: BLE001 - the Actions page must not break on an audit read
        return {}
    return out


@router.get("/actions", response_class=HTMLResponse)
async def actions(request: Request) -> Response:
    records = await services_of(request).actions.recent(100)
    now = int(time.time())
    rows = [
        {
            "r": r,
            "can_undo": r.status == "succeeded"
            and r.result is not None
            and r.result.undo is not None
            and r.result.undo.expires_utc > now,
        }
        for r in records
    ]
    vias = _approval_vias(request, [str(r.id) for r in records])
    for row, rec in zip(rows, records, strict=True):
        row["via"] = VIA_LABELS.get(vias.get(str(rec.id), ""), None)
    return await render(request, "actions.html", active="actions", rows=rows)


@router.post("/actions/{action_id}/undo")
async def undo(request: Request, action_id: str) -> Response:
    try:
        await services_of(request).actions.undo(_uuid(action_id))
    except KeyError:
        raise PageError(404, "Not found", "That action no longer exists.") from None
    except ActionError as exc:  # not undone, or only a part of it: never shown as "undone"
        raise PageError(exc.status, "Not undone", str(exc)) from None
    return _done(request, "/actions", "undone")


# --------------------------------------------------------------------------- memory


async def _memory_list(request: Request) -> list[Any]:
    mem = services_of(request).memory
    safe = getattr(
        mem, "list_items_safe", None
    )  # a row this key cannot open shows a placeholder, never a 500
    return await (safe() if safe is not None else mem.list_items())


@router.get("/memory", response_class=HTMLResponse)
async def memory(request: Request) -> Response:
    items = await _memory_list(request)
    items = sorted(items, key=lambda m: (not m.pinned, -m.updated_utc))
    return await render(request, "memory.html", active="memory", items=items)


@router.post("/memory")
async def memory_add(request: Request) -> Response:
    form = await _form(request)
    text = form.get("text", "").strip()
    kind = form.get("kind", "fact")
    if not text or len(text) > 500 or kind not in ("fact", "preference"):
        items = await _memory_list(request)
        return await render(
            request,
            "memory.html",
            422,
            active="memory",
            items=items,
            error="Write 1 to 500 characters.",
            error_field="text",
        )
    card = _memory_crisis(request, text)
    if card is not None:
        return await render(
            request, "memory.html", 200, active="memory", items=await _memory_list(request), error=card,
            error_field="text",
        )  # fmt: skip
    from personal_assistant.api.routes import _write_gate

    try:
        await _write_gate(request, "memory.create")  # kill switch, then the per-minute cap
    except HTTPException as exc:
        return await render(
            request, "memory.html", exc.status_code, active="memory", items=await _memory_list(request),
            error=str(exc.detail), error_field="text",
        )  # fmt: skip
    await services_of(request).memory.create(text, kind=kind)  # type: ignore[arg-type]
    return _done(request, "/memory", "added")


def _memory_crisis(request: Request, text: str | None) -> str | None:
    """Crisis wording is never stored as a memory. The fixed card's words (agent/crisis.py) as one message for
    the page, an ids-only `crisis.shown` row, nothing written. None when the text is fine."""
    if not text:
        return None
    from personal_assistant.agent import crisis, crisis_audit

    card = crisis.check_crisis_or_gentle(text)
    if card is None:
        return None
    rt = getattr(request.app.state, "runtime", None)
    if rt is not None:
        crisis_audit.record(rt.conn, "quick", text)
    return " ".join(["Not saved.", crisis.REACH_OUT, *card.lines])


@router.post("/memory/{memory_id}")
async def memory_update(request: Request, memory_id: str) -> Response:
    form = await _form(request)
    ident = _int(memory_id)
    text = form.get("text")
    if text is not None and (not text.strip() or len(text) > 500):
        items = await _memory_list(request)
        return await render(
            request,
            "memory.html",
            422,
            active="memory",
            items=items,
            error="Write 1 to 500 characters.",
            error_field=f"text-{ident}",
        )
    card = _memory_crisis(request, text)
    if card is not None:
        return await render(
            request, "memory.html", 200, active="memory", items=await _memory_list(request), error=card,
            error_field=f"text-{ident}",
        )  # fmt: skip
    from personal_assistant.api.routes import _write_gate, memory_adds

    if await memory_adds(
        request, ident, text, form.get("pinned") == "on", form.get("share_with_llm") == "on"
    ):
        try:  # with the kill switch on only un-sharing and un-pinning go through (see api/routes.py)
            await _write_gate(request, "memory.update")
        except HTTPException as exc:
            return await render(
                request, "memory.html", exc.status_code, active="memory", items=await _memory_list(request),
                error=str(exc.detail), error_field=f"text-{ident}",
            )  # fmt: skip
    try:
        await services_of(request).memory.update(
            ident,
            text=text.strip() if text is not None else None,
            pinned=form.get("pinned") == "on",
            share_with_llm=form.get("share_with_llm") == "on",
        )
    except KeyError:
        raise PageError(404, "Not found", "That memory no longer exists.") from None
    return _done(request, "/memory", "saved")


@router.get("/memory/{memory_id}/delete", response_class=HTMLResponse)
async def memory_delete_confirm(request: Request, memory_id: str) -> Response:
    ident = _int(memory_id)
    item = next((m for m in await _memory_list(request) if m.id == ident), None)
    if item is None:
        raise PageError(404, "Not found", "That memory no longer exists.")
    return await render(
        request,
        "memory_delete.html",
        active="memory",
        item=item,
        crumbs=[(assistant_name(), "/"), ("Memory", "/memory"), ("Delete", None)],
    )


@router.post("/memory/{memory_id}/delete")
async def memory_delete(request: Request, memory_id: str) -> Response:
    form = await _form(request)
    if form.get("confirm") != "yes":
        raise PageError(400, "Not deleted", "Deleting needs the confirmation button.")
    try:
        await services_of(request).memory.delete(_int(memory_id))
    except KeyError:
        raise PageError(404, "Not found", "That memory no longer exists.") from None
    return _done(request, "/memory", "deleted")


# --------------------------------------------------------------------------- data


@router.get("/data", response_class=HTMLResponse)
async def data(request: Request) -> Response:
    svc = services_of(request)
    settings = await settings_of(request)
    sources = await svc.ingest.list_sources()
    statuses = {s.source_id: s for s in await svc.ingest.status()}
    apps = [
        {
            "key": k,
            "label": SOURCE_INFO.get(k, (k, ""))[0],
            "about": SOURCE_INFO.get(k, (k, ""))[1],
            "policy": p,
            "sensitive": k in SENSITIVE,
        }
        for k, p in settings.sources.items()
    ]
    return await render(request, "data.html", active="data", apps=apps, sources=sources, statuses=statuses)


@router.post("/data/apps/{key}")
async def data_app(request: Request, key: str) -> Response:
    form = await _form(request)
    svc = services_of(request)
    settings = await svc.settings.get()
    if key not in settings.sources:
        raise PageError(404, "Not found", "There is no such source.")
    policy = settings.sources[key].model_copy(
        update={"enabled": form.get("enabled") == "on", "share_with_llm": form.get("share_with_llm") == "on"}
    )
    if not policy.enabled:
        policy = policy.model_copy(update={"share_with_llm": False})
    settings.sources[key] = policy
    await svc.settings.put(settings)
    return _done(request, "/data", "saved")


@router.post("/data/sources")
async def data_source_add(request: Request) -> Response:
    form = await _form(request)
    path = form.get("path", "").strip()
    if not path or len(path) > 500 or "\x00" in path or not path.startswith(("/", "~")):
        svc = services_of(request)
        return await render(
            request,
            "data.html",
            422,
            active="data",
            error="Enter the full path of a folder, starting with / or ~.",
            error_field="path",
            **await _data_context(request, svc),
        )
    await services_of(request).ingest.add_source(path, globs=form.get("globs", "").strip() or None)
    return _done(request, "/data", "added")


async def _data_context(request: Request, svc: Any) -> dict[str, Any]:
    settings = await settings_of(request)
    statuses = {s.source_id: s for s in await svc.ingest.status()}
    apps = [
        {
            "key": k,
            "label": SOURCE_INFO.get(k, (k, ""))[0],
            "about": SOURCE_INFO.get(k, (k, ""))[1],
            "policy": p,
            "sensitive": k in SENSITIVE,
        }
        for k, p in settings.sources.items()
    ]
    return {"apps": apps, "sources": await svc.ingest.list_sources(), "statuses": statuses}


@router.post("/data/sources/{source_id}")
async def data_source_update(request: Request, source_id: str) -> Response:
    form = await _form(request)
    try:
        await services_of(request).ingest.update_source(
            _int(source_id),
            enabled=form.get("enabled") == "on",
            share_with_llm=form.get("share_with_llm") == "on",
        )
    except KeyError:
        raise PageError(404, "Not found", "That folder no longer exists.") from None
    return _done(request, "/data", "saved")


@router.post("/data/sources/{source_id}/scan")
async def data_source_scan(request: Request, source_id: str) -> Response:
    try:
        await services_of(request).ingest.scan(_int(source_id))
    except KeyError:
        raise PageError(404, "Not found", "That folder no longer exists.") from None
    return _done(request, "/data", "scanned")


# --------------------------------------------------------------------------- settings


def voice_classes() -> dict[str, list[str]]:
    """Which tools a spoken answer may approve (read from the agent policy allowlist) and which need a physical action."""
    from personal_assistant.agent.policy import NEVER_VOICE, VOICE_CLASS, VoiceClass

    return {
        "say_yes": sorted(t for t, c in VOICE_CLASS.items() if c == VoiceClass.A),
        "code": sorted(t for t, c in VOICE_CLASS.items() if c == VoiceClass.B),
        "physical": sorted(NEVER_VOICE),
    }


async def _settings_context(request: Request, settings: AppSettings, **extra: Any) -> dict[str, Any]:
    a = settings.appearance
    return {
        "active": "settings",
        "s": settings,
        "themes": appearance.THEMES,
        "densities": appearance.DENSITIES,
        "sizes": appearance.TEXT_SIZES,
        "accents": appearance.ACCENTS,
        "accent_choice": appearance.preset_id(a.accent),
        "model": await model_status(request),
        "voice_classes": voice_classes(),
        "ann": _announcer_view(request),
        **extra,
    }


VOCALINUX_ENTRY = "PipeWire ALSA [python3.12]"


def _announcer_view(request: Request) -> dict[str, Any] | None:
    """Current announcer settings plus quiet hours, or None when the announcer is not running (fake mode, tests)."""
    svc = getattr(request.app.state, "announcer", None)
    if svc is None:
        return None
    st = svc.settings()
    qs, qe = svc._quiet()
    return {
        "s": st,
        "quiet_start": qs,
        "quiet_end": qe,
        "vocalinux": VOCALINUX_ENTRY,
        "ignored": "\n".join(st.meeting_ignore_apps),
        "learned": svc.learned_view(),
    }


@router.get("/settings", response_class=HTMLResponse)
async def settings_page(request: Request) -> Response:
    return await render(
        request, "settings.html", **await _settings_context(request, await settings_of(request))
    )


@router.post("/settings/appearance")
async def settings_appearance(request: Request) -> Response:
    form = await _form(request)
    svc = services_of(request).settings
    current = await svc.get()
    try:
        current.appearance = appearance.build(form)
    except appearance.FieldError as exc:
        ctx = await _settings_context(request, current, error=str(exc), error_field=exc.field, form=form)
        return await render(request, "settings.html", 422, **ctx)
    await svc.put(current)
    return _done(request, "/settings", "saved")


@router.post("/settings/voice")
async def settings_voice(request: Request) -> Response:
    form = await _form(request)
    svc = services_of(request).settings
    current = await svc.get()
    try:
        speed = float(form.get("speed", "1"))
        if not 0.5 <= speed <= 2.0:
            raise ValueError
    except ValueError:
        ctx = await _settings_context(
            request, current, error="Speed must be a number from 0.5 to 2.", error_field="speed"
        )
        return await render(request, "settings.html", 422, **ctx)
    mode = form.get("mode", "ptt")
    voice = form.get("voice", "").strip()
    from personal_assistant.voice.native.wake import clean_wake_phrase

    try:
        wake_phrase = clean_wake_phrase(form.get("wake_phrase"))
    except ValueError as exc:
        ctx = await _settings_context(request, current, error=str(exc), error_field="wake_phrase", form=form)
        return await render(request, "settings.html", 422, **ctx)
    if (
        mode not in ("ptt", "handsfree")
        or not voice
        or len(voice) > 40
        or not voice.replace("_", "").isalnum()
    ):
        ctx = await _settings_context(
            request,
            current,
            error="Choose a voice name (letters, digits, underscore) and a mode.",
            error_field="voice",
        )
        return await render(request, "settings.html", 422, **ctx)
    current.voice = current.voice.model_copy(
        update={
            "mode": mode,
            "voice": voice,
            "speed": speed,
            "barge_in": form.get("barge_in") == "on",
            "wake_phrase": wake_phrase,
        }
    )
    await svc.put(current)
    return _done(request, "/settings", "saved")


@router.post("/settings/about")
async def settings_about(request: Request) -> Response:
    """The user's About-you profile. Times are HH:MM, the zone must exist, units metric/imperial/none."""
    from zoneinfo import ZoneInfoNotFoundError

    from personal_assistant.contracts.settings import AboutYou

    form = await _form(request)
    svc = services_of(request).settings
    current = await svc.get()
    keys = ("name", "timezone", "wake_time", "work_start", "work_end", "units")
    data = {k: str(form.get(k, "") or "").strip() for k in keys}
    error = ""
    if not re.fullmatch(r"[A-Za-z .'-]{0,40}", data["name"]):
        error = "Use letters, spaces, dots, apostrophes or hyphens for the name (40 at most)."
    elif any(data[k] and not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", data[k]) for k in keys[2:5]):
        error = "Times must look like 09:00."
    elif data["units"] not in ("", "metric", "imperial"):
        error = "Units must be metric, imperial or not set."
    elif data["timezone"]:
        try:
            ZoneInfo(data["timezone"])
        except (ZoneInfoNotFoundError, ValueError):
            error = "That time zone is not known. Use a name like Europe/Paris."
    if not error:
        current.about = AboutYou.model_validate(data)
    if error:
        ctx = await _settings_context(request, current, error=error, error_field="about", form=form)
        return await render(request, "settings.html", 422, **ctx)
    await svc.put(current)
    from personal_assistant.config import set_profile_tz

    set_profile_tz(current.about.timezone)  # the assistant's clock follows the saved zone
    return _done(request, "/settings", "saved")


@router.post("/settings/kill")
async def settings_kill(request: Request) -> Response:
    form = await _form(request)
    svc = services_of(request).settings
    current = await svc.get()
    current.kill_switch = form.get("state") == "on"
    await svc.put(current)
    rt = getattr(request.app.state, "runtime", None)
    if rt is not None:
        audit(
            rt.conn,
            "user",
            "kill_switch",
            outcome="on" if current.kill_switch else "off",
            detail={"via": "web"},
        )
    return _done(
        request,
        "/settings",
        "killed" if current.kill_switch else "revived",
        {"kill_switch": current.kill_switch},
    )


@router.post("/settings/announcer")
async def settings_announcer(request: Request) -> Response:
    form = await _form(request)
    svc = getattr(request.app.state, "announcer", None)
    current = await settings_of(request)
    if svc is None:
        ctx = await _settings_context(
            request,
            current,
            error="The announcer is not running, so its settings cannot be saved.",
            error_field="announcer",
        )
        return await render(request, "settings.html", 422, **ctx)
    apps = [a.strip() for a in form.get("meeting_ignore_apps", "").splitlines() if a.strip()]
    if form.get("add_vocalinux") and VOCALINUX_ENTRY not in apps:
        apps.append(VOCALINUX_ENTRY)
    try:
        if any(len(a) > 100 for a in apps):
            raise ValueError("Each app name must be 100 characters or fewer.")
        patch: dict[str, Any] = {
            "enabled": form.get("enabled") == "on",
            "privacy_mode": form.get("privacy_mode") == "on",
            "meeting_ignore_apps": apps,
            "suggestions_per_day": int(form.get("suggestions_per_day", "3")),
            "budget": {
                "min_gap_s": int(form.get("min_gap_s", "300")),
                "per_hour": int(form.get("per_hour", "8")),
                "per_day": int(form.get("per_day", "40")),
            },
        }
        qs, qe = form.get("quiet_start", "").strip(), form.get("quiet_end", "").strip()
        rt = getattr(request.app.state, "runtime", None)
        briefing = getattr(rt, "briefing", None)
        if (qs or qe) and briefing is None:
            raise ValueError("Quiet hours are stored by the briefing, which is not running.")
        svc.update_settings(patch)
        if briefing is not None and (qs or qe):
            briefing.set_config({"quiet_start": qs or None, "quiet_end": qe or None})
    except ValueError as exc:
        msg = str(exc)
        if "invalid literal" in msg:
            msg = "Limits must be whole numbers."
        ctx = await _settings_context(request, current, error=msg[:200], error_field="announcer", form=form)
        return await render(request, "settings.html", 422, **ctx)
    return _done(request, "/settings", "saved")


@router.post("/settings/announcer/learned/reset")
async def settings_announcer_learned_reset(request: Request) -> Response:
    form = await _form(request)
    svc = getattr(request.app.state, "announcer", None)
    if svc is None:
        ctx = await _settings_context(
            request,
            await settings_of(request),
            error="The announcer is not running, so there is nothing to reset.",
            error_field="announcer",
        )
        return await render(request, "settings.html", 422, **ctx)
    svc.reset_learned(form.get("kind", "").strip() or None)
    return _done(request, "/settings", "saved")


@router.post("/settings/privacy")
async def settings_privacy(request: Request) -> Response:
    form = await _form(request)
    svc = services_of(request).settings
    current = await svc.get()
    from personal_assistant.adapters.web_search import apply_switch

    apply_switch(current, form.get("web_search_enabled") == "on")  # flag + `web` policy + sharing
    label = form.get("countdown_label", "").strip()
    day = form.get("countdown_date", "").strip()
    if label or day:
        try:
            if not label or len(label) > 60:
                raise ValueError("label")
            date.fromisoformat(day)
        except ValueError:
            ctx = await _settings_context(
                request,
                current,
                error="Give the countdown a label (up to 60 characters) and a date like 2027-03-01.",
                error_field="countdown_date",
            )
            return await render(request, "settings.html", 422, **ctx)
        current.countdowns = [Countdown(label=label, date=day)]
    await svc.put(current)
    return _done(request, "/settings", "saved")


# --------------------------------------------------------------------------- doctor


async def doctor_results(request: Request) -> list[dict[str, Any]] | None:
    fake = [
        {"name": "Database", "status": "ok", "detail": "schema version matches (fake data)"},
        {"name": "Model endpoint", "status": "warn", "detail": "fake mode: no real model is contacted"},
        {"name": "Voice engines", "status": "fail", "detail": "not checked in fake mode"},
    ]
    results: list[dict[str, Any]] | None = await _hook(
        request, "doctor_results", fake if getattr(request.app.state, "fake", False) else None
    )
    return results


@router.get("/doctor", response_class=HTMLResponse)
async def doctor(request: Request) -> Response:
    return await render(request, "doctor.html", active="doctor", results=await doctor_results(request))


from personal_assistant.web import ui as _ui  # noqa: E402  (after the helpers it imports lazily)

router.include_router(_ui.router)
