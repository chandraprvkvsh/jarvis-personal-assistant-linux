"""`/api/v1/console/quick/*` and `/api/v1/console/overview`: the Console's direct actions and the user's own screen.

Same guard as console/api.py: a session (middleware), and for POST an allowed Origin plus the double-submit CSRF header
(`api_guard`). Each write is the user's own button press: it needs `confirm: true` and a client `request_id`, is refused
while the kill switch is on, is audited by kind and ids only, and is never a model tool.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from personal_assistant.adapters.quick_writes import QuickWrites
from personal_assistant.console import quick as q
from personal_assistant.security.auth import api_guard

router = APIRouter(prefix="/api/v1/console", dependencies=[Depends(api_guard)])
_ID = re.compile(r"^(?:\d{1,12}|[0-9a-f]{8,64})$")


def _err(status: int, message: str, field: str | None = None) -> JSONResponse:
    body: dict[str, Any] = {"error": message}
    if field:
        body["field"] = field
    return JSONResponse(body, status_code=status, headers={"Cache-Control": "no-store"})


async def _kill_on(request: Request) -> bool:
    try:
        return bool((await request.app.state.services.settings.get()).kill_switch)
    except Exception:  # noqa: BLE001
        return True  # cannot tell: fail closed


async def _body(request: Request) -> dict[str, Any]:
    declared = request.headers.get("content-length")
    if declared is not None and (not declared.isdigit() or int(declared) > q.MAX_BODY):
        raise q.QuickError(413, "request body too large")
    chunks: list[bytes] = []
    seen = 0
    async for chunk in request.stream():
        seen += len(chunk)
        if seen > q.MAX_BODY:
            raise q.QuickError(413, "request body too large")
        chunks.append(chunk)
    try:
        data = json.loads(b"".join(chunks) or b"{}")
    except (ValueError, RecursionError):  # includes bad UTF-8; the message never echoes the input
        raise q.QuickError(422, "body must be a JSON object", "body") from None
    if not isinstance(data, dict):
        raise q.QuickError(422, "body must be a JSON object", "body")
    return data


def _ids(result: dict[str, Any]) -> str:
    out = []
    for k, v in result.items():
        if k.endswith("_id") and v is not None and _ID.fullmatch(str(v)):
            out.append(f"{k}={v}")
    return ",".join(out)


def _audit(request: Request, kind: str, outcome: str) -> None:
    rt = getattr(request.app.state, "runtime", None)
    if rt is None:
        return
    try:
        from personal_assistant.data.db import audit

        audit(rt.conn, "user", f"quick.{kind}", outcome=outcome[:120], detail={"via": "api"})
    except Exception:  # noqa: BLE001, S110 - an audit failure must not turn a done write into an error
        pass


def _crisis_audit(request: Request, parsed: dict[str, Any]) -> None:
    """The ids-only crisis.shown row (agent/crisis_audit.py): surface, pattern family, script. Never the text."""
    rt = getattr(request.app.state, "runtime", None)
    if rt is None:
        return
    from personal_assistant.agent import crisis_audit

    crisis_audit.record(rt.conn, "quick", " ".join(v for v in parsed.values() if isinstance(v, str) and v))


def _now() -> float:
    return time.time()


def _stay() -> dict[str, str]:
    from personal_assistant.agent.crisis import STAY_OFFER

    return {"question": STAY_OFFER, "answer": "POST /api/v1/console/quick/stay"}


STAY = _stay()


def _idem(request: Request) -> q.Idempotency:
    st = request.app.state
    if getattr(st, "quick_idem", None) is None:
        rt = getattr(st, "runtime", None)
        st.quick_idem = q.Idempotency(conn=getattr(rt, "conn", None))  # survives a restart (D-E5-4)
    return st.quick_idem  # type: ignore[no-any-return]


def _writes(request: Request) -> QuickWrites:
    return getattr(request.app.state, "quick_writes", None) or QuickWrites()


async def _run(
    request: Request,
    kind: str,
    parse: Callable[[dict[str, Any]], dict[str, Any]],
    act: Callable[[Request, dict[str, Any], str], Awaitable[dict[str, Any]]],
) -> JSONResponse:
    try:
        data = await _body(request)
        rid = q.common(data)
        try:
            parsed = parse(data)
        except q.QuickError:
            # a field that is too long (or otherwise refused) must not hide crisis wording behind a 422
            card = await asyncio.to_thread(q.crisis_card_raw, data)  # a bounded scan, off the event loop
            if card is None:
                raise
            _audit(request, kind, "crisis")
            _crisis_audit(request, {k: v for k, v in data.items() if isinstance(v, str)})
            return JSONResponse(
                {"ok": True, "crisis": True, "card": card, "stay": STAY},
                headers={"Cache-Control": "no-store"},
            )
        # safety before everything else, for EVERY action: crisis wording is never written or forwarded anywhere
        card = q.crisis_card_for(parsed)
        if card is not None:
            _audit(request, kind, "crisis")
            _crisis_audit(request, parsed)
            return JSONResponse(
                {"ok": True, "crisis": True, "card": card, "stay": STAY},
                headers={"Cache-Control": "no-store"},
            )
        q.need_confirm(data)
        if await _kill_on(request):
            _audit(request, kind, "refused:kill_switch")
            raise q.QuickError(409, "The kill switch is on, so changes are paused. Turn it off to add this.")
        idem = _idem(request)
        key = (kind, rid)
        digest = q.body_digest(kind, parsed)
        cached = idem.get(key, digest)
        if cached is not None:
            return JSONResponse(cached, headers={"Cache-Control": "no-store"})
        async with idem.hold(key):
            cached = idem.get(key, digest)  # a duplicate that waited for the first one
            if cached is not None:
                return JSONResponse(cached, headers={"Cache-Control": "no-store"})
            from personal_assistant.security import ratelimit

            cap = ratelimit.cap_for(request.app.state)  # shared with the chat path; a replay above is free
            wait = cap.allow()
            if wait:
                _audit(request, kind, "refused:rate_limited")
                return JSONResponse(
                    {"error": cap.text(wait)},
                    status_code=429,
                    headers={"Cache-Control": "no-store", "Retry-After": str(wait)},
                )
            try:
                result = await act(request, parsed, rid)
            except q.QuickError as e:
                _audit(request, kind, f"failed:{e.status}")
                raise
            idem.put(key, digest, result)
        _audit(request, kind, f"ok:{_ids(result)}")
        return JSONResponse(result, headers={"Cache-Control": "no-store"})
    except q.QuickError as e:
        return _err(e.status, e.message, e.field)
    except Exception:  # noqa: BLE001 - hostile input must never become a stack trace; nothing of the body is kept
        _audit(request, kind, "failed:unexpected")
        return _err(500, "Something went wrong. Nothing was changed that could be confirmed.")


def _simple(
    fn: Callable[[QuickWrites, dict[str, Any], str], Awaitable[dict[str, Any]]],
) -> Callable[..., Any]:
    async def act(request: Request, p: dict[str, Any], rid: str) -> dict[str, Any]:
        return await fn(_writes(request), p, rid)

    return act


@router.post("/quick/task")
async def quick_task(request: Request) -> JSONResponse:
    return await _run(request, "task", q.parse_task, _simple(q.do_task))


@router.post("/quick/note")
async def quick_note(request: Request) -> JSONResponse:
    async def act(request: Request, p: dict[str, Any], rid: str) -> dict[str, Any]:
        # health or relationship text is kept as a private local note, never forwarded to the Planner
        # (which turns captures into suggestions with its own model) and never shared with a model here
        from personal_assistant.security.content_category import classify, notice

        category = classify(p["text"])
        rt = getattr(request.app.state, "runtime", None)
        if category is None or rt is None:
            if category is not None:
                raise q.QuickError(
                    503, "This reads like a private note and could not be kept privately, so it was not sent."
                )
            return await q.do_note(_writes(request), p, rid)
        from personal_assistant.tools.extra import add_quick_note

        did = add_quick_note(rt.conn, p["text"])
        return {"ok": True, "message": notice(category), "note_id": did, "private": True}

    return await _run(request, "note", q.parse_note, act)


@router.post("/quick/reminder")
async def quick_reminder(request: Request) -> JSONResponse:
    return await _run(request, "reminder", q.parse_reminder, _simple(q.do_reminder))


@router.post("/quick/focus")
async def quick_focus(request: Request) -> JSONResponse:
    return await _run(request, "focus", q.parse_focus, _simple(q.do_focus))


@router.post("/quick/lead")
async def quick_lead(request: Request) -> JSONResponse:
    return await _run(request, "lead", q.parse_lead, _simple(q.do_lead))


@router.post("/quick/health")
async def quick_health(request: Request) -> JSONResponse:
    return await _run(request, "health", q.parse_health, _simple(q.do_health))


@router.post("/quick/relationship")
async def quick_relationship(request: Request) -> JSONResponse:
    async def act(request: Request, p: dict[str, Any], rid: str) -> dict[str, Any]:
        rt = getattr(request.app.state, "runtime", None)
        memory = getattr(getattr(rt, "env", None), "memory", None)
        if memory is None:
            raise q.QuickError(503, "The assistant's memory is not available here.")
        return await q.store_relationship(memory, p)

    return await _run(request, "relationship", q.parse_relationship, act)


@router.post("/quick/stay")
async def quick_stay(request: Request) -> JSONResponse:
    """The user's yes/no to the quick card's "Do you want me to keep talking?": the same fixed answer as chat
    (`crisis.stay_reply`), no model, nothing stored but nothing written either. Only within STAY_WINDOW_S of a quick
    card (its ids-only `crisis.shown` row, surface quick). The crisis check runs first on the answer."""
    from personal_assistant.agent import crisis, crisis_audit

    try:
        data = await _body(request)
        q._only(data, {"answer", "request_id"})
        answer = data.get("answer")
        if not isinstance(answer, str) or not answer.strip() or len(answer) > 200:
            raise q.QuickError(422, "answer must be a short yes or no", "answer")
        card = q.crisis_card(answer)
        if card is not None:
            _crisis_audit(request, {"answer": answer})
            return JSONResponse(
                {"ok": True, "crisis": True, "card": card, "stay": STAY},
                headers={"Cache-Control": "no-store"},
            )
        reply = crisis.stay_reply(answer)
        if reply is None:
            raise q.QuickError(422, "Please answer yes or no.", "answer")
        rt = getattr(request.app.state, "runtime", None)
        since = int(_now() - crisis.STAY_WINDOW_S)
        recent = False
        if rt is not None:
            for r in rt.conn.execute(
                "SELECT detail_json FROM audit_log WHERE event=? AND ts>=? ORDER BY id DESC LIMIT 20",
                (crisis_audit.EVENT, since),
            ):
                try:
                    recent = json.loads(r[0] or "{}").get("surface") == "quick"
                except (ValueError, AttributeError):
                    recent = False
                if recent:
                    break
        if not recent:
            raise q.QuickError(409, "There is no recent card to answer.")
        return JSONResponse({"ok": True, "reply": reply}, headers={"Cache-Control": "no-store"})
    except q.QuickError as e:
        return _err(e.status, e.message, e.field)
    except Exception:  # noqa: BLE001 - nothing of the body is kept
        return _err(500, "Something went wrong.")


@router.get("/overview")
async def overview(request: Request) -> JSONResponse:
    """Read-only, for the user's own screen. Every section is independent; reads still work with the kill switch on."""
    try:
        cfgs = getattr(request.app.state, "quick_cfgs", None)
        body = await q.build_overview(request.app.state, cfgs)
    except Exception:  # noqa: BLE001
        return _err(500, "The overview could not be built.")
    from personal_assistant.web.ui import (
        voice_field,  # `voice` only when a provider is registered (else omitted)
    )

    voice = await voice_field(request.app.state)
    if voice is not None:
        body["voice"] = voice
    return JSONResponse(body, headers={"Cache-Control": "no-store"})
