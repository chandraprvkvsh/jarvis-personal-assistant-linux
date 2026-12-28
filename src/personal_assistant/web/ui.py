"""UI support routes (owner: C): page shells for the newer pages, `/ui/status`, `/ui/tracker`, the manifest, and
web-local demo fixtures that exist only in `pa serve --fake`.

The briefing, routines and search pages read `/api/v1/briefing`, `/api/v1/routines` and `/api/v1/search` (built by
the backend). When one answers 404 the page says "not available yet"; in fake mode the page falls back to
`/ui/fixtures/<name>` so the whole UI can be reviewed with throwaway data.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

from personal_assistant.config import assistant_name
from personal_assistant.web import fixtures, tracker
from personal_assistant.web.render import render, services_of, settings_of
from personal_assistant.web.security import PageError, SecureRoute

router = APIRouter(route_class=SecureRoute)


def _fake(request: Request) -> bool:
    return bool(getattr(request.app.state, "fake", False))


def _fixture_store(request: Request) -> dict[str, Any]:
    state = request.app.state
    if not hasattr(state, "ui_fixtures"):
        state.ui_fixtures = {
            "routines": fixtures.fake_routines(),
            "next_rid": 10,
            "suggestions": fixtures.fake_suggestions(),
            "briefing_settings": {
                "enabled": True,
                "time": "07:30",
                "notify": True,
                "quiet_start": "22:00",
                "quiet_end": "07:00",
                "llm_timeout_s": 25,
            },
            "voice_approvals": {"enabled": True, "mode": "standard", "show_code_on_screen": True},
            "semantic": {
                "enabled": False,
                "available": True,
                "model": "bge-small (fake)",
                "indexed": 0,
                "chunks": 42,
                "reason": None,
            },
        }
    store: dict[str, Any] = state.ui_fixtures
    return store


# --------------------------------------------------------------------------- JSON for the shell and dashboard


@router.get("/ui/status")
async def ui_status(request: Request) -> JSONResponse:
    from personal_assistant.web.pages import model_status

    settings = await settings_of(request)
    pending: list[dict[str, Any]] = []
    try:
        pending = [
            {"id": str(a.id), "tool": a.tool, "preview": a.preview}
            for a in await services_of(request).approvals.pending()
        ]
    except Exception:  # noqa: BLE001 - the shell must keep working if approvals fail
        pending = []
    return JSONResponse(
        {
            "model": await model_status(request),
            "kill_switch": settings.kill_switch,
            "pending": pending,
            "voice": {"mode": settings.voice.mode},
            "fake": _fake(request),
            "generated_utc": int(time.time()),
        }
    )


@router.get("/ui/tracker")
async def ui_tracker(request: Request) -> JSONResponse:
    from personal_assistant.web.pages import _cards

    if _fake(request):
        return JSONResponse(fixtures.fake_tracker())
    cards = await _cards(request, refresh=request.query_params.get("refresh") == "1")
    return JSONResponse(tracker.build_tracker(cards, int(time.time())))


# --------------------------------------------------------------------------- fake-mode fixtures
# Same paths and shapes as /api/v1 (briefing, routines, search, memory suggestions), served only in `pa serve --fake`.


def _need_fake(request: Request) -> None:
    if not _fake(request):
        raise PageError(404, "Not found", "There is no such page.")


def _fx(request: Request) -> dict[str, Any]:
    _need_fake(request)
    return _fixture_store(request)


@router.get("/ui/fixtures/briefing")
async def fx_briefing(request: Request) -> JSONResponse:
    _need_fake(request)
    return JSONResponse(fixtures.fake_briefing())


@router.post("/ui/fixtures/briefing/generate")
async def fx_briefing_generate(request: Request) -> JSONResponse:
    _need_fake(request)
    return JSONResponse(fixtures.fake_briefing(int(time.time()) + 1800))


@router.get("/ui/fixtures/briefing/settings")
async def fx_briefing_settings(request: Request) -> JSONResponse:
    return JSONResponse(_fx(request)["briefing_settings"])


@router.put("/ui/fixtures/briefing/settings")
async def fx_briefing_settings_put(request: Request) -> JSONResponse:
    store = _fx(request)
    body = await request.json()
    cur = store["briefing_settings"]
    if isinstance(body.get("time"), str) and re.fullmatch(r"\d{1,2}:\d{2}", body["time"]):
        cur["time"] = body["time"]
    for key in ("enabled", "notify"):
        if isinstance(body.get(key), bool):
            cur[key] = body[key]
    return JSONResponse(cur)


@router.get("/ui/fixtures/search")
async def fx_search(request: Request) -> JSONResponse:
    _need_fake(request)
    return JSONResponse(fixtures.fake_search(request.query_params.get("q", "")[:200]))


@router.get("/ui/fixtures/search/status")
async def fx_search_status(request: Request) -> JSONResponse:
    return JSONResponse(_fx(request)["semantic"])


@router.post("/ui/fixtures/search/semantic")
async def fx_search_semantic(request: Request) -> JSONResponse:
    sem = _fx(request)["semantic"]
    sem["enabled"] = bool((await request.json()).get("enabled"))
    return JSONResponse(sem)


@router.post("/ui/fixtures/search/index")
async def fx_search_index(request: Request) -> JSONResponse:
    sem = _fx(request)["semantic"]
    sem["indexed"] = sem["chunks"]
    return JSONResponse({"started": True}, status_code=202)


@router.get("/ui/fixtures/memory/suggestions")
async def fx_suggestions(request: Request) -> JSONResponse:
    return JSONResponse(_fx(request)["suggestions"])


@router.post("/ui/fixtures/memory/suggestions/{sid}/accept")
async def fx_suggestion_accept(request: Request, sid: int) -> JSONResponse:
    store = _fx(request)
    row = next((s for s in store["suggestions"] if s["id"] == sid), None)
    if row is None:
        raise PageError(404, "Not found", "No such suggestion.")
    store["suggestions"].remove(row)
    return JSONResponse(
        {"id": 100 + sid, "text": row["text"], "kind": row["kind"], "origin": "assistant"}, status_code=201
    )


@router.post("/ui/fixtures/memory/suggestions/{sid}/dismiss")
async def fx_suggestion_dismiss(request: Request, sid: int) -> Response:
    store = _fx(request)
    store["suggestions"] = [s for s in store["suggestions"] if s["id"] != sid]
    return Response(status_code=204)


@router.get("/ui/fixtures/routines")
async def fx_routines(request: Request) -> JSONResponse:
    return JSONResponse(_fx(request)["routines"])


@router.post("/ui/fixtures/routines")
async def fx_routines_add(request: Request) -> JSONResponse:
    store = _fx(request)
    store["next_rid"] += 1
    row = _clean_routine(await request.json(), store["next_rid"])
    row.update({"last_run_utc": None, "last_status": None, "run_count": 0})
    store["routines"].append(row)
    return JSONResponse(row, status_code=201)


def _routine(store: dict[str, Any], rid: int) -> dict[str, Any]:
    row = next((r for r in store["routines"] if r["id"] == rid), None)
    if row is None:
        raise PageError(404, "Not found", "There is no such routine.")
    row_: dict[str, Any] = row
    return row_


@router.patch("/ui/fixtures/routines/{rid}")
async def fx_routines_patch(request: Request, rid: int) -> JSONResponse:
    row = _routine(_fx(request), rid)
    body = await request.json()
    merged = _clean_routine({**row, **body}, rid)
    row.update({k: merged[k] for k in ("name", "trigger", "action", "enabled")})
    return JSONResponse(row)


@router.delete("/ui/fixtures/routines/{rid}")
async def fx_routines_delete(request: Request, rid: int) -> Response:
    store = _fx(request)
    store["routines"] = [r for r in store["routines"] if r["id"] != rid]
    return Response(status_code=204)


@router.post("/ui/fixtures/routines/{rid}/run")
async def fx_routines_run(request: Request, rid: int) -> JSONResponse:
    row = _routine(_fx(request), rid)
    row.update({"last_run_utc": int(time.time()), "last_status": "ok", "run_count": row["run_count"] + 1})
    return JSONResponse({"status": "ok", "summary": "Ran (fake data): nothing changed.", **row})


def _clean_routine(body: Any, rid: int) -> dict[str, Any]:
    if not isinstance(body, dict):
        raise PageError(422, "Bad routine", "Send a JSON object.")
    trigger = body.get("trigger") or {}
    action = body.get("action") or {}
    name = str(body.get("name", "")).strip()[:80]
    if not name:
        raise PageError(422, "Bad routine", "A routine needs a name.")
    spec = trigger.get("spec") if isinstance(trigger.get("spec"), dict) else {}
    return {
        "id": rid,
        "name": name,
        "trigger": {"kind": "event" if trigger.get("kind") == "event" else "time", "spec": spec},
        "action": {
            "tool": str(action.get("tool", ""))[:60],
            "args": action.get("args") if isinstance(action.get("args"), dict) else {},
            "notify": bool(action.get("notify", False)),
        },
        "enabled": bool(body.get("enabled", False)),
    }


@router.get("/ui/fixtures/approvals/active")
async def fx_active(request: Request) -> JSONResponse:
    """Fake mode: a pending fake approval becomes an 'active challenge' with a code, expiring 20 s after first seen."""
    store = _fx(request)
    pending = await services_of(request).approvals.pending()
    if not pending:
        store["active"] = None
        return JSONResponse(
            {"action_id": None, "code_visible_on_screen": False, "expires_utc": None, "buttons": False},
            headers={"Cache-Control": "no-store"},
        )
    first = pending[0]
    cur = store.get("active")
    if not cur or cur["action_id"] != str(first.id):
        cur = store["active"] = {"action_id": str(first.id), "expires": time.time() + 20}
    return JSONResponse(
        {
            "action_id": cur["action_id"],
            "code_visible_on_screen": True,
            "code": "amber falcon",
            "expires_utc": int(cur["expires"]),
            "buttons": True,
        },
        headers={"Cache-Control": "no-store"},
    )


@router.get("/ui/fixtures/voice-approvals/settings")
async def fx_va_settings(request: Request) -> JSONResponse:
    from personal_assistant.agent.voice_approval import CONVENIENCE_RISKS

    return JSONResponse({"settings": _fx(request)["voice_approvals"], "convenience_risks": CONVENIENCE_RISKS})


@router.put("/ui/fixtures/voice-approvals/settings")
async def fx_va_settings_put(request: Request) -> JSONResponse:
    from personal_assistant.agent.voice_approval import CONVENIENCE_RISKS

    cur = _fx(request)["voice_approvals"]
    body = await request.json()
    if body.get("mode") in ("standard", "convenience", "yes"):
        cur["mode"] = body["mode"]
    for key in ("enabled", "show_code_on_screen"):
        if isinstance(body.get(key), bool):
            cur[key] = body[key]
    return JSONResponse({"settings": cur, "convenience_risks": CONVENIENCE_RISKS})


# --------------------------------------------------------------------------- tools the routine builder may offer

BLOCKED = {"health", "mental_health", "desktop"}


def _field(name: str, schema: dict[str, Any], required: bool) -> dict[str, Any]:
    kind = schema.get("type")
    if kind is None and "anyOf" in schema:
        kinds = [s.get("type") for s in schema["anyOf"] if s.get("type") != "null"]
        kind = kinds[0] if kinds else None
    out: dict[str, Any] = {
        "name": name,
        "type": kind if kind in ("string", "integer", "number", "boolean") else "string",
        "required": required,
    }
    for key in ("default", "minimum", "maximum", "maxLength", "enum", "description"):
        if key in schema:
            out[key] = schema[key]
    return out


@router.get("/ui/tools")
async def ui_tools(request: Request) -> JSONResponse:
    """Tools a routine may run: model-callable, READ or LOW risk, not health, mental-health or desktop."""
    rt = getattr(request.app.state, "runtime", None)
    if rt is not None:
        reg = rt.assistant.registry
    else:
        from personal_assistant.tools.definitions import build_registry

        reg = build_registry()
    out = []
    for name in reg.names():
        spec = reg.get(name).spec
        if not spec.model_callable or spec.tier.value == "confirm" or spec.data_class.value in BLOCKED:
            continue
        schema = spec.args_model.model_json_schema()
        req = set(schema.get("required", []))
        out.append(
            {
                "name": name,
                "description": spec.description,
                "tier": spec.tier.value,
                "source": spec.source,
                "undo": spec.undo.value if hasattr(spec.undo, "value") else str(spec.undo),
                "fields": [_field(k, v, k in req) for k, v in schema.get("properties", {}).items()],
            }
        )
    return JSONResponse({"tools": out})


# --------------------------------------------------------------------------- pages


@router.get("/briefing", response_class=HTMLResponse)
async def briefing_page(request: Request) -> Response:
    return await render(request, "briefing.html", active="briefing")


@router.get("/console", response_class=HTMLResponse)
async def console_page(request: Request) -> Response:
    from personal_assistant.config import ConfigError, load_llm_config

    try:
        needs_setup = not getattr(request.app.state, "fake", False) and load_llm_config() is None
    except ConfigError:
        needs_setup = True
    return await render(
        request, "console.html", active="console", title="Console", bare_title=True, needs_setup=needs_setup
    )  # bare_title: the app window opens here, so its title is just the assistant's name


@router.get("/routines", response_class=HTMLResponse)
async def routines_page(request: Request) -> Response:
    return await render(request, "routines.html", active="routines")


@router.get("/log", response_class=HTMLResponse)
async def log_page(request: Request) -> Response:
    return await render(request, "log.html", active="log")


@router.get("/search", response_class=HTMLResponse)
async def search_page(request: Request) -> Response:
    return await render(request, "search.html", active="search", q=request.query_params.get("q", "")[:200])


@router.get("/onboarding", response_class=HTMLResponse)
async def onboarding_page(request: Request) -> Response:
    return await render(request, "onboarding.html", active="onboarding", title="Set up")


@router.get("/ui/doctor")
async def ui_doctor(request: Request) -> JSONResponse:
    from personal_assistant.web.pages import doctor_results

    return JSONResponse({"results": await doctor_results(request)})


# --------------------------------------------------------------------------- manifest (localhost only)


@router.get("/manifest.webmanifest")
async def manifest() -> Response:
    body = (
        '{"name":'
        + json.dumps(assistant_name())
        + ',"short_name":'
        + json.dumps(assistant_name())
        + ',"start_url":"/","scope":"/","display":"standalone",'
        '"background_color":"#05080f","theme_color":"#3b6ea5",'
        '"icons":[{"src":"/static/icons/jarvis-mark.svg","sizes":"any","type":"image/svg+xml","purpose":"any"},'
        '{"src":"/static/icons/jarvis-mark-256.png","sizes":"256x256","type":"image/png"},'
        '{"src":"/static/icons/jarvis-mark-512.png","sizes":"512x512","type":"image/png"}]}'
    )
    return Response(body, media_type="application/manifest+json")


@router.get("/favicon.ico")
async def favicon() -> Response:
    from personal_assistant.web.render import HERE

    return Response((HERE / "static/icons/jarvis-mark.svg").read_bytes(), media_type="image/svg+xml")


# ---------------------------------------------------------------------------------------------- overview `voice` field
VOICE_KEYS = ("state", "since", "muted", "mode", "headphones")
_VOICE_WORD = re.compile(r"^[a-z][a-z0-9_ -]{0,29}$")


async def voice_field(state: Any) -> dict[str, Any] | None:
    """The console overview's `voice` object from the provider at `app.state.voice_status` (sync or async callable, or a
    plain dict), or None when there is no provider, it fails, or it gives no valid `state`. Schema: state: short lower-case word; since: epoch seconds; muted: bool; mode: short word; headphones: bool.
    Anything else (a transcript, an error text) is dropped, never passed on."""
    import inspect

    prov = getattr(state, "voice_status", None)
    if prov is None:
        return None
    try:
        raw = prov() if callable(prov) else prov
        if inspect.isawaitable(raw):
            raw = await raw
    except Exception:  # noqa: BLE001 - a broken voice provider must not break the overview (and its text never shows)
        return None
    if not isinstance(raw, dict):
        return None
    out: dict[str, Any] = {}
    for k in ("state", "mode"):
        v = raw.get(k)
        if isinstance(v, str) and _VOICE_WORD.match(v.strip().lower()[:30]):
            out[k] = v.strip().lower()[:30]
    since = raw.get("since")
    if isinstance(since, int | float) and not isinstance(since, bool) and 0 <= since < 2**34:
        out["since"] = int(since)
    for k in ("muted", "headphones"):
        if isinstance(raw.get(k), bool):
            out[k] = raw[k]
    if "state" not in out:
        return None
    return {k: out[k] for k in VOICE_KEYS if k in out}
