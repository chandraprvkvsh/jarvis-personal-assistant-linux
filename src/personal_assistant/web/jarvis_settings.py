"""`/console/settings`: everything the user needs without a terminal.

Panels: first-run checklist, model (host, model, key; connection test), web search (one switch + SearXNG address +
test), voice (mode, wake phrase, voice name + test-speak, Vocalinux coexistence), start at login, services, reminders.

Security: every page POST goes through `SecureRoute` (allowed Origin + CSRF form field) and the session middleware;
the JSON reminder routes use `api_guard` (session, Origin, X-CSRF-Token header). The API key is never echoed, logged or
put in a URL: the page only says whether one is set. A blank key field keeps the stored key ONLY for the same host
(a key is never sent to a different host). Saving a model never grants or carries consent: host-bound advice consent
stays on /settings/advice. Every change is written where the CLI writes it (llm.env under XDG_CONFIG_HOME, the
settings table, appshell's autostart writer), so the window and `pa ...` always agree.
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import re
import threading
import wave
from collections.abc import Awaitable, Callable
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from personal_assistant import config, llm_host
from personal_assistant.adapters import web_search
from personal_assistant.llm_url import LLMURLRefused, check_llm_endpoint
from personal_assistant.security.auth import api_guard
from personal_assistant.web.render import render, services_of
from personal_assistant.web.security import PageError, SecureRoute

log = logging.getLogger(__name__)
router = APIRouter(route_class=SecureRoute)
api_router = APIRouter(prefix="/api/v1/console", dependencies=[Depends(api_guard)])

PAGE = "/console/settings"
SAMPLE_SENTENCE = "Hello, I'm Jarvis. This is how I sound."
CLEAR_TEXT = (
    "This address uses plain http on your network: your prompts, replies and the key cross it in clear text. "
    "Tick the box to accept that, or use https."
)
CONSENT_NOTE = (
    "Advice consent is tied to the model host. It does not carry over to a new host: after you restart Jarvis "
    "with the new host, review it on the Advice settings page."
)
_SAMPLE_LOCK = threading.Lock()


# ------------------------------------------------------------------------------------------------------ helpers
def _conn(request: Request) -> Any:
    rt = getattr(request.app.state, "runtime", None)
    if rt is None:
        raise PageError(
            503, "Not available", "This setting needs the real assistant; it is off in demo mode."
        )
    return rt.conn


def _conn_or_none(request: Request) -> Any:
    rt = getattr(request.app.state, "runtime", None)
    return getattr(rt, "conn", None)


def _probe(request: Request) -> Any:
    p = getattr(request.app.state, "model_probe", None)
    if p is None:
        from personal_assistant.model_setup import HttpProbe

        p = HttpProbe(timeout=30.0)
    return p


def _stored_llm() -> dict[str, str]:
    from personal_assistant import model_setup as files

    try:
        return config.read_env_file(files.llm_env_path())
    except (FileNotFoundError, config.ConfigError):
        return {}


def _host(url: str) -> str | None:
    hid = llm_host.host_id_for(url) if url else None
    return hid[0] if hid else None


async def _form(request: Request) -> dict[str, str]:
    raw = await request.form()
    return {k: v for k, v in raw.items() if isinstance(v, str)}


def _done(anchor: str) -> Response:
    return RedirectResponse(f"{PAGE}?m=saved#{anchor}", status_code=303)


def _voice_state(conn: Any) -> dict[str, Any]:
    from personal_assistant.memory.store import SettingsStore
    from personal_assistant.voice.native import config_cli as cc
    from personal_assistant.voice.speak.voices import FEMALE_VOICES

    native = cc.load_native(conn)
    v = SettingsStore(conn).get_sync().voice
    choice = "muted" if native.get("enabled") is False else ("wake" if v.mode == "handsfree" else "ptt")
    installed = cc.installed_kokoro_voices(cc.default_voices_file())
    names = [n for n in FEMALE_VOICES if installed is None or n in installed]
    always_open = cc.load_coexist(conn).get("always_open") or []
    return {
        "choice": choice,
        "wake_phrase": v.wake_phrase or "",
        "voice": v.voice,
        "voices": names,
        "voices_installed": installed is not None,
        "vocalinux_open": "vocalinux" in always_open,
    }


def _autostart_state() -> dict[str, Any]:
    from personal_assistant.appshell import desktop, service_mode

    if service_mode.installed():  # the one login start is jarvis.service
        on = service_mode.enabled()
        return {
            "on": on,
            "path": str(service_mode.unit_path()),
            "text": "",
            "service": service_mode.UNIT_NAME,
        }
    p = desktop.autostart_path()
    try:
        text = p.read_text(encoding="utf-8") if p.is_file() and not p.is_symlink() else ""
    except OSError:
        text = ""
    return {"on": bool(text), "path": str(p), "text": text, "service": ""}


def default_search_url() -> str:
    """Where a blank search address points: Jarvis's own SearXNG port from ports.py (the hint said 8888, which is Project Wellbeing's container)."""
    from personal_assistant import ports

    return f"http://{ports.HOST}:{ports.port('searxng')}"


async def _page(request: Request, status: int = 200, **extra: Any) -> HTMLResponse:
    stored = _stored_llm()
    url = stored.get("LLM_BASE_URL", "")
    running = llm_host.current()
    s = await services_of(request).settings.get()
    conn = _conn_or_none(request)
    voice = _voice_state(conn) if conn is not None else None
    model_set = bool(url and stored.get("LLM_MODEL"))
    web_pol = s.sources.get("web")
    web_on = bool(
        web_pol and web_pol.enabled
    )  # the `web` source policy is what the agent reads (also `pa sources web`)
    steps = [
        ("Model", "model-h", model_set),
        ("Web search (optional)", "web-h", web_on),
        ("Voice", "voice-h", bool(voice and voice["choice"] != "muted")),
        ("Start at login (optional)", "login-h", _autostart_state()["on"]),
    ]
    ctx: dict[str, Any] = {
        "active": "console",
        "title": "Jarvis settings",
        "crumbs": [("Console", "/console"), ("Jarvis settings", None)],
        "model": {
            "url": url,
            "model": stored.get("LLM_MODEL", ""),
            "key_set": bool(stored.get("LLM_API_KEY")),
            "host_changed": bool(url and running and _host(url) != running),
        },
        "consent_note": CONSENT_NOTE,
        "web": {"enabled": web_on, "url": s.web_search_url, "default_url": default_search_url()},
        "wake_default": default_wake_phrase(),
        "voice": voice,
        "login": _autostart_state(),
        "first_run": not model_set,
        "steps": steps,
        "form": {},
    }
    ctx.update(extra)
    return await render(request, "jarvis_settings.html", status, **ctx)


# ------------------------------------------------------------------------------------------------------ the page
@router.get(PAGE, response_class=HTMLResponse)
async def settings_page(request: Request) -> Response:
    return await _page(request)


def _model_form(form: dict[str, str]) -> tuple[str, str, str, str]:
    """(url, model, key, class) after the URL policy; raises ValueError with a message that never holds the URL/key."""
    url = form.get("url", "").strip()
    model = form.get("model", "").strip()
    key = form.get("key", "")
    if any(c in v for v in (url, model, key) for c in "\r\n\x00") or len(model) > 200 or len(key) > 4096:
        raise ValueError("A field contains a line break or is too long.")
    try:
        cls = check_llm_endpoint(url)
    except LLMURLRefused as e:
        raise ValueError(f"That address is not allowed: {e}.") from None
    if cls == "lan" and form.get("lan_ok") != "on":
        raise ValueError(CLEAR_TEXT)
    return url, model, key.strip(), cls


def _key_for(url: str, typed: str) -> str:
    """The typed key, else the stored key only when the stored host is the same host (never sent elsewhere)."""
    if typed:
        return typed
    stored = _stored_llm()
    old = stored.get("LLM_BASE_URL", "")
    if old and _host(old) == _host(url):
        return stored.get("LLM_API_KEY", "")
    return ""


@router.post(f"{PAGE}/model")
async def save_model(request: Request) -> Response:
    conn = _conn(request)  # demo mode (`pa serve --fake`) never writes the real llm.env
    form = await _form(request)
    try:
        url, model, typed, cls = _model_form(form)
    except ValueError as e:
        return await _page(
            request, 422, error=str(e), error_field="model", form={"url": "", "model": form.get("model", "")}
        )
    key = _key_for(url, typed)
    if not model:
        try:
            listed = await asyncio.to_thread(_probe(request).list_models, url, key)
        except Exception:  # noqa: BLE001 - the server said nothing usable: ask for the name
            listed = []
        if not listed:
            return await _page(
                request,
                422,
                error="The server did not list a model. Type the model name.",
                error_field="model",
            )
        model = str(listed[0])[:200]
    from personal_assistant import model_setup as files

    try:
        await asyncio.to_thread(files.write_llm_env, url, key, model)
    except files.FileError as e:
        return await _page(request, 422, error=str(e), error_field="model")
    if conn is not None:
        from personal_assistant.data.db import audit

        audit(
            conn,
            "user",
            "settings.model_changed",
            outcome="ok",
            detail={"host_class": cls, "key_set": bool(key)},
        )
    return _done("model-h")


@router.post(f"{PAGE}/model/test")
async def test_model(request: Request) -> Response:
    form = await _form(request)
    try:
        url, model, typed, _cls = _model_form(form)  # a ping carries the key too: same clear-text rule
    except ValueError as e:
        return await _page(request, 422, error=str(e), error_field="model")
    key = _key_for(url, typed)
    try:
        res = await asyncio.to_thread(_probe(request).ping, url, key, model or "test")
        msg = ("Connected: " if res.ok else "Not connected: ") + str(res.detail)[:200]
    except Exception:  # noqa: BLE001 - never show internals (they could hold the URL)
        msg = "Not connected: the model server did not answer."
    return await _page(request, 200, model_test=msg, form={"url": url, "model": model})


# ------------------------------------------------------------------------------------------------- web search
@router.post(f"{PAGE}/web")
async def save_web(request: Request) -> Response:
    form = await _form(request)
    url = form.get("searxng_url", "").strip()
    if url:
        try:
            url = web_search.checked_url(url)
        except ValueError as e:
            return await _page(request, 422, error=str(e), error_field="web")
    svc = services_of(request).settings
    s = await svc.get()
    web_search.apply_switch(s, form.get("enabled") == "on")
    s.web_search_url = url
    await svc.put(s)
    return _done("web-h")


@router.post(f"{PAGE}/web/test")
async def test_web(request: Request) -> Response:
    form = await _form(request)
    url = form.get("searxng_url", "").strip()
    saved = (await services_of(request).settings.get()).web_search_url
    try:
        client = web_search.SearxClient(
            base_url=web_search.checked_url(url) if url else None,
            transport=getattr(request.app.state, "web_transport", None),
            url_provider=lambda: saved or None,  # blank field: test the SAVED address, the one searches use
        )
        rows = await client.search("jarvis connection test", limit=1)
        msg = f"Search answered ({len(rows)} result{'s' if len(rows) != 1 else ''})."
    except ValueError as e:
        return await _page(request, 422, error=str(e), error_field="web")
    except Exception:  # noqa: BLE001
        msg = "Search did not answer at that address."
    return await _page(request, 200, web_test=msg)


# ------------------------------------------------------------------------------------------------------- voice
_PHRASE = re.compile(
    r"^(?:jarvis|[a-z]+(?: [a-z]+){1,3})$"
)  # the one name allowed alone: wake.SINGLE_WAKE_WORDS


def default_wake_phrase() -> str:
    """The phrase an empty box stands for (and shows as its placeholder): "hey <assistant name>", else "hey jarvis"."""
    from personal_assistant.config import DEFAULT_ASSISTANT_NAME, assistant_name

    phrase = " ".join(f"hey {assistant_name()}".lower().split())
    return phrase if _PHRASE.match(phrase) else f"hey {DEFAULT_ASSISTANT_NAME.lower()}"


@router.post(f"{PAGE}/voice")
async def save_voice(request: Request) -> Response:
    from personal_assistant.voice.native import config_cli as cc

    conn = _conn(request)
    form = await _form(request)
    choice = form.get("choice", "")
    if choice not in ("wake", "ptt", "muted"):
        return await _page(
            request, 422, error="Choose Wake phrase, Push-to-talk or Muted.", error_field="voice"
        )
    phrase = " ".join(form.get("wake_phrase", "").lower().split())
    if phrase and not _PHRASE.match(phrase):
        return await _page(
            request,
            422,
            error="The wake phrase must be two to four plain words, or just jarvis.",
            error_field="voice",
        )
    if choice == "wake" and not phrase and not _voice_state(conn)["wake_phrase"]:
        phrase = default_wake_phrase()  # the empty box shows this phrase as its placeholder
    name = form.get("voice", "").strip()
    results = []
    if phrase:
        results.append(cc.set_value(conn, "wake-phrase", phrase))
    if name and name != _voice_state(conn)["voice"]:
        results.append(cc.set_value(conn, "voice", name))
    if choice == "muted":
        results.append(cc.set_enabled(conn, False))
    else:
        results.append(cc.set_enabled(conn, True))
        results.append(cc.set_value(conn, "mode", "hands-free" if choice == "wake" else "push-to-talk"))
    want_open = form.get("vocalinux_open") == "on"
    current = list(cc.load_coexist(conn).get("always_open") or [])
    if want_open != ("vocalinux" in current):
        names = sorted({*current, "vocalinux"}) if want_open else [n for n in current if n != "vocalinux"]
        results.append(cc.set_always_open(conn, names))
    bad = [r.message for r in results if not r.ok]
    if bad:
        return await _page(request, 422, error=bad[0][:300], error_field="voice")
    reload = getattr(request.app.state, "voice_reload", None)
    try:
        if reload is not None:
            reload()
        else:
            from personal_assistant.appshell import voicemode

            await asyncio.to_thread(voicemode._request, "reload")
    except Exception:  # noqa: BLE001 - the daemon is optional: the change applies at its next start
        log.debug("voice daemon reload failed", exc_info=True)
    return _done("voice-h")


def _wav(samples: Any, rate: int = 24000) -> bytes:
    import numpy as np

    pcm = (np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0) * 32767).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def _default_sampler(voice: str) -> bytes:
    from personal_assistant.voice import models as mm
    from personal_assistant.voice.tts import KokoroTTS

    spec = mm.load_manifest()["kokoro-int8"]
    d = mm.model_dir(spec)
    tts = KokoroTTS(d / "kokoro-v1.0.int8.onnx", d / "voices-v1.0.bin", threads=2)
    return _wav(tts.synthesize(SAMPLE_SENTENCE, voice=voice))


class SampleBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    voice: str = Field(min_length=2, max_length=32)


@api_router.post("/voice/sample")
async def voice_sample(body: SampleBody, request: Request) -> Response:
    """A fixed sentence in the chosen voice, as WAV for the window to play (nothing reaches the daemon or the model)."""
    from personal_assistant.voice.speak.voices import FEMALE_VOICES

    if body.voice not in FEMALE_VOICES:
        raise HTTPException(422, "unknown voice")
    sampler = getattr(request.app.state, "voice_sampler", None) or _default_sampler
    if not _SAMPLE_LOCK.acquire(blocking=False):
        raise HTTPException(429, "A sample is already playing.")
    try:
        data = await asyncio.to_thread(sampler, body.voice)
    except Exception:  # noqa: BLE001
        log.debug("voice sample failed", exc_info=True)
        raise HTTPException(
            409, "The voice models are not installed (pa models fetch kokoro-int8)."
        ) from None
    finally:
        _SAMPLE_LOCK.release()
    return Response(data, media_type="audio/wav", headers={"Cache-Control": "no-store"})


# ----------------------------------------------------------------------------------------------- start at login
@router.post(f"{PAGE}/autostart")
async def save_autostart(request: Request) -> Response:
    from personal_assistant.appshell import desktop

    _conn(request)  # demo mode never writes a login entry
    form = await _form(request)
    state = form.get("state", "")
    if state not in ("on", "off"):
        return await _page(request, 422, error="Choose on or off.", error_field="login")
    errors: list[str] = []
    rc = await asyncio.to_thread(desktop.autostart, state == "on", lambda _s: None, errors.append)
    if rc != 0:
        msg = (errors[0] if errors else "Could not change start at login.").removeprefix("error: ")
        return await _page(
            request, 422, error=f"Start at login was not changed: {msg[:300]}", error_field="login"
        )
    return _done("login-h")


# ---------------------------------------------------------------------------------------------------- reminders
def _momentum(request: Request) -> Any:
    m = getattr(request.app.state, "jarvis_momentum", None)
    if m is not None:
        return m
    rt = getattr(request.app.state, "runtime", None)
    m = getattr(getattr(rt, "env", None), "momentum", None)
    if m is None:
        raise HTTPException(503, "The Planner is not connected.")
    return m


_FIELDS = ("id", "title", "due_utc", "due_local", "status")


@api_router.get("/reminders")
async def reminders(request: Request) -> JSONResponse:
    from personal_assistant.adapters.base import SourceUnavailable

    try:
        rows = await _momentum(request).reminders()
    except (SourceUnavailable, HTTPException):
        return JSONResponse(
            {"reminders": [], "reason": "The Planner is not running, so reminders cannot be shown."}
        )
    out = [{k: r[k] for k in _FIELDS if k in r} for r in rows[:50] if isinstance(r, dict)]
    return JSONResponse({"reminders": out, "reason": ""})


class SnoozeBody(BaseModel):
    model_config = ConfigDict(extra="forbid")
    option: str = Field(default="10m", pattern=r"^(10m|1h|evening|tomorrow)$")


async def _write(request: Request, call: Callable[[], Awaitable[Any]]) -> JSONResponse:
    from personal_assistant.adapters.base import SourceUnavailable

    if (await services_of(request).settings.get()).kill_switch:
        raise HTTPException(409, "The kill switch is on: nothing is changed.")
    try:
        res = await call()
    except SourceUnavailable:
        raise HTTPException(502, "The Planner did not accept that. Nothing was changed.") from None
    return JSONResponse({"ok": True, "already": bool(isinstance(res, dict) and res.get("already"))})


@api_router.post("/reminders/{instance_id}/snooze")
async def reminder_snooze(instance_id: int, request: Request) -> JSONResponse:
    try:
        raw = await request.json() if (await request.body()).strip() else {}
        body = SnoozeBody.model_validate(raw if isinstance(raw, dict) else {"option": None})
    except ValueError:
        raise HTTPException(422, "option is 10m, 1h, evening or tomorrow") from None
    if instance_id <= 0:
        raise HTTPException(422, "bad id")
    m = _momentum(request)
    return await _write(request, lambda: m.snooze(instance_id, body.option))


@api_router.post("/reminders/{instance_id}/done")
async def reminder_done(instance_id: int, request: Request) -> JSONResponse:
    if instance_id <= 0:
        raise HTTPException(422, "bad id")
    m = _momentum(request)
    return await _write(request, lambda: m.ack(instance_id))


# ------------------------------------------------------------------------------------------------ window memory
@api_router.post("/window")
async def remember_window(request: Request) -> JSONResponse:
    """The app window reports its size and position (four whole numbers); `pa app` opens the next window
    there (appshell/windowmem.py). Anything else in the body is ignored; an out-of-range report is refused."""
    from personal_assistant.appshell import desktop, windowmem

    raw = await request.body()
    if len(raw) > 512:
        raise HTTPException(413, "too large")
    try:
        body = json.loads(raw) if raw.strip() else None
    except ValueError:
        raise HTTPException(422, "not JSON") from None
    try:
        kept = windowmem.save(body)
    except (OSError, desktop.DesktopError):
        raise HTTPException(500, "the window place could not be kept") from None
    if kept is None:
        raise HTTPException(422, "not a window size")
    return JSONResponse({"ok": True, **kept})
