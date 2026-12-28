"""FastAPI app factory.

Binds only 127.0.0.1 (port 8780 unless PA_PORT / config.toml says otherwise, 1024-65535). Mounts web.pages.router, voice.ws.router and the api routers.
"""

from __future__ import annotations

import asyncio
import contextlib
import secrets
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, Response
from starlette.middleware.trustedhost import TrustedHostMiddleware

from personal_assistant import __version__, llm_host, ports
from personal_assistant.adapters.base import source_cfgs
from personal_assistant.agent.doctor import run_doctor
from personal_assistant.agent.services import Runtime, build_runtime
from personal_assistant.api.routes import router as api_router
from personal_assistant.api.voice_mode import router as voice_mode_router
from personal_assistant.api.web_search import router as web_search_router
from personal_assistant.api.ws_chat import router as ws_chat_router
from personal_assistant.console.api import router as console_router
from personal_assistant.console.quick_api import router as quick_router
from personal_assistant.console.reminders_api import router as reminders_router
from personal_assistant.contracts.fakes import fake_services
from personal_assistant.contracts.services import Services
from personal_assistant.plugins.api import router as plugins_router
from personal_assistant.rituals import bind_runtime as bind_rituals
from personal_assistant.rituals.api import router as rituals_router
from personal_assistant.security.auth import AuthMiddleware, SessionStore, auth_redirect
from personal_assistant.services.api import router as services_router
from personal_assistant.tools.base import ToolEnv
from personal_assistant.voice.ws import router as voice_ws_router
from personal_assistant.web.advice import api_router as advice_api_router
from personal_assistant.web.advice import router as advice_page_router
from personal_assistant.web.jarvis_settings import api_router as jarvis_settings_api_router
from personal_assistant.web.jarvis_settings import router as jarvis_settings_router
from personal_assistant.web.pages import router as pages_router

HOST = "127.0.0.1"
PORT = ports.ASSISTANT_DEFAULT_PORT  # the default; the live value is ports.assistant_port()

_SHELL = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>personal-assistant</title></head>
<body><main><h1>personal-assistant</h1>
<p>Assistant shell (scaffold, version {version}). Mode: {mode}.</p></main></body></html>
"""

BOOT_ID = secrets.token_hex(8)  # one per process; shown by /api/v1/health (see there)


def model_status(rt: Runtime) -> dict[str, object]:
    from urllib.parse import urlsplit

    llm = rt.assistant.llm
    if llm is None:
        return {"host": None, "model": None, "remote": False, "ok": None, "last_delay_s": None}
    host = urlsplit(llm.cfg.base_url).hostname or ""
    return {
        "host": host,
        "model": llm.cfg.model,
        "remote": host not in {"127.0.0.1", "localhost", "::1"},
        "ok": llm.last_ok,
        "last_delay_s": llm.last_delay_s,
    }


def checkpoint_wal(conn: object) -> None:
    """Fold the write-ahead log into the .db file, so copying only the .db file is complete (D-X4). Never raises."""
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")  # type: ignore[attr-defined]
    except Exception:  # noqa: S110 - best effort at exit
        pass


def install_shutdown_checkpoint(conn: object) -> None:
    """Checkpoint the WAL at normal exit and on SIGTERM (then the previous handler, or the default action, runs)."""
    import atexit
    import os
    import signal

    atexit.register(checkpoint_wal, conn)
    prev = signal.getsignal(signal.SIGTERM)

    def handler(signum: int, frame: object) -> None:
        checkpoint_wal(conn)
        if callable(prev):
            prev(signum, frame)  # type: ignore[arg-type]
        else:
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            os.kill(os.getpid(), signal.SIGTERM)

    try:
        signal.signal(signal.SIGTERM, handler)
    except ValueError:  # not the main thread (tests): the atexit hook still applies
        pass


class BindError(ValueError):
    """Raised when a non-loopback bind address is requested."""


def check_bind(host: str) -> str:
    """Only 127.0.0.1 is allowed. 0.0.0.0, :: and everything else are refused."""
    if host != HOST:
        raise BindError(f"refusing to bind {host!r}: only {HOST} is allowed")
    return host


def _daybook_adapter(cfgs: dict[str, Any]) -> Any:
    """The daybook adapter when the life logger is installed (its command) or its token exists; else None, and the
    assistant keeps the old single-entry LOG path."""
    import shutil

    from personal_assistant.adapters.breaker import guard
    from personal_assistant.adapters.daybook import DaybookAdapter

    cfg = cfgs.get("daybook")
    if cfg is None:
        return None
    tok = cfg.write_token_file
    if shutil.which("daybook") is None and not (tok is not None and tok.is_file()):
        return None
    return guard(DaybookAdapter(cfg), "daybook")


def build_real_runtime() -> Runtime:
    from personal_assistant.adapters.balance import BalanceAdapter
    from personal_assistant.adapters.breaker import guard
    from personal_assistant.adapters.business_hub import BusinessHubAdapter, BusinessHubScreen
    from personal_assistant.adapters.focus_shield import FocusShieldAdapter
    from personal_assistant.adapters.jarvis import JarvisAdapter
    from personal_assistant.adapters.momentum import MomentumAdapter
    from personal_assistant.adapters.vitalis import VitalisAdapter
    from personal_assistant.adapters.wellbeing import WellbeingAdapter

    cfgs = source_cfgs()
    guarded = {
        "momentum": guard(MomentumAdapter(cfgs["momentum"]), "momentum"),
        "vitalis": guard(VitalisAdapter(cfgs["vitalis"]), "vitalis"),
        "business_hub": guard(BusinessHubAdapter(cfgs["business_hub"]), "business_hub"),
        "focus_shield": guard(FocusShieldAdapter(cfgs["focus_shield"]), "focus_shield"),
        "wellbeing": guard(WellbeingAdapter(cfgs["wellbeing"]), "wellbeing"),
    }
    env = ToolEnv(
        **guarded,
        business_hub_screen=BusinessHubScreen(cfgs["business_hub"]),
        jarvis=JarvisAdapter(),
        breakers={k: v.breaker for k, v in guarded.items()},
        # snapshot never raises, so it needs no breaker; gym logged in the Work app counts as exercise
        balance=BalanceAdapter(cfgs["momentum"], focus=guarded["focus_shield"]),
        daybook=_daybook_adapter(cfgs),  # None unless the daybook app is installed or configured
    )
    from personal_assistant.notify import make_notifier

    rt = build_runtime(env=env, notifier=make_notifier())
    bind_rituals(rt)  # serve, briefing and the digest preview share one rituals service
    return rt


def create_app(
    services: Services | None = None,
    *,
    fake: bool = False,
    runtime: Runtime | None = None,
    auth: bool | None = None,
    scheduler: bool = False,
) -> FastAPI:
    if services is None:
        if fake:
            services = fake_services()
        else:
            runtime = runtime or build_real_runtime()
            services = runtime.services

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        stop = asyncio.Event()
        task = None
        rtask = None
        atask = None
        ptask = None
        vtask = None
        if scheduler and runtime is not None and runtime.assistant.llm is not None:
            from personal_assistant.agent import llm as llm_mod

            # one tiny background request so the first real turn does not pay the model's cold start; never blocks
            warm = llm_mod.schedule_warmup(runtime.assistant.llm)
            if warm is not None:
                llm_mod.schedule_priming(runtime.assistant, warm)
        if scheduler and not fake:
            from personal_assistant.voice.runtime import runtime_for

            vrt = runtime_for(_app.state)
            if getattr(vrt, "vram", None) is not None:
                vtask = asyncio.create_task(vrt.vram_watch(stop))
        if scheduler and runtime is not None:
            from personal_assistant.data import retention

            ptask = asyncio.create_task(retention.run(stop, runtime.conn))
        announcer = getattr(_app.state, "announcer", None)
        if scheduler and announcer is not None:
            # proactive speech: the tick itself does nothing while the kill switch is on or the announcer is off
            atask = asyncio.create_task(announcer.run(stop))
        if scheduler and runtime is not None and runtime.briefing is not None:
            task = asyncio.create_task(runtime.briefing.run(stop))  # morning briefing at the configured time
            if runtime.routines is not None:
                rtask = asyncio.create_task(runtime.routines.run(stop))
        try:
            yield
        finally:
            stop.set()
            for t in (task, rtask, atask, ptask, vtask):
                if t is not None:
                    t.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await t
            if runtime is not None:
                checkpoint_wal(runtime.conn)  # clean shutdown: a copy of the .db file alone is complete

    app = FastAPI(
        title="personal-assistant", version=__version__, docs_url=None, redoc_url=None, lifespan=lifespan
    )
    sessions = SessionStore()
    if auth is None:
        auth = not fake
    if auth:
        app.add_middleware(AuthMiddleware, sessions=sessions)
        app.state.sessions = sessions
        app.state.validate_session = sessions.validate
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"]
    )  # outermost: Host first
    app.state.services = services
    app.state.runtime = runtime
    if runtime is not None and runtime.assistant.llm is not None:
        llm_host.set_from_url(
            runtime.assistant.llm.cfg.base_url
        )  # host-bound consent follows the model in use
    app.state.fake = fake
    if runtime is not None:
        # ONE rituals service for the digest, the API, the planner tools and the advice pack (D-E5-6)
        app.state.rituals = bind_rituals(runtime)
        from personal_assistant.tools.plugins import shared_host

        app.state.plugin_host = shared_host()  # the same host the plug-in tools and advice sources use
        app.state.plugin_catalog = app.state.plugin_host.catalog
        app.state.model_status = lambda: model_status(runtime)
        app.state.doctor_results = lambda: run_doctor(llm=False, sources=True)
    if not fake:
        from personal_assistant.voice.native.status_file import register as register_voice_status

        register_voice_status(app)  # the overview's `voice` field, read from the voice daemon's status file
    app.include_router(pages_router)  # C
    app.include_router(voice_ws_router)  # B
    app.include_router(ws_chat_router)  # A
    app.include_router(api_router)  # A
    app.include_router(console_router)  # Jarvis Console: /api/v1/console
    app.include_router(voice_mode_router)  # header voice toggle: /api/v1/voice/mode
    app.include_router(services_router)  # Jarvis background services: /api/v1/services
    app.include_router(advice_page_router)  # Advice mode setup page (owner only)
    app.include_router(jarvis_settings_router)  # /console/settings: the no-terminal settings page
    app.include_router(jarvis_settings_api_router)  # its JSON parts: reminders, voice sample
    app.include_router(advice_api_router)  # GET /api/v1/advice/status (read-only)
    app.include_router(quick_router)  # quick actions
    from personal_assistant.console.daybook_api import router as daybook_router

    app.include_router(daybook_router)  # /api/v1/console/daybook (entries, heatmap, undo)
    app.include_router(reminders_router)  # fired reminders, Done / Snooze
    app.include_router(rituals_router)  # rituals and relationship support: /api/v1/rituals
    app.include_router(plugins_router)  # GET-only /api/v1/plugins
    app.include_router(web_search_router)  # /api/v1/settings/web_search
    if runtime is not None and not fake:  # proactive announcements (never in fake mode)
        from personal_assistant.announce import install as install_announcer

        install_announcer(app, runtime)
        from personal_assistant.agent.voice_approval import install as install_approvals

        install_approvals(app, runtime)  # spoken and physical approvals (builder P)

    mode = "fake" if fake else "real"

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def shell() -> str:  # fallback; C's pages.router "/" wins because it is included first
        return _SHELL.format(version=__version__, mode=mode)

    @app.get("/auth", include_in_schema=False)
    async def auth_route(request: Request, t: str = "", k: str = "", next: str = "/") -> Response:  # noqa: A002
        return auth_redirect(
            sessions, t, k, request.headers.get("sec-fetch-site"), next, origin=request.headers.get("origin")
        )

    @app.get("/api/v1/health", include_in_schema=False)
    async def health() -> dict[str, object]:
        # `boot`: a random id of this process, nothing else. `pa app` compares it to tell "the assistant was
        # restarted under an open window" (its sign-ins are in memory and gone) from "still the same one".
        return {"ok": True, "fake": fake, "version": __version__, "boot": BOOT_ID}

    return app


def serve(*, fake: bool = False, host: str = HOST, port: int | None = None) -> None:
    check_bind(host)
    configured = (
        ports.assistant_port()
    )  # PA_PORT / config.toml / 8780; the origin allow-lists use the same value
    if port is None:
        port = configured
    if port != configured:
        raise BindError(
            f"port must be the configured one ({configured}); set PA_PORT or [ports] assistant in config.toml"
        )
    import uvicorn

    from personal_assistant.security.fsperms import tighten_all

    tighten_all()  # dirs 0700, database and side files 0600 (nothing is created here)
    app = create_app(fake=fake, scheduler=not fake)
    rt = getattr(app.state, "runtime", None)
    if rt is not None:
        install_shutdown_checkpoint(
            rt.conn
        )  # before uvicorn: it restores this handler after its graceful stop
    from personal_assistant.api.ws_chat import WS_MAX_FRAME
    from personal_assistant.security.logredact import uvicorn_log_config

    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="info",
        log_config=uvicorn_log_config(),  # access log without login tokens
        ws_max_size=WS_MAX_FRAME,  # an oversize websocket frame is refused before it is read into memory
    )
