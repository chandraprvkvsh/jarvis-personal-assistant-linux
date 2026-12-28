"""Security for the HTML pages: CSP and headers on every page, Origin and CSRF checks on every non-GET.

adapted from the sibling apps' web/security.py. The session cookie, Host allow-list and WebSocket checks
belong to
`personal_assistant.security.auth` (owner A); this module covers what the page routes themselves must enforce.
"""

from __future__ import annotations

import hmac
import logging
import secrets
from collections.abc import Callable, Coroutine
from typing import Any

from fastapi import HTTPException, Request, Response
from fastapi.routing import APIRoute

from personal_assistant import ports as _ports

log = logging.getLogger("personal_assistant.web")

COOKIE = "pa_csrf"
FORM_FIELD = "csrf_token"
HEADER = "x-csrf-token"
SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
PORT = _ports.ASSISTANT_DEFAULT_PORT  # default only; ORIGINS follows PA_PORT / config.toml at call time
ORIGINS = _ports.ASSISTANT_ORIGINS
CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; "
    "media-src 'self' blob:; worker-src 'self'; object-src 'none'; base-uri 'none'; form-action 'self'; "
    "frame-ancestors 'none'"
)


class PageError(Exception):
    """A problem to show as a friendly page. The message is safe to show."""

    def __init__(self, status: int, title: str, message: str) -> None:
        super().__init__(message)
        self.status, self.title, self.message = status, title, message


def csrf_token(request: Request) -> str:
    """The session's CSRF token: the cookie if present, otherwise a new one (set on the response)."""
    existing = request.cookies.get(COOKIE)
    if existing:
        return existing
    state = request.scope.setdefault("state", {})
    if "csrf_new" not in state:
        state["csrf_new"] = secrets.token_urlsafe(32)
    return str(state["csrf_new"])


async def check_unsafe(request: Request) -> None:
    """Origin must be ours; the form field or X-CSRF-Token must equal the SameSite=Strict cookie."""
    if request.headers.get("origin", "") not in ORIGINS:
        raise PageError(403, "Request refused", "This request did not come from the assistant's own page.")
    cookie = request.cookies.get(COOKIE)
    sent = request.headers.get(HEADER)
    if not sent:
        form = await request.form()
        value = form.get(FORM_FIELD)
        sent = value if isinstance(value, str) else None
    if not cookie or not sent or not hmac.compare_digest(cookie.encode(), sent.encode()):
        raise PageError(
            403,
            "Please reload and retry",
            "This page was open too long or the browser cookie was cleared. "
            "Go back, reload the page and try again.",
        )


def apply_headers(request: Request, response: Response) -> Response:
    h = response.headers
    h["Content-Security-Policy"] = CSP
    h["X-Frame-Options"] = "DENY"
    h["X-Content-Type-Options"] = "nosniff"
    h["Referrer-Policy"] = "same-origin"
    h["Cross-Origin-Resource-Policy"] = "same-origin"
    h["Cross-Origin-Opener-Policy"] = "same-origin"
    if "cache-control" not in h:
        h["Cache-Control"] = "no-store"
    new = request.scope.get("state", {}).get("csrf_new")
    if new:
        response.set_cookie(COOKIE, new, path="/", httponly=True, samesite="strict", max_age=31536000)
    return response


class SecureRoute(APIRoute):
    """Wraps every page handler: unsafe-method checks, friendly error pages, security headers."""

    def get_route_handler(self) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        original = super().get_route_handler()

        async def handler(request: Request) -> Response:
            from personal_assistant.web.render import error_page

            try:
                if request.method not in SAFE_METHODS:
                    await check_unsafe(request)
                response = await original(request)
            except PageError as exc:
                response = await error_page(request, exc.status, exc.title, exc.message)
            except HTTPException as exc:
                if exc.status_code == 404:
                    response = await error_page(request, 404, "Not found", "There is no such page.")
                else:
                    response = await error_page(
                        request, exc.status_code, "Not allowed", "That request was refused."
                    )
            except Exception:  # noqa: BLE001 - never show internals to the browser
                log.exception("page error on %s", request.url.path)
                response = await error_page(
                    request,
                    500,
                    "Something went wrong",
                    "The assistant could not finish that. Nothing was changed by this page.",
                )
            return apply_headers(request, response)

        return handler


def install(app: Any) -> None:
    """Optional: friendly pages and headers for routes this module does not own (404s of other routers)."""
    from starlette.exceptions import HTTPException as StarletteHTTPException

    from personal_assistant.web.render import error_page

    @app.exception_handler(StarletteHTTPException)  # type: ignore[untyped-decorator]
    async def _http(request: Request, exc: StarletteHTTPException) -> Response:
        if request.url.path.startswith("/api/"):
            return apply_headers(
                request,
                Response(f'{{"error":"{exc.status_code}"}}', exc.status_code, media_type="application/json"),
            )
        title = "Not found" if exc.status_code == 404 else "Not allowed"
        message = "There is no such page." if exc.status_code == 404 else "That request was refused."
        resp = await error_page(request, exc.status_code, title, message)
        return apply_headers(request, resp)
