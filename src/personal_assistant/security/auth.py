"""Login and request guards.

`pa open` writes a one-time 60 s token (mode 0600) to the state folder and opens /auth?t=<token>. The server swaps
it for an HttpOnly, SameSite=Strict `pa_session` cookie. Every route except /auth, /static and /api/v1/health needs
the session. Non-GET API requests also need an allowed Origin and the double-submit CSRF header. WebSockets check the
session cookie and Origin BEFORE accepting.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import ipaddress
import json
import os
import secrets
import time
from collections.abc import Set
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import HTTPException, Request, WebSocket
from starlette.responses import RedirectResponse, Response
from starlette.types import ASGIApp, Receive, Scope, Send

from personal_assistant import paths, ports
from personal_assistant.security.ratelimit import LoginLimiter

COOKIE = "pa_session"
CSRF_COOKIE = "pa_csrf"
CSRF_HEADER = "x-csrf-token"
TOKEN_TTL_S = 60
SESSION_TTL_S = 12 * 3600
WS_RECHECK_S = 30.0
MAX_LOGIN_FAILURES = 5
LOCKOUT_S = 30
ORIGINS = ports.ASSISTANT_ORIGINS  # follows PA_PORT / config.toml at call time
KINDS = ("", "voice", "cli")  # `pa open`, the voice daemon, and `pa approve` each burn only their own token
OPEN_PREFIXES = ("/auth", "/static/", "/api/v1/health")  # that path, or below it after a "/": never "/authx"


def token_path(kind: str = "") -> Path:
    """`pa open` uses login_token; the voice daemon has its own login_token.voice so neither burns the other's token."""
    if kind not in KINDS:
        raise ValueError("unknown token kind")
    return paths.state_dir() / ("login_token" if not kind else f"login_token.{kind}")


def create_login_token(now: float | None = None, kind: str = "") -> str:
    """Write a fresh one-time token file (0600) and return the token. Used by `pa open` (and kind="voice")."""
    token = secrets.token_urlsafe(32)
    p = token_path(kind)
    p.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(json.dumps({"token": token, "expires": (now or time.time()) + TOKEN_TTL_S}))
    os.chmod(p, 0o600)
    return token


def _unlink(p: Path) -> None:
    try:
        p.unlink()
    except OSError:
        pass


class SessionStore:
    def __init__(self) -> None:
        self._sessions: dict[str, float] = {}
        self._fail: dict[str, int] = {}  # failure counters and lockouts are per token kind
        self._locked: dict[str, float] = {}
        self.limiter = LoginLimiter()  # wrong tokens per caller (Origin, direct, cross-site) -> 429

    def prune(self, now: float | None = None) -> int:
        """Drop expired sessions (called on every login, so the table cannot grow without bound)."""
        t = now or time.time()
        gone = [sid for sid, exp in self._sessions.items() if exp < t]
        for sid in gone:
            self._sessions.pop(sid, None)
        return len(gone)

    def expires_at(self, sid: str | None) -> float | None:
        return self._sessions.get(sid) if sid else None

    def consume_login_token(
        self, presented: str, now: float | None = None, kind: str = "", *, cross_site: bool = False
    ) -> str | None:
        """Return a new session id if `presented` matches the one-time token file (which is then deleted).

        `cross_site` is true for a browser request that did not come from the user's own navigation (Sec-Fetch-Site
        cross-site, same-site or same-origin). Its failures are never counted, so a web page cannot lock out `pa open`."""
        now = now or time.time()
        if kind not in KINDS:
            return None
        if now < self._locked.get(kind, 0.0):
            return None
        p = token_path(kind)
        try:
            data = json.loads(p.read_text())
        except (OSError, ValueError):
            return None
        expired = now > float(data.get("expires", 0))
        # bytes: compare_digest raises TypeError on non-ASCII str, which answered 500 instead of 401
        match = hmac.compare_digest(
            str(data.get("token", "")).encode("utf-8", "surrogatepass"),
            presented.encode("utf-8", "surrogatepass"),
        )
        if expired:
            _unlink(p)
            return None
        if not match:
            # a wrong guess (for example a cross-site request) must not burn the pending `pa open` token
            if cross_site:
                return None
            self._fail[kind] = self._fail.get(kind, 0) + 1
            if self._fail[kind] >= MAX_LOGIN_FAILURES:
                self._fail[kind] = 0
                self._locked[kind] = now + LOCKOUT_S
            return None
        _unlink(p)  # one-time: only a successful login (or expiry) consumes it
        self._fail[kind] = 0
        self.prune(now)
        sid = secrets.token_urlsafe(32)
        self._sessions[sid] = now + SESSION_TTL_S
        return sid

    def validate(self, sid: str | None) -> bool:
        if not sid:
            return False
        exp = self._sessions.get(sid)
        if exp is None:
            return False
        if exp < time.time():
            self._sessions.pop(sid, None)
            return False
        return True

    def revoke(self, sid: str | None) -> None:
        if sid:
            self._sessions.pop(sid, None)

    def revoke_all(self) -> None:
        self._sessions.clear()


def origin_ok(origin: str | None, allowed: Set[str] = ORIGINS) -> bool:
    if not origin:
        return False
    p = urlsplit(origin)
    return f"{p.scheme}://{p.netloc}" in allowed


def foreign_origin(origin: str | None) -> bool:
    """True for an Origin header that names a host other than this computer. Such a request is refused on
    every path and method: nothing outside loopback is a documented caller (docs: SECURITY.md, "Origins"). No header,
    the opaque "null" origin (a file:// page, a sandboxed frame) and loopback origins of other ports are NOT foreign
    here; they keep today's rules (reads need the session cookie, writes need an origin from `ORIGINS` plus CSRF)."""
    if not origin or origin.strip() == "null":
        return False
    try:
        host = urlsplit(origin.strip()).hostname
    except ValueError:
        return True
    if not host:
        return True
    if host == "localhost":
        return False
    try:
        return not ipaddress.ip_address(host).is_loopback
    except ValueError:
        return True


# Fixed text: nothing from the request is echoed. Shown when the sign-in is gone, which is what an open app window sees
# after the assistant was restarted (sessions live in memory).
SIGNED_OUT_PAGE = (
    '<!doctype html><html lang="en"><meta charset="utf-8"><title>Jarvis: sign in again</title>'
    "<h1>Login required</h1>"
    "<p>Your sign-in has ended (Jarvis was restarted, or the session ran out).</p>"
    "<p>Click <b>Jarvis</b> in your app menu again: it opens a fresh, signed-in window.</p>"
    "<p>From a terminal: <code>pa app</code> (the app window) or <code>pa open</code> (your browser).</p></html>"
)


def _header(scope: Scope, name: bytes) -> str:
    return next((v.decode("latin-1") for k, v in scope.get("headers") or () if k == name), "")


class AuthMiddleware:
    """Pure ASGI middleware: HTTP requests need a valid session except for the open prefixes."""

    def __init__(self, app: ASGIApp, sessions: SessionStore) -> None:
        self.app, self.sessions = app, sessions

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "websocket":
            # the handler validates before accept; this closes the socket when its session expires or is revoked
            sid = _cookies(scope).get(COOKIE)
            watcher = asyncio.create_task(self._watch(sid, send))
            try:
                await self.app(scope, receive, send)
            finally:
                watcher.cancel()
            return
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = scope["path"]
        if foreign_origin(_header(scope, b"origin")):  # before the open paths too; nothing is echoed
            await Response(
                json.dumps({"error": "bad origin"}), status_code=403, media_type="application/json",
                headers={"Cache-Control": "no-store"},
            )(scope, receive, send)  # fmt: skip
            return
        if any(path == p.rstrip("/") or path.startswith(p.rstrip("/") + "/") for p in OPEN_PREFIXES):
            await self.app(scope, receive, send)
            return
        cookies = _cookies(scope)
        if not self.sessions.validate(cookies.get(COOKIE)):
            resp: Response
            if path.startswith("/api/"):
                resp = Response(
                    json.dumps({"error": "unauthorised"}), status_code=401, media_type="application/json"
                )
            elif "text/html" in _header(scope, b"accept"):
                # a page opened in a browser or the app window: say what to do without a terminal
                resp = Response(
                    SIGNED_OUT_PAGE,
                    status_code=401,
                    media_type="text/html",
                    headers={"Cache-Control": "no-store", "Content-Security-Policy": "default-src 'none'"},
                )
            else:
                resp = Response(
                    "Login required. Run `pa open` to sign in.", status_code=401, media_type="text/plain"
                )
            await resp(scope, receive, send)
            return
        await self.app(scope, receive, send)

    async def _watch(self, sid: str | None, send: Send) -> None:
        """Close the websocket (policy violation) once its session is gone; checked at least every WS_RECHECK_S."""
        if not sid or self.sessions.expires_at(sid) is None:
            return  # unknown session: the handler's own validation decides (a custom validator may be in use)
        while True:
            exp = self.sessions.expires_at(sid)
            if exp is None or not self.sessions.validate(sid):
                break
            await asyncio.sleep(max(0.05, min(WS_RECHECK_S, exp - time.time() + 0.05)))
        with contextlib.suppress(Exception):
            await send({"type": "websocket.close", "code": 1008})


def _cookies(scope: Scope) -> dict[str, str]:
    raw = dict(scope.get("headers", [])).get(b"cookie", b"").decode("latin-1")
    out: dict[str, str] = {}
    for part in raw.split(";"):
        k, _, v = part.strip().partition("=")
        if k:
            out[k] = v
    return out


LANDING = frozenset(
    {"/", "/console", "/spoken"}
)  # exact paths a login link may land on; anything else goes to "/"


def _caller_key(origin: str | None, fetch_site: str | None) -> str:
    """Who is knocking, for the login rate limit: an Origin (scheme, host, port; capped), else `direct` for the user's
    own navigation (`pa open`, curl: Sec-Fetch-Site none or absent), else `cross-site` (a page elsewhere, or the app
    window's file:// handoff page)."""
    if origin and origin.strip() != "null":
        p = urlsplit(origin.strip())
        return f"{p.scheme}://{p.netloc}"[:120]
    return "direct" if (fetch_site or "none").strip().lower() == "none" else "cross-site"


def _too_many(wait: int) -> Response:
    return Response(
        f"Too many wrong sign-in attempts. Wait {wait} seconds, then run `pa open` again.",
        status_code=429,
        media_type="text/plain",
        headers={"Retry-After": str(wait), "Cache-Control": "no-store"},
    )


def auth_redirect(
    sessions: SessionStore,
    token: str,
    kind: str = "",
    fetch_site: str | None = None,
    next_path: str = "/",
    *,
    origin: str | None = None,
) -> Response:
    """`fetch_site` is the Sec-Fetch-Site header. `pa open` navigates from outside any page ("none"); a missing header
    (curl, an old browser) is counted as the user's own.

    LOGIN_MAX_FAILS wrong tokens a minute from one caller (`_caller_key`) answer 429 with Retry-After, doubling
    on repeats. While locked out, a caller with an Origin and a direct caller are refused whatever they send. The
    `cross-site` bucket is shared by any page the user happens to have open AND by the app window's own handoff, so
    there a wrong token gets the 429 but the RIGHT token still signs in: a web page cannot lock the user out (the
    same reason its failures never burn the pending token, see `consume_login_token`)."""
    key = _caller_key(origin, fetch_site)
    limiter = sessions.limiter
    wait = limiter.blocked(key)
    if wait and key != "cross-site":
        return _too_many(wait)
    sid = sessions.consume_login_token(
        token, kind=kind, cross_site=(fetch_site or "none").strip().lower() != "none"
    )
    if sid is None:
        wait = (
            wait or limiter.flood()
        )  # every caller together (a rotated Origin): wrong tokens only, as above
        if wait:
            return _too_many(wait)
        limiter.failed(key)
        return Response(
            "Login link invalid or expired. Run `pa open` again.", status_code=401, media_type="text/plain"
        )
    limiter.succeeded(key)
    target = next_path if next_path in LANDING else "/"
    resp: Response
    if (fetch_site or "none").strip().lower() == "none":
        resp = RedirectResponse(target, status_code=303)
    else:
        # The app window (`pa app`, `pa console window`) arrives here from a local file:// handoff page. The browser
        # counts that as a cross-site navigation, and a redirect inside it does not carry the SameSite=Strict cookie
        # set below: /console then answered "Login required" (seen in a real Chrome window). A page of our
        # own origin that moves on by itself starts a same-site navigation, which does carry it. `target` is one of
        # LANDING (fixed strings), never the caller's text.
        resp = Response(
            '<!doctype html><meta charset="utf-8"><title>Jarvis</title>'
            f'<meta http-equiv="refresh" content="0;url={target}">'
            f'<p>Signing in... <a href="{target}">continue</a></p>',
            media_type="text/html",
            headers={"Cache-Control": "no-store"},
        )
    resp.set_cookie(COOKIE, sid, httponly=True, samesite="strict", max_age=SESSION_TTL_S, path="/")
    return resp


async def api_guard(request: Request) -> None:
    """Dependency for /api/v1: non-GET needs an allowed Origin and the double-submit CSRF header."""
    if request.method in ("GET", "HEAD", "OPTIONS"):
        return
    if not origin_ok(request.headers.get("origin")):
        raise HTTPException(403, "bad origin")
    cookie, sent = request.cookies.get(CSRF_COOKIE), request.headers.get(CSRF_HEADER)
    if not cookie or not sent or not hmac.compare_digest(cookie.encode(), sent.encode()):
        raise HTTPException(403, "csrf check failed")


def ws_allowed(ws: WebSocket, sessions: SessionStore | None) -> bool:
    """Origin and session cookie, checked before accept(). No sessions object means fake mode (no auth)."""
    if sessions is None:
        return True
    return origin_ok(ws.headers.get("origin")) and sessions.validate(ws.cookies.get(COOKIE))
