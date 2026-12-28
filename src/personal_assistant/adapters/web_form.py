"""Shared write adapter for the sibling web apps: do the same dance a browser does.

GET / for the HttpOnly `<app>_csrf` cookie, then POST the form with `csrf_token=<cookie>` and an Origin header,
expecting a 303. A 303 alone does not prove success; callers confirm in the read-only database afterwards.
"""

from __future__ import annotations

from urllib.parse import urlsplit

import httpx

from personal_assistant.adapters.base import (
    UNCLEAR,
    SiblingURLError,
    check_sibling_url,
    origin_for,
    sibling_client,
    unclear_5xx,
)

__all__ = ["WebFormClient", "WriteError"]


class WriteError(Exception):
    pass


class WebFormClient:
    def __init__(
        self,
        base_url: str,
        csrf_cookie: str,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        timeout: float = 30.0,
    ) -> None:
        try:
            check_sibling_url(base_url)  # loopback, or an exact host on PA_ALLOWED_SIBLING_HOSTS
        except SiblingURLError:
            raise WriteError(
                "sibling apps are only reachable on loopback or an allowlisted sibling host"
            ) from None
        self.base_url = base_url.rstrip("/")
        self.origin = origin_for(base_url)
        self.csrf_cookie = csrf_cookie
        self.transport = transport
        self.timeout = timeout

    def _client(self) -> httpx.AsyncClient:
        return sibling_client(
            self.base_url, transport=self.transport, timeout=httpx.Timeout(self.timeout, connect=5.0)
        )

    async def get(self, path: str) -> httpx.Response:
        async with self._client() as c:
            return await c.get(path)

    async def post_form(self, path: str, data: dict[str, str]) -> str:
        """Returns the redirect Location path. Raises WriteError unless the server answered 303."""
        status, loc = await self.post_form_ex(path, data)
        if status != 303:
            raise WriteError(f"unexpected status {status}{unclear_5xx(status)}")
        return urlsplit(loc).path or "/"

    async def post_form_ex(self, path: str, data: dict[str, str]) -> tuple[int, str]:
        """(status, raw Location header). Any HTTP answer is returned; transport failures raise WriteError.
        A 200 from a form that normally redirects usually means the app showed a page (for example a safety card)."""
        status, loc, _ = await self.post_form_full(path, data)
        return status, loc

    async def post_form_full(self, path: str, data: dict[str, str]) -> tuple[int, str, dict[str, str]]:
        """(status, raw Location, the app's `X-*` outcome headers, names lower-cased). The headers carry ids and fixed
        labels only (the Planner's X-Capture-Outcome, X-Reminder-Id ...); the page body is never read."""
        sent = False  # once the form is posted, no answer does not mean nothing happened
        async with self._client() as c:
            try:
                first = await c.get("/")
                token = c.cookies.get(self.csrf_cookie) or first.cookies.get(self.csrf_cookie)
                if not token:
                    raise WriteError("no CSRF cookie received")
                sent = True
                resp = await c.post(
                    path,
                    data={**data, "csrf_token": token},
                    headers={"Origin": self.origin, "Cookie": f"{self.csrf_cookie}={token}"},
                )
            except httpx.TimeoutException as exc:
                sent = sent and not isinstance(exc, httpx.ConnectTimeout | httpx.PoolTimeout)
                raise WriteError("the app did not answer in time" + (f"; {UNCLEAR}" if sent else "")) from exc
            except SiblingURLError as exc:
                raise WriteError(str(exc)) from exc
            except httpx.HTTPError as exc:
                if sent and isinstance(exc, httpx.ReadError | httpx.RemoteProtocolError):
                    raise WriteError(f"the app closed the connection without an answer; {UNCLEAR}") from exc
                raise WriteError("the app is not reachable") from exc
        if resp.status_code in {401, 403}:
            raise WriteError(f"unexpected status {resp.status_code}")
        extra = {
            k.lower(): v[:64]
            for k, v in resp.headers.items()
            if k.lower().startswith(("x-capture-", "x-reminder-", "x-task-", "x-balance-"))
        }
        return resp.status_code, resp.headers.get("location", ""), extra

    async def json_call(
        self, method: str, path: str, body: dict[str, object] | None = None
    ) -> tuple[int, dict[str, object]]:
        """JSON API double-submit flow: GET / for the cookie, then send it again in X-CSRF-Token plus an Origin."""
        async with self._client() as c:
            try:
                first = await c.get("/")
                token = c.cookies.get(self.csrf_cookie) or first.cookies.get(self.csrf_cookie)
                if not token:
                    raise WriteError("no CSRF cookie received")
                headers = {
                    "Origin": self.origin,
                    "Cookie": f"{self.csrf_cookie}={token}",
                    "X-CSRF-Token": token,
                }
                resp = await c.request(method, path, json=body, headers=headers)
            except httpx.TimeoutException as exc:
                raise WriteError("the app did not answer in time") from exc
            except SiblingURLError as exc:
                raise WriteError(str(exc)) from exc
            except httpx.HTTPError as exc:
                raise WriteError("the app is not reachable") from exc
        try:
            data = resp.json()
        except ValueError:
            data = {}
        return resp.status_code, data if isinstance(data, dict) else {}
