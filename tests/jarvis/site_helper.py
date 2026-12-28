"""A TestClient that sends the Host, Origin and CSRF values a browser would (same as tests/web/test_pages.Site)."""

from __future__ import annotations

from typing import Any

from fastapi.testclient import TestClient

ORIGIN = "http://127.0.0.1:8780"


class Site:
    def __init__(self, app: Any) -> None:
        self.app = app
        self.client = TestClient(app, base_url=ORIGIN, follow_redirects=False)
        self.client.get("/")
        self.csrf = self.client.cookies.get("pa_csrf") or ""

    def get(self, path: str, **kw: Any) -> Any:
        return self.client.get(path, **kw)

    def post(
        self,
        path: str,
        data: dict[str, Any] | None = None,
        *,
        origin: str | None = ORIGIN,
        csrf: bool = True,
        **kw: Any,
    ) -> Any:
        body = dict(data or {})
        if csrf:
            body["csrf_token"] = self.csrf
        headers = {"Origin": origin} if origin else {}
        headers.update(kw.pop("headers", {}))
        return self.client.post(path, data=body, headers=headers, **kw)
