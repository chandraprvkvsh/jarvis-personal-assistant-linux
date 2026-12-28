"""Liveness of a sibling app for `pa status` and `pa doctor`.

Preferred: the app's own `GET /api/health` (vitalis and project-wellbeing answer `{"status": "ok" | "degraded", ...}`
with 200 or 503). An app without that endpoint (404, or an HTML page that is not JSON) falls back to the old probe:
any answer from the base URL means "reachable". `probe` never raises and never returns the app's error text."""

from __future__ import annotations

from dataclasses import dataclass

import httpx

from personal_assistant.adapters.base import SourceCfg, sibling_sync_client

TIMEOUT_S = 0.7


@dataclass(frozen=True)
class Health:
    state: str  # ok | degraded | reachable | down
    via: str  # health | root | none

    @property
    def up(self) -> bool:
        return self.state != "down"


def _client(url: str, transport: httpx.BaseTransport | None) -> httpx.Client:
    # raises SiblingURLError for a URL that is neither loopback nor on the allowlist -> probe reports "down"
    return sibling_sync_client(url, transport=transport, timeout=TIMEOUT_S)


def probe(cfg: SourceCfg, transport: httpx.BaseTransport | None = None, *, root: bool = True) -> Health:
    """`root=False` skips the fallback to the base URL, for a caller that only acts on "ok": the fallback never gives
    "ok", so such a caller would wait a second timeout on a hung app for nothing."""
    base = cfg.url.rstrip("/")
    try:
        with _client(base, transport) as c:
            try:
                r = c.get(base + "/api/health")
                body = r.json() if r.headers.get("content-type", "").startswith("application/json") else None
                if isinstance(body, dict) and isinstance(body.get("status"), str):
                    ok = r.status_code == 200 and body["status"] == "ok"
                    return Health("ok" if ok else "degraded", "health")
                if isinstance(body, dict) and isinstance(body.get("ok"), bool):  # daybook: {"ok": true, ...}
                    return Health("ok" if r.status_code == 200 and body["ok"] else "degraded", "health")
            except (httpx.HTTPError, ValueError):
                pass  # no usable health endpoint: use the plain probe below
            if not root:
                return Health("down", "none")
            c.get(base + "/")
            return Health("reachable", "root")
    except Exception:  # any failure, including a blocked socket in tests, is "down"
        return Health("down", "none")
