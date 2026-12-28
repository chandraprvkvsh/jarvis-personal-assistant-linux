"""Direct owner writes for the Console's quick actions (see console/quick.py).

These are NOT model tools: nothing here is registered in a tool registry and no result is ever shaped for a model.
Each method makes one bounded write to a sibling app through the same channels the existing adapters use (the app's
own web form with its CSRF cookie, or its token-protected /api/assistant/v1) and returns ids only.

Rules kept here:
- timeouts are bounded (FAST_TIMEOUT_S; SLOW_TIMEOUT_S only for the two forms that run a model inside the sibling);
- an user's text is only ever put in the request body: never in an exception, a log line or a return value;
- every failure is a QuickUnavailable with a fixed plain-words message (the sibling's own error text is dropped);
- writes that can be replayed by the sibling carry an Idempotency-Key derived from the caller's request id.
"""

from __future__ import annotations

import re
import time
import uuid
from typing import Any
from urllib.parse import urlsplit

import httpx

from personal_assistant import ports
from personal_assistant.adapters.base import (
    BAD_ANSWER,
    LOOPBACK_HOSTS,
    UNCLEAR,
    JsonApi,
    SourceCfg,
    SourceUnavailable,
    source_cfgs,
)
from personal_assistant.adapters.momentum import MomentumAdapter
from personal_assistant.adapters.web_form import WebFormClient, WriteError

__all__ = ["APP_NAMES", "FAST_TIMEOUT_S", "SLOW_TIMEOUT_S", "QuickUnavailable", "QuickWrites", "idem_key"]

FAST_TIMEOUT_S = 5.0
SLOW_TIMEOUT_S = 30.0  # momentum capture and vitalis capture parse the text with a model before they answer
APP_NAMES = {
    "momentum": "Planner",
    "vitalis": "Vitalis",
    "business_hub": "Business Hub",
    "focus_shield": "Focus Shield",
}
_NS = uuid.UUID("6f1c2f0e-52a5-4d0e-9a6c-3d6f2a0b7c11")
_BATCH = re.compile(r"^/log/batch/([0-9a-f]{8,64})$")


def idem_key(request_id: str, step: str) -> str:
    """A UUID derived from the client's request id: the siblings that keep an idempotency table replay the first answer."""
    return str(uuid.uuid5(_NS, f"{request_id}:{step}"))


class QuickUnavailable(Exception):
    """A sibling could not take the write. `kind` is down | timeout | token | refused | unconfirmed | held.
    `message` is user-facing and holds no owner text and no sibling text."""

    def __init__(self, app: str, kind: str, message: str = "") -> None:
        self.app, self.kind = app, kind
        name = APP_NAMES.get(app, app)
        self.message = message or {
            "down": f"{name} is not running: start it from the Console (or, if it runs in its own container, with docker compose).",
            "timeout": f"{name} did not answer in time. Check {name} before trying again; the change may have been saved.",
            "token": f"{name} is not set up for the assistant here (access token missing or refused). Run pa doctor.",
            "refused": f"{name} refused that request.",
            "unconfirmed": f"{name} answered, but the change could not be confirmed. Check {name} before trying again.",
        }.get(kind, f"{name} is not available right now.")
        super().__init__(self.message)


def classify(app: str, exc: BaseException) -> QuickUnavailable:
    """Map any adapter failure to a fixed message. The original text is deliberately not carried over."""
    if isinstance(exc, QuickUnavailable):
        return exc
    msg = str(exc).lower()
    if "did not answer in time" in msg or "timed out" in msg:
        return QuickUnavailable(app, "timeout")
    if UNCLEAR in msg:  # sent, but no usable answer: never "not running"
        return QuickUnavailable(app, "unconfirmed")
    if BAD_ANSWER in msg:
        return QuickUnavailable(app, "refused", f"{APP_NAMES.get(app, app)} gave an unexpected answer.")
    if "token" in msg or "401" in msg or "unauthorised" in msg:
        return QuickUnavailable(app, "token")
    if "returned 4" in msg or "unexpected status 4" in msg or "csrf" in msg:
        return QuickUnavailable(app, "refused")
    return QuickUnavailable(app, "down")


def _written(app: str, r: Any) -> dict[str, Any]:
    if not isinstance(r, dict):
        raise QuickUnavailable(app, "unconfirmed")
    return {"id": r.get("id"), "write_id": r.get("write_id")}


def _slim(url: str) -> str:
    return url.rstrip("/")


class QuickWrites:
    def __init__(
        self,
        cfgs: dict[str, SourceCfg] | None = None,
        *,
        transports: dict[str, httpx.AsyncBaseTransport] | None = None,
    ) -> None:
        self.cfgs = cfgs or source_cfgs()
        self.transports = transports or {}

    # ---- helpers
    def _form(self, app: str, cookie: str, timeout: float) -> WebFormClient:
        return WebFormClient(
            _slim(self.cfgs[app].url), cookie, transport=self.transports.get(app), timeout=timeout
        )

    def _api(self, app: str, timeout: float = FAST_TIMEOUT_S) -> JsonApi:
        cfg = self.cfgs[app]
        return JsonApi(
            _slim(cfg.url) + "/api/assistant/v1",
            cfg.write_token_file,
            self.transports.get(app),
            timeout=timeout,
        )

    # ---- planner (momentum)
    async def add_task(self, title: str, due: str | None) -> dict[str, Any]:
        t0 = int(time.time()) - 2
        data = {"title": title, "next_action": "", "estimate_min": "", "due_date": due or ""}
        try:
            status, loc, hdr = await self._form("momentum", "momentum_csrf", FAST_TIMEOUT_S).post_form_full(
                "/capture/manual", data
            )
        except (WriteError, SourceUnavailable) as exc:
            raise classify("momentum", exc) from None
        if status != 303 or (urlsplit(loc).path or "/") != "/":
            raise QuickUnavailable(
                "momentum", "refused"
            )  # momentum redirects back to the form when it rejects a task
        tid = hdr.get("x-task-id", "")
        if tid.isdigit():  # the Planner names the row it created; older Planners: look it up
            return {"id": int(tid)}
        return {"id": await self._confirm_task(title, t0)}

    async def _confirm_task(self, title: str, t0: int) -> int | None:
        """Best effort: the planner's database is read-only to us and may be absent; the write itself already happened."""
        try:
            rows = await MomentumAdapter(self.cfgs["momentum"])._rows(
                "tasks",
                {"id", "title", "created_utc"},
                "SELECT id FROM tasks WHERE title=? AND created_utc>=? ORDER BY id DESC LIMIT 1",
                (title, t0),
            )
        except Exception:  # noqa: BLE001 - confirmation is optional
            return None
        return int(rows[0]["id"]) if rows else None

    async def capture_note(self, text: str) -> dict[str, Any]:
        """{"id", "warning"?}. A Planner with no model answers 200 "saved, not structured" (X-Capture-Outcome:
        saved-unparsed): the note IS saved, so that is ok with a plain warning, never a 503 "refused"."""
        from personal_assistant.adapters.momentum import UNPARSED_MODEL_ERROR, UNPARSED_NO_MODEL

        t0 = int(time.time()) - 2
        try:
            status, loc, hdr = await self._form("momentum", "momentum_csrf", SLOW_TIMEOUT_S).post_form_full(
                "/capture", {"text": text, "source": "text"}
            )
        except (WriteError, SourceUnavailable) as exc:
            raise classify("momentum", exc) from None
        outcome = hdr.get("x-capture-outcome", "")
        if status == 200 and outcome == "held":
            raise QuickUnavailable("momentum", "held", "The Planner held that text and saved nothing.")
        warning = None
        if status == 200 and outcome == "saved-unparsed":
            warning = UNPARSED_NO_MODEL if hdr.get("x-capture-reason") == "no-model" else UNPARSED_MODEL_ERROR
        elif status != 303 or (urlsplit(loc).path or "/") not in {"/capture", "/"}:
            raise QuickUnavailable("momentum", "refused")
        try:
            rows = await MomentumAdapter(self.cfgs["momentum"])._rows(
                "captures",
                {"id", "raw_text", "created_utc"},
                "SELECT id,status FROM captures WHERE raw_text=? AND created_utc>=? ORDER BY id DESC LIMIT 1",
                (text, t0),
            )
        except Exception:  # noqa: BLE001
            rows = []
        cid = int(rows[0]["id"]) if rows else None
        if cid is None and hdr.get("x-capture-id", "").isdigit():
            cid = int(hdr["x-capture-id"])
        out: dict[str, Any] = {"id": cid}
        if warning:
            out["warning"] = warning
        return out

    async def add_reminder(self, title: str, when_local: str) -> dict[str, Any]:
        """One-off reminder through the Planner's direct route (no model needed). {"id", "fire_local"}."""
        try:
            status, _loc, hdr = await self._form("momentum", "momentum_csrf", FAST_TIMEOUT_S).post_form_full(
                "/reminders/manual", {"title": title, "when": when_local}
            )
        except (WriteError, SourceUnavailable) as exc:
            raise classify("momentum", exc) from None
        if status == 200 and hdr.get("x-capture-outcome") == "held":
            raise QuickUnavailable("momentum", "held", "The Planner held that text and saved nothing.")
        if status in {404, 405}:
            raise QuickUnavailable(
                "momentum",
                "refused",
                "This Planner is too old for direct reminders. Update it, or add the reminder in the Planner.",
            )
        rid = hdr.get("x-reminder-id", "")
        if status != 303 or not rid.isdigit():
            raise QuickUnavailable("momentum", "refused")
        return {"id": int(rid), "fire_local": when_local}

    # ---- vitalis: the text goes to Vitalis' own loopback capture form and nowhere else
    async def health_proposal(self, text: str) -> dict[str, Any]:
        url = _slim(self.cfgs["vitalis"].url)
        if (urlsplit(url).hostname or "") not in LOOPBACK_HOSTS:
            raise QuickUnavailable(
                "vitalis", "refused", "Health notes are only sent to a Vitalis on this computer (loopback)."
            )
        try:
            status, loc = await self._form("vitalis", "hl_csrf", SLOW_TIMEOUT_S).post_form_ex(
                "/log/capture", {"text": text}
            )
        except (WriteError, SourceUnavailable) as exc:
            raise classify("vitalis", exc) from None
        if status == 200:  # Vitalis showed its own safety/"nothing to review" page: no proposal was made
            return {"proposal_id": None, "link": None, "held": True}
        m = _BATCH.match(urlsplit(loc).path) if status == 303 else None
        if m is None:
            raise QuickUnavailable("vitalis", "refused")
        return {
            "proposal_id": m.group(1),
            "link": ports.link("vitalis", f"log/batch/{m.group(1)}")
            if url == ports.base_url("vitalis")
            else None,
            "held": False,
        }

    # ---- focus-shield (token API)
    async def categories(self) -> list[dict[str, Any]]:
        try:
            data = await self._api("focus_shield").request("GET", "/categories")
            return [c for c in data.get("categories", []) if isinstance(c, dict)]
        except (SourceUnavailable, KeyError, AttributeError, ValueError) as exc:
            raise classify("focus_shield", exc) from None

    async def log_distraction(self, body: dict[str, Any], request_id: str) -> dict[str, Any]:
        try:
            r = await self._api("focus_shield").request(
                "POST",
                "/distraction-logs",
                json=body,
                headers={"Idempotency-Key": idem_key(request_id, "focus")},
            )
        except SourceUnavailable as exc:
            raise classify("focus_shield", exc) from None
        return _written("focus_shield", r)

    # ---- business-hub (token API)
    async def open_deal_orgs(self) -> dict[int, str]:
        """org id -> name for organisations that have an open deal (the only way the assistant API lists organisations)."""
        try:
            data = await self._api("business_hub").request("GET", "/deals", params={"limit": 50})
            deals = data.get("deals", [])
        except (SourceUnavailable, AttributeError, ValueError) as exc:
            raise classify("business_hub", exc) from None
        return {
            int(d["org_id"]): str(d["org_name"])
            for d in deals
            if isinstance(d, dict) and isinstance(d.get("org_id"), int) and isinstance(d.get("org_name"), str)
        }

    async def lead_note(self, org_id: int, note: str, request_id: str) -> dict[str, Any]:
        try:
            r = await self._api("business_hub").request(
                "POST",
                "/interactions",
                json={"org_id": org_id, "kind": "note", "summary": note},
                headers={"Idempotency-Key": idem_key(request_id, "lead-note")},
            )
        except SourceUnavailable as exc:
            raise classify("business_hub", exc) from None
        return _written("business_hub", r)

    async def lead_followup(self, org_id: int, org: str, due: str, request_id: str) -> dict[str, Any]:
        try:
            r = await self._api("business_hub").request(
                "POST",
                "/tasks",
                json={
                    "title": f"Follow up: {org}"[:300],
                    "due_date": due,
                    "kind": "follow_up",
                    "org_id": org_id,
                },
                headers={"Idempotency-Key": idem_key(request_id, "lead-followup")},
            )
        except SourceUnavailable as exc:
            raise classify("business_hub", exc) from None
        return _written("business_hub", r)
