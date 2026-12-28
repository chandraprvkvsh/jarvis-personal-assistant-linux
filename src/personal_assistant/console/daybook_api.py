"""`/api/v1/console/daybook/*`: the data behind the "Log" page (`/log`, web/static/js/log.js). They only proxy the daybook
API through the assistant's own session guard.

- GET  `entries?from=&to=`: live entries (re-validated: closed types, ids and short sanitised attrs only), each with
  `words`, the read-back's own wording; `truncated` is true when the oldest ones were left out
- GET  `heatmap?weeks=&types=`: calendar cells (done / not_done / not_logged / not_applicable); types may name
  entry types or `rule:<id>`, at most 10 (more is refused, never cut)
- POST `undo` `{"batch_id": "...", "confirm": true}`: the user's own click; audited by id; refused while the kill
  switch is on. Copies already written to other apps are undone where the app can (Planner, Focus Shield);
  `copies` names each app and whether its copy is `undone`, `left` there or still `waiting` to be undone.

Same guard as console/api.py (session; POST needs an allowed Origin and the CSRF header). Never a model tool.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import date, timedelta
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse

from personal_assistant.adapters.daybook import TARGETS, clean_entry
from personal_assistant.security.auth import api_guard

router = APIRouter(prefix="/api/v1/console/daybook", dependencies=[Depends(api_guard)])
_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_CTRL = re.compile(r"[\x00-\x1f\x7f]")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MAX_BODY = 4096
MAX_ROWS = 10
_COPY_STATES = {"undone": "undone", "stale_at_target": "left", "undo_pending": "waiting"}
log = logging.getLogger(__name__)


def _j(body: Any, status: int = 200) -> JSONResponse:
    return JSONResponse(body, status_code=status, headers={"Cache-Control": "no-store"})


def _down(what: str, exc: Exception) -> JSONResponse:
    """503, with the reason in the log. Only the adapter's own short message is written: another exception may quote
    an entry, so it is named by its type."""
    from personal_assistant.adapters.base import SourceUnavailable

    reason = _CTRL.sub(" ", str(exc))[:160] if isinstance(exc, SourceUnavailable) else type(exc).__name__
    log.warning("life log %s failed: %s", what, reason)
    return _j({"error": "the life logger is not reachable"}, 503)


def _env(request: Request) -> Any:
    rt = getattr(request.app.state, "runtime", None)
    env = getattr(getattr(rt, "assistant", None), "env", None)
    return env, getattr(env, "daybook", None)


def _day(v: str | None, default: date) -> date | None:
    if v is None:
        return default
    if not _DATE.match(v):
        return None
    try:
        return date.fromisoformat(v)
    except ValueError:
        return None


@router.get("/entries")
async def entries(request: Request, frm: str | None = None, to: str | None = None) -> JSONResponse:
    from personal_assistant.agent.daybook.readback import entry_words

    _env_, ll = _env(request)
    if ll is None:
        return _j({"error": "the life logger is not installed"}, 404)
    frm = request.query_params.get("from", frm)
    today = date.today()
    a, b = _day(frm, today - timedelta(days=6)), _day(to, today)
    if a is None or b is None or a > b or (b - a).days > 366:
        return _j({"error": "from/to must be dates (YYYY-MM-DD), at most a year apart"}, 422)
    try:
        items, cut = await ll.entries_page(a.isoformat(), b.isoformat())
        out = [{**e, "words": entry_words(e)} for e in (clean_entry(x) for x in items) if e is not None]
    except Exception as exc:  # noqa: BLE001
        return _down("entries", exc)
    return _j({"entries": out, "truncated": cut})


@router.get("/heatmap")
async def heatmap(request: Request, weeks: int = 12, types: str | None = None) -> JSONResponse:
    _env_, ll = _env(request)
    if ll is None:
        return _j({"error": "the life logger is not installed"}, 404)
    if not 1 <= weeks <= 53:
        return _j({"error": "weeks must be 1-53"}, 422)
    ts = [t for t in (types or "").split(",") if t]
    if len(ts) > MAX_ROWS:
        return _j({"error": f"at most {MAX_ROWS} types at a time"}, 422)
    if any(not re.match(r"^(?:[a-z_]{1,20}(\.[a-z_*]{1,24})?|rule:[A-Za-z0-9_-]{1,32})$", t) for t in ts):
        return _j({"error": "unknown type"}, 422)
    try:
        return _j(await ll.heatmap(ts, weeks))
    except Exception as exc:  # noqa: BLE001
        return _down("heatmap", exc)


@router.post("/undo")
async def undo(request: Request) -> JSONResponse:
    from personal_assistant.agent.daybook.projections import drain
    from personal_assistant.data.db import audit

    env, ll = _env(request)
    if ll is None:
        return _j({"error": "the life logger is not installed"}, 404)
    try:
        if (await request.app.state.services.settings.get()).kill_switch:
            return _j({"error": "the kill switch is on"}, 423)
    except Exception as exc:  # noqa: BLE001 - cannot tell: fail closed
        log.warning("life log undo refused: settings unreadable (%s)", type(exc).__name__)
        return _j({"error": "settings unavailable"}, 503)
    raw = await request.body()
    if len(raw) > MAX_BODY:
        return _j({"error": "request body too large"}, 413)
    try:
        data = json.loads(raw or b"{}")
    except (ValueError, RecursionError):
        return _j({"error": "body must be a JSON object"}, 422)
    if not isinstance(data, dict) or data.get("confirm") is not True:
        return _j({"error": "confirm must be true"}, 422)
    bid = data.get("batch_id")
    if not isinstance(bid, str) or not _ID.match(bid):
        return _j({"error": "batch_id must be a daybook id"}, 422)
    try:
        res, moved = await _undo(env, ll, bid)
    except _Refused as exc:
        return _j({"error": str(exc)}, 409)
    except Exception as exc:  # noqa: BLE001
        return _down("undo", exc)
    await drain(env)
    try:
        res = await ll.get_batch(bid)  # this save's own copies, after the drain
    except Exception as exc:  # noqa: BLE001 - the undo itself is done: report the copies as daybook last said
        log.warning("life log copies unread after an undo: %s", type(exc).__name__)
    n = sum(1 for e in (res.get("entries") or []) if isinstance(e, dict) and e.get("status") == "deleted")
    copies = [
        {"app": p["target"], "state": _COPY_STATES[p["state"]]}
        for p in (res.get("projections") or [])
        if isinstance(p, dict) and p.get("target") in TARGETS and p.get("state") in _COPY_STATES
        and not (p["target"] == "vitalis" and p.get("entry_id") in moved)
    ]  # fmt: skip
    count = {s: sum(1 for c in copies if c["state"] == s) for s in _COPY_STATES.values()}
    conn = getattr(getattr(request.app.state, "runtime", None), "conn", None)
    if conn is not None:
        audit(
            conn,
            "user",
            "daybook.undo",
            outcome="ok",
            detail={
                "batch_id": bid,
                "undone": n,
                "copies_left": count["left"],
                "left_in": ",".join(sorted({c["app"] for c in copies if c["state"] == "left"})),
            },
        )
    return _j(
        {
            "undone": n,
            "copies_undone": count["undone"],
            "copies_left": count["left"],
            "copies_waiting": count["waiting"],
            "copies": copies,
        }
    )


class _Refused(Exception):
    """daybook will not undo this save (said to the user as it is)."""


async def _undo(env: Any, ll: Any, bid: str) -> tuple[dict[str, Any], set[str]]:
    """Undo one save. When it was a correction, the old value goes back into the same Vitalis row, as the chat's undo
    does: a second row would count the run twice. Returns daybook's answer and the ids of the entries whose Vitalis row
    was put back."""
    from personal_assistant.adapters.base import SourceUnavailable
    from personal_assistant.agent.daybook.projections import copy_lock, correct_vitalis_copy, vitalis_copy

    moved: set[str] = set()
    async with copy_lock():  # no drain between the undo and the Vitalis row
        before = await ll.get_batch(bid)
        if before.get("status") == "undone":
            raise _Refused("that was already undone")
        fixes = []
        for e in before.get("entries") or []:
            if isinstance(e, dict) and e.get("status") == "live" and e.get("supersedes_id"):
                ref = await vitalis_copy(ll, str(e["id"]))
                if ref is not None:
                    fixes.append((str(e["id"]), str(e["supersedes_id"]), ref))
        try:
            res = await ll.undo(bid, f"console-undo-{bid}")
        except SourceUnavailable as exc:
            if "returned 409" not in str(exc):
                raise
            raise _Refused(
                "the life log refused: that save is too old to undo, or was already undone"
            ) from None
        for new, old, ref in fixes:
            if await correct_vitalis_copy(env, ref, {"entries": [{"id": old}]}):
                moved.add(new)
    return res, moved
