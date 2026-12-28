"""Quick actions logic: validation, idempotency, the six writes and the user's overview.

Direct owner actions (a button press in the Console), NOT model tools. Nothing here may be imported by model-facing
code (a test enforces it): the overview carries the user's own titles and counts, and the health note is private.
Owner text is never logged, audited, stored (except the relationship note, which is the point of that action) or put
into an error message.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import re
import time
import unicodedata
from collections import OrderedDict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import date
from typing import Any

from personal_assistant.adapters.momentum import UNPARSED_GENERIC, UNPARSED_MODEL_ERROR, UNPARSED_NO_MODEL
from personal_assistant.adapters.quick_writes import APP_NAMES, QuickUnavailable, QuickWrites

MAX_BODY = 16 * 1024
IDEMPOTENCY_TTL_S = 600.0
IDEMPOTENCY_MAX = 2000
LOCKS_MAX = 1024  # keys in flight at once
CAPS = {
    "title": 200,
    "text": 2000,
    "note": 1000,
    "org": 120,
    "category": 60,
    "request_id": 64,
}
RELATIONSHIP_MAX = 500  # the memory store's own limit
CRISIS_REPLY = "crisis"
HEALTH_REPLY = "Sent to Vitalis as a proposal. Nothing is saved until you confirm it in Vitalis."
HEALTH_HELD_REPLY = "Vitalis held this for review and made no proposal. Open Vitalis to see why."
DB_IDEMPOTENCY_TTL_S = (
    86400.0  # a request_id replayed within 24 h, even after a restart, returns the first result
)
FIXED_REPLIES = frozenset(
    {
        "Task added to the Planner.",
        "Note sent to the Planner. It becomes suggestions you review there.",
        "Note saved in the Planner.",
        "Reminder set in the Planner.",
        "Distraction logged in Focus Shield.",
        "Lead note added in Business Hub.",
        "Private note saved. It is not shared with the model.",
        HEALTH_REPLY,
        HEALTH_HELD_REPLY,
    }
)
FIXED_WARNINGS = frozenset({UNPARSED_NO_MODEL, UNPARSED_MODEL_ERROR, UNPARSED_GENERIC})
REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")
_BIDI = set("\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069\u200e\u200f\u061c")


class QuickError(Exception):
    def __init__(self, status: int, message: str, field: str | None = None) -> None:
        self.status, self.message, self.field = status, message, field
        super().__init__(message)


def clean(value: str, *, keep_newlines: bool = True) -> str:
    """Strip control, format and bidi characters (newline and tab kept for free text) and trim."""
    out = []
    for ch in value:
        if ch in "\n\t" and keep_newlines:
            out.append(ch if ch == "\n" else " ")
        elif ch in _BIDI or unicodedata.category(ch) in {"Cc", "Cf", "Cs", "Co", "Cn"}:
            continue
        else:
            out.append(ch)
    return "".join(out).strip()


def _text(
    data: dict[str, Any], name: str, *, cap: int, required: bool = True, single_line: bool = False
) -> str | None:
    raw = data.get(name)
    if raw is None:
        if required:
            raise QuickError(422, f"{name} is required", name)
        return None
    if not isinstance(raw, str):
        raise QuickError(422, f"{name} must be text", name)
    if len(raw) > cap * 4:  # refuse before cleaning a huge string
        raise QuickError(422, f"{name} must be at most {cap} characters", name)
    text = clean(raw, keep_newlines=not single_line)
    if single_line:
        text = " ".join(text.split())
    if required and not text:
        raise QuickError(422, f"{name} must not be empty", name)
    if len(text) > cap:
        raise QuickError(422, f"{name} must be at most {cap} characters", name)
    return text or None if not required else text


def _date(data: dict[str, Any], name: str) -> str | None:
    raw = data.get(name)
    if raw is None or raw == "":
        return None
    if not isinstance(raw, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
        raise QuickError(422, f"{name} must be a date like 2027-01-31", name)
    try:
        date.fromisoformat(raw)
    except ValueError:
        raise QuickError(422, f"{name} must be a real date like 2027-01-31", name) from None
    return raw


def _only(data: dict[str, Any], allowed: set[str]) -> None:
    for k in data:
        if k not in allowed:
            raise QuickError(
                422, "unknown field", str(k)[:40] if re.fullmatch(r"\w{1,40}", str(k)) else "body"
            )


def common(data: dict[str, Any]) -> str:
    """request_id check (needed before anything is done). confirm is checked separately, after the crisis gate."""
    rid = data.get("request_id")
    if not isinstance(rid, str) or not REQUEST_ID_RE.fullmatch(rid):
        raise QuickError(422, "request_id is required: 8 to 64 letters, digits, - or _", "request_id")
    return rid


def need_confirm(data: dict[str, Any]) -> None:
    if data.get("confirm") is not True:
        raise QuickError(422, "confirm must be true: the owner has to press the button", "confirm")


# ---------------------------------------------------------------------------------------------- idempotency
@dataclass
class _Entry:
    at: float
    digest: str
    result: dict[str, Any]


def body_digest(kind: str, parsed: dict[str, Any]) -> str:
    """HMAC-SHA256 of the parsed action (kind + fields) under the per-install key (`host_hash.key`, see llm_host): what
    a request_id is bound to. Kept in memory and in `quick_idempotency` for 24 h; never the text. Keyed:
    an unkeyed hash of a short note could be confirmed from a copied database by hashing guesses."""
    from personal_assistant import llm_host

    blob = json.dumps({"kind": kind, "p": parsed}, sort_keys=True, ensure_ascii=True, default=str)
    return hmac.new(llm_host._hash_key(), blob.encode(), hashlib.sha256).hexdigest()


DIGEST_SCHEME = (
    "k1:"  # stored digests carry the scheme: rows of an older (unkeyed) scheme are ignored, not compared
)


class Idempotency:
    """Same (kind, request_id) AND the same body within 10 minutes returns the first result; the same request_id with a
    different body is refused (409 `request_id_reused`), so a reused id can never return someone else's result or hide a
    new write. In memory only; holds results (ids and fixed replies) and body digests, never the user's text.

    Concurrent duplicates wait on a per-key lock instead of writing twice. The lock map holds only keys in flight: an
    entry is removed when its last holder leaves (success or failure), and at most LOCKS_MAX keys may be in flight
    (more get 429), so failing or abandoned requests cannot grow it."""

    def __init__(self, ttl: float = IDEMPOTENCY_TTL_S, *, conn: Any = None) -> None:
        """`conn`: the assistant database. When given, a finished result is also kept in `quick_idempotency` for 24 h
        (ids and fixed replies only, see `persistable`), so a client retry after a restart does not write twice (D-E5-4)."""
        self.ttl = ttl
        self.conn = conn
        self._done: dict[tuple[str, str], _Entry] = {}
        self._locks: OrderedDict[tuple[str, str], list[Any]] = OrderedDict()  # key -> [Lock, holders]

    def _prune(self) -> None:
        cut = time.monotonic() - self.ttl
        for k in [k for k, e in self._done.items() if e.at < cut]:
            del self._done[k]
        while len(self._done) > IDEMPOTENCY_MAX:
            del self._done[next(iter(self._done))]

    @asynccontextmanager
    async def hold(self, key: tuple[str, str]) -> AsyncIterator[None]:
        ent = self._locks.get(key)
        if ent is None:
            if len(self._locks) >= LOCKS_MAX:
                raise QuickError(429, "Too many actions are in progress. Try again in a moment.")
            ent = self._locks[key] = [asyncio.Lock(), 0]
        self._locks.move_to_end(key)
        ent[1] += 1
        try:
            async with ent[0]:
                yield
        finally:
            ent[1] -= 1
            if ent[1] <= 0 and self._locks.get(key) is ent:
                del self._locks[key]

    def get(self, key: tuple[str, str], digest: str) -> dict[str, Any] | None:
        """The earlier result for this key and body, None when there is none. Raises 409 for a different body."""
        self._prune()
        e = self._done.get(key)
        if e is None:
            stored = self._db_get(key)
            if stored is None:
                return None
            e = _Entry(time.monotonic(), stored[0], stored[1])
        if not hmac.compare_digest(e.digest, digest):
            raise QuickError(409, "request_id_reused")
        return dict(e.result, replayed=True)

    def put(self, key: tuple[str, str], digest: str, result: dict[str, Any]) -> None:
        self._done[key] = _Entry(time.monotonic(), digest, result)
        self._prune()
        self._db_put(key, digest, result)

    def _db_get(self, key: tuple[str, str]) -> tuple[str, dict[str, Any]] | None:
        if self.conn is None:
            return None
        try:
            row = self.conn.execute(
                "SELECT digest,result_json FROM quick_idempotency WHERE kind=? AND request_id=? AND created_utc>=?",
                (key[0], key[1], int(time.time() - DB_IDEMPOTENCY_TTL_S)),
            ).fetchone()
            if row is None or not str(row[0]).startswith(DIGEST_SCHEME):
                return None  # none, or a row of an older digest scheme: never a false 409
            res = json.loads(row[1])
            return (str(row[0])[len(DIGEST_SCHEME) :], res) if isinstance(res, dict) else None
        except Exception:  # noqa: BLE001 - no table (old db) or a locked db: behave as before, memory only
            return None

    def _db_put(self, key: tuple[str, str], digest: str, result: dict[str, Any]) -> None:
        if self.conn is None:
            return
        t = int(time.time())
        try:
            self.conn.execute(
                "DELETE FROM quick_idempotency WHERE created_utc<?", (t - int(DB_IDEMPOTENCY_TTL_S),)
            )
            self.conn.execute(
                "INSERT OR REPLACE INTO quick_idempotency(kind,request_id,digest,result_json,created_utc) VALUES(?,?,?,?,?)",
                (key[0], key[1], DIGEST_SCHEME + digest, json.dumps(persistable(result), sort_keys=True), t),
            )
        except Exception:  # noqa: BLE001, S110 - the write is done; failing to remember it must not turn it into an error
            pass


_PERSIST_ID = re.compile(r"^(?:\d{1,12}|[0-9A-Za-z_-]{1,64})$")
_PERSIST_LINK = re.compile(r"^https?://[A-Za-z0-9.:\[\]-]+(?:/[A-Za-z0-9._~/-]*)?$")


def persistable(result: dict[str, Any]) -> dict[str, Any]:
    """What may be kept on disk for a replay: ok, `*_id` values, a plain link with no query, and `message`/`reply` only when
    it is one of this module's fixed sentences. Anything else (and so any owner text) is dropped."""
    out: dict[str, Any] = {}
    for k, v in result.items():
        if k == "ok" and isinstance(v, bool):
            out[k] = v
        elif k.endswith("_id") and v is not None and _PERSIST_ID.fullmatch(str(v)):
            out[k] = v
        elif k == "link" and isinstance(v, str) and len(v) <= 300 and _PERSIST_LINK.fullmatch(v):
            out[k] = v
        elif k in ("message", "reply") and v in FIXED_REPLIES:
            out[k] = v
        elif k == "warning" and v in FIXED_WARNINGS:
            out[k] = v
    return out


# ---------------------------------------------------------------------------------------------- the actions
def parse_task(data: dict[str, Any]) -> dict[str, Any]:
    _only(data, {"title", "due", "request_id", "confirm"})
    return {"title": _text(data, "title", cap=CAPS["title"], single_line=True), "due": _date(data, "due")}


def parse_note(data: dict[str, Any]) -> dict[str, Any]:
    _only(data, {"text", "request_id", "confirm"})
    return {"text": _text(data, "text", cap=CAPS["text"])}


def parse_reminder(data: dict[str, Any]) -> dict[str, Any]:
    """text + when (local "YYYY-MM-DDTHH:MM", a space is accepted). The time must be in the future (user's zone)."""
    from datetime import datetime

    from personal_assistant.config import user_tz

    _only(data, {"text", "when", "request_id", "confirm"})
    text = _text(data, "text", cap=CAPS["title"], single_line=True)
    raw = data.get("when")
    if not isinstance(raw, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}", raw.strip()):
        raise QuickError(422, "when must be a local date and time like 2027-01-31T09:30", "when")
    when = raw.strip().replace(" ", "T")
    try:
        at = datetime.fromisoformat(when).replace(tzinfo=user_tz())
    except ValueError:
        raise QuickError(422, "when must be a real date and time", "when") from None
    if at <= datetime.now(user_tz()):
        raise QuickError(422, "That time has already passed. Give a future date and time.", "when")
    return {"text": text, "when": when}


def parse_focus(data: dict[str, Any]) -> dict[str, Any]:
    _only(data, {"kind", "note", "minutes", "category", "request_id", "confirm"})
    kind = data.get("kind")
    if kind not in ("distraction", "win"):
        raise QuickError(422, "kind must be distraction or win", "kind")
    minutes = data.get("minutes", 5)
    if isinstance(minutes, bool) or not isinstance(minutes, int) or not 1 <= minutes <= 600:
        raise QuickError(422, "minutes must be a whole number from 1 to 600", "minutes")
    return {
        "kind": kind,
        "note": _text(data, "note", cap=200, required=False, single_line=True),
        "minutes": minutes,
        "category": _text(data, "category", cap=CAPS["category"], required=False, single_line=True),
    }


def parse_lead(data: dict[str, Any]) -> dict[str, Any]:
    _only(data, {"org", "note", "next_followup", "request_id", "confirm"})
    return {
        "org": _text(data, "org", cap=CAPS["org"], single_line=True),
        "note": _text(data, "note", cap=CAPS["note"]),
        "next_followup": _date(data, "next_followup"),
    }


def parse_health(data: dict[str, Any]) -> dict[str, Any]:
    _only(data, {"text", "request_id", "confirm"})
    return {"text": _text(data, "text", cap=CAPS["text"])}


def parse_relationship(data: dict[str, Any]) -> dict[str, Any]:
    _only(data, {"text", "request_id", "confirm"})
    return {"text": _text(data, "text", cap=RELATIONSHIP_MAX)}


def crisis_card(text: str) -> dict[str, Any] | None:
    """The same deterministic gate the chat path uses (agent/crisis.py): the card, else the gentle check (the
    quick actions used to consult the card tier only). None when the text is fine."""
    from personal_assistant.agent.crisis import check_crisis_or_gentle

    card = check_crisis_or_gentle(text)
    return None if card is None else card.model_dump()


def crisis_card_for(parsed: dict[str, Any]) -> dict[str, Any] | None:
    """The crisis check over EVERY free-text field of a parsed quick action (title, text, note, org, category), each on
    its own and all together (review M3: not only the health action)."""
    texts = [v for v in parsed.values() if isinstance(v, str) and v]
    for t in [*texts, " ".join(texts)] if len(texts) > 1 else texts:
        card = crisis_card(t)
        if card is not None:
            return card
    return None


def crisis_card_raw(data: dict[str, Any]) -> dict[str, Any] | None:
    """The crisis check over the RAW text fields of a body the parser refused (a title over its cap, a bad
    date next to a note). Each field is read through a bounded excerpt (agent/crisis.py `long_excerpt`); the request id
    is not text. None when nothing fires: the parser's own error stands."""
    from personal_assistant.agent.crisis import long_excerpt

    for name, value in data.items():
        if name == "request_id" or not isinstance(value, str) or not value:
            continue
        excerpt = long_excerpt(value[: MAX_BODY * 4])
        if excerpt is not None:
            return crisis_card(excerpt)
    return None


def _unavailable(e: QuickUnavailable) -> QuickError:
    return QuickError(503, e.message)


async def do_task(w: QuickWrites, p: dict[str, Any], rid: str) -> dict[str, Any]:
    try:
        r = await w.add_task(p["title"], p["due"])
    except QuickUnavailable as e:
        raise _unavailable(e) from None
    return {"ok": True, "message": "Task added to the Planner.", "task_id": r["id"]}


async def do_note(w: QuickWrites, p: dict[str, Any], rid: str) -> dict[str, Any]:
    try:
        r = await w.capture_note(p["text"])
    except QuickUnavailable as e:
        raise _unavailable(e) from None
    if r.get("warning"):  # saved, but the Planner could not structure it (no model): ok with a plain warning
        return {
            "ok": True,
            "message": "Note saved in the Planner.",
            "warning": r["warning"],
            "capture_id": r["id"],
        }
    return {
        "ok": True,
        "message": "Note sent to the Planner. It becomes suggestions you review there.",
        "capture_id": r["id"],
    }


async def do_reminder(w: QuickWrites, p: dict[str, Any], rid: str) -> dict[str, Any]:
    """The user's button press is the approval (the same CONFIRM tier as the momentum.add_reminder tool in chat)."""
    try:
        r = await w.add_reminder(p["text"], p["when"])
    except QuickUnavailable as e:
        raise _unavailable(e) from None
    day, _, clock = p["when"].partition("T")
    return {
        "ok": True,
        "message": "Reminder set in the Planner.",
        "when": f"{day} {clock}",
        "reminder_id": r["id"],
    }


async def do_focus(w: QuickWrites, p: dict[str, Any], rid: str) -> dict[str, Any]:
    if p["kind"] == "win":
        raise QuickError(
            501,
            "not supported: Focus Shield's assistant API has no win log, only distraction logs.",
            "kind",
        )
    try:
        body: dict[str, Any] = {"minutes": p["minutes"]}
        if p["category"]:
            body["category_name"] = p["category"]
        else:
            cats = await w.categories()
            if len(cats) != 1 or not isinstance(cats[0].get("id"), int):
                names = ", ".join(str(c.get("name", ""))[:40] for c in cats[:8]) or "none found"
                raise QuickError(422, f"category is required (Focus Shield has: {names})", "category")
            body["category_id"] = cats[0]["id"]
        if p["note"]:
            body["note"] = p["note"]
        r = await w.log_distraction(body, rid)
    except QuickUnavailable as e:
        raise _unavailable(e) from None
    return {"ok": True, "message": "Distraction logged in Focus Shield.", "log_id": r["id"]}


async def do_lead(w: QuickWrites, p: dict[str, Any], rid: str) -> dict[str, Any]:
    try:
        orgs = await w.open_deal_orgs()
        want = p["org"].casefold()
        hits = {i for i, n in orgs.items() if n.casefold() == want}
        if len(hits) != 1:
            why = "has no open deal in Business Hub" if not hits else "matches more than one organisation"
            raise QuickError(
                422,
                f"org {why}: Business Hub's assistant API can only add notes to organisations that have an open deal",
                "org",
            )
        org_id = next(iter(hits))
        note = await w.lead_note(org_id, p["note"], rid)
        out: dict[str, Any] = {
            "ok": True,
            "message": "Lead note added in Business Hub.",
            "interaction_id": note["id"],
        }
        if p["next_followup"]:
            try:
                t = await w.lead_followup(org_id, orgs[org_id], p["next_followup"], rid)
                out["followup_task_id"] = t["id"]
            except QuickUnavailable as e:
                raise QuickError(
                    503,
                    "The note was saved, but the follow-up task was not: "
                    + e.message
                    + " Press again to finish it.",
                ) from None
        return out
    except QuickUnavailable as e:
        raise _unavailable(e) from None


async def do_health(w: QuickWrites, p: dict[str, Any], rid: str) -> dict[str, Any]:
    try:
        r = await w.health_proposal(p["text"])
    except QuickUnavailable as e:
        raise _unavailable(e) from None
    return {
        "ok": True,
        "reply": HEALTH_HELD_REPLY if r["held"] else HEALTH_REPLY,
        "proposal_id": r["proposal_id"],
        "link": r["link"],
    }


async def store_relationship(memory: Any, p: dict[str, Any]) -> dict[str, Any]:
    item = await memory.create(p["text"], kind="fact", origin="user")
    try:
        memory.set_category(item.id, "relationship")
    except Exception:
        await memory.delete(item.id)
        raise QuickError(500, "The note could not be filed as private, so it was not kept.") from None
    return {
        "ok": True,
        "message": "Private note saved. It is not shared with the model.",
        "memory_id": item.id,
    }


# ---------------------------------------------------------------------------------------------- overview
SECTION_TIMEOUT_S = 5.0


def _ok(data: Any) -> dict[str, Any]:
    return {"status": "ok", "data": data}


def _down(reason: str) -> dict[str, Any]:
    return {"status": "unavailable", "reason": reason[:200]}


async def _section(coro: Any) -> dict[str, Any]:
    try:
        return _ok(await asyncio.wait_for(coro, SECTION_TIMEOUT_S))
    except QuickUnavailable as e:
        return _down(e.message)
    except TimeoutError:
        return _down("did not answer in time")
    except Exception as e:  # noqa: BLE001 - one app must never fail the whole page
        from personal_assistant.adapters.base import plain_reason

        return _down(plain_reason(str(e), "app") if str(e) else "not available right now")


async def build_overview(
    request_state: Any, cfgs: dict[str, Any] | None = None, transports: Any = None
) -> dict[str, Any]:
    from personal_assistant.adapters.balance import BalanceAdapter
    from personal_assistant.adapters.base import source_cfgs
    from personal_assistant.adapters.business_hub import BusinessHubAdapter
    from personal_assistant.adapters.focus_shield import FocusShieldAdapter
    from personal_assistant.adapters.momentum import MomentumAdapter
    from personal_assistant.adapters.vitalis import VitalisAdapter
    from personal_assistant.console import get_supervisor

    cfgs = cfgs or source_cfgs()
    tr = transports or {}
    mom = MomentumAdapter(cfgs["momentum"], transport=tr.get("momentum"))
    vit = VitalisAdapter(cfgs["vitalis"], transport=tr.get("vitalis"))
    fh = BusinessHubAdapter(cfgs["business_hub"], transport=tr.get("business_hub"))
    fg = FocusShieldAdapter(cfgs["focus_shield"], transport=tr.get("focus_shield"))
    bal = BalanceAdapter(cfgs["momentum"], transport=tr.get("momentum"), health_first=False)

    async def tasks() -> dict[str, Any]:
        rows = await mom.deadlines(days=0, include_overdue=True, limit=30)
        out = [
            {k: r.get(k) for k in ("id", "title", "due_date", "due_time", "priority", "overdue")}
            for r in rows
            if r.get("kind") == "task"
        ]
        return {"tasks": out}

    async def reminders() -> dict[str, Any]:
        rows = await mom.reminders()
        return {"reminders": [{k: r.get(k) for k in ("id", "title", "due_utc", "status")} for r in rows]}

    async def health() -> dict[str, Any]:  # counts only: titles never leave this function
        t = await vit.today()
        return {
            "unread_notifications": len(t.get("notifications", [])),
            "due_reminders": len(t.get("due_reminders", [])),
            "proposals_pending": int(t.get("proposals_pending", 0)),
        }

    async def balance() -> dict[str, Any]:
        rep = await bal.snapshot()
        if not rep.available or rep.week is None:
            raise QuickUnavailable("momentum", "down", rep.reason or "Balance is not available.")
        groups: dict[str, list[dict[str, Any]]] = {"personal_life": [], "love_life": [], "startup": []}
        gmap = {
            "body": "personal_life",
            "rest": "personal_life",
            "relationship": "love_life",
            "startup": "startup",
        }
        for r in rep.week.rows:
            groups[gmap.get(r.area, "personal_life")].append(
                {
                    "label": r.label,
                    "done": r.done,
                    "target": r.target,
                    "planned": r.planned,
                    "met": r.met,
                    "available": r.available,
                }  # fmt: skip
            )
        return {"areas": groups, "days_left": rep.week.days_left, "warning": rep.week.warning}

    async def pipeline() -> dict[str, Any]:
        p = await fh.pipeline()
        keep = ("stages", "open_deals", "outreach", "followups_due", "stale_deals", "deadlines_14d")
        return {k: p.get(k) for k in keep}

    async def focus() -> dict[str, Any]:
        cats = await fg.categories()
        return {
            "categories": len(cats),
            "over_limit": sum(1 for c in cats if c.get("over")),
            "minutes_today": sum(int(c.get("today_min") or 0) for c in cats),
        }

    async def services() -> dict[str, Any]:
        sup = get_supervisor(request_state)
        states = await asyncio.to_thread(sup.status, "all")
        rows = []
        for st in states:
            try:
                title = sup.registry.get(st.id).title
            except Exception:  # noqa: BLE001
                title = st.id
            rows.append(
                {"id": st.id, "title": title, "state": "running" if st.id == "assistant" else st.state}
            )
        return {"services": rows}

    names = ["tasks", "reminders", "health", "balance", "pipeline", "focus", "service_state"]
    results = await asyncio.gather(
        _section(tasks()), _section(reminders()), _section(health()), _section(balance()),
        _section(pipeline()), _section(focus()), _section(services()),
    )  # fmt: skip
    out: dict[str, Any] = {"generated_utc": int(time.time())}
    out.update(dict(zip(names, results, strict=True)))
    return out


__all__ = ["APP_NAMES", "QuickError", "Idempotency", "body_digest", "build_overview", "crisis_card_for"]
