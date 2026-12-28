"""daybook adapter (port 8769): the life logger's loopback JSON API, v1 (tested against daybook 0a13617).

Bearer token from `<data dir>/daybook/assistant_token` (mode 0600), `Idempotency-Key` on every write. Daybook is the
system of record: it extracts with rules, normalises, routes and stores. The utterance text goes only to the two
routes that store nothing (`/extract`, `/normalise`); writes carry `utterance: {sha256, length}` only.

Everything that comes back is treated as untrusted: entries are re-validated here (`clean_entry`) so a buggy or
hostile daybook cannot put an unknown type, a free-text field or an out-of-band number into a read-back.
"""

from __future__ import annotations

import re
from typing import Any

import httpx

from personal_assistant.adapters.base import JsonApi, SourceCfg, SourceUnavailable

__all__ = [
    "APPROVALS",
    "CATEGORIES",
    "TARGETS",
    "TYPES",
    "DaybookAdapter",
    "clean_entry",
]

API_VERSION = 1
TIMEOUT_S = 6.0
ENTRIES_MAX = 2000  # entries kept from one read

# section 3 of the design: the closed type enum (unknown types are rejected, never stored or read back)
TYPES = frozenset(
    {
        "work.deep", "work.meeting", "work.other", "work.total",
        "exercise.gym", "exercise.run", "exercise.walk", "exercise.cycle", "exercise.swim", "exercise.yoga",
        "exercise.sport", "exercise.none",
        "food.meal", "food.junk", "food.sugar", "food.skipped_meal",
        "drink.water", "drink.alcohol", "drink.caffeine",
        "sleep.duration", "sleep.bedtime", "sleep.wake", "sleep.quality",
        "mood", "energy",
        "health.symptom", "health.measurement", "health.weight", "health.med",
        "rel.partner_time", "rel.family_time", "rel.friends_time", "rel.conflict",
        "habit.screen_time", "habit.meditation", "habit.reading", "habit.journal", "habit.custom", "habit.smoking",
        "startup.action", "spend", "note",
    }
)  # fmt: skip
UNITS = frozenset(
    {
        "min",
        "km",
        "steps",
        "count",
        "drinks",
        "cups",
        "l",
        "glasses",
        "kg",
        "inr",
        "bpm",
        "rating",
        "mg/dl",
        "f",
    }
)
CATEGORIES = frozenset({"general", "health", "relationship", "finance"})
APPROVALS = frozenset({"A", "PHYSICAL"})
TARGETS = frozenset({"daybook", "planner_balance", "focus_shield", "vitalis", "business_hub"})
PROJECTIONS = frozenset({"write", "none", "skip_no_backdate", "skip_too_old"})
# attrs a read-back may use; anything else from daybook is dropped
ATTR_KEYS = frozenset(
    {
        "slot", "quality", "item", "app", "topic", "focus", "label", "contact", "start", "end", "cumulative",
        "derived", "nap", "vague", "approx", "range_max", "at", "part", "word", "kind", "name", "planned",
        "minutes", "symptom", "what", "activity", "systolic", "diastolic",
    }
)  # fmt: skip
_ID = re.compile(r"\A[A-Za-z0-9_-]{1,64}\Z")
_DATE = re.compile(r"\A\d{4}-\d{2}-\d{2}\Z")
_CTRL = re.compile(r"[\x00-\x1f\x7f<>`]")


def _short(v: Any, limit: int = 60) -> str | None:
    if not isinstance(v, str):
        return None
    t = _CTRL.sub(" ", v).strip()
    return t[:limit] or None


def _num(v: Any) -> float | int | None:
    if isinstance(v, bool) or not isinstance(v, int | float):
        return None
    if v != v or v in (float("inf"), float("-inf")) or abs(v) > 1_000_000:
        return None
    return int(v) if float(v).is_integer() else round(float(v), 2)


def clean_entry(e: Any) -> dict[str, Any] | None:
    """One entry (draft or live) from daybook, re-validated. None when it is not usable (it is then never shown)."""
    if not isinstance(e, dict):
        return None
    t, d = e.get("type"), e.get("date")
    if t not in TYPES or not isinstance(d, str) or not _DATE.match(d):
        return None
    eid = e.get("id")
    if eid is not None and (not isinstance(eid, str) or not _ID.match(eid)):
        return None
    unit = e.get("unit") if e.get("unit") in UNITS else None
    qty = _num(e.get("qty"))
    raw_attrs = e.get("attrs")
    attrs_in: dict[str, Any] = raw_attrs if isinstance(raw_attrs, dict) else {}
    attrs: dict[str, Any] = {}
    for k, v in list(attrs_in.items())[:30]:
        if k not in ATTR_KEYS:
            continue
        if isinstance(v, bool) or v is None:
            attrs[k] = v
        elif isinstance(v, int | float):
            n = _num(v)
            if n is not None:
                attrs[k] = n
        else:
            s = _short(v)
            if s is not None:
                attrs[k] = s
    at = e.get("at") if isinstance(e.get("at"), str) and re.fullmatch(r"\d\d:\d\d", e["at"]) else None
    if at and "at" not in attrs:
        attrs["at"] = at
    if e.get("part") in ("morning", "afternoon", "evening", "night") and "part" not in attrs:
        attrs["part"] = e["part"]
    out: dict[str, Any] = {
        "id": eid,
        "type": t,
        "date": d,
        "qty": qty,
        "unit": unit if qty is not None else None,
        "attrs": attrs,
        "category": e.get("category") if e.get("category") in CATEGORIES else "health",  # unknown: strictest
        "approval": e.get("approval") if e.get("approval") in APPROVALS else "PHYSICAL",
        "target": e.get("target") if e.get("target") in TARGETS else "daybook",
        "projection": e.get("projection") if e.get("projection") in PROJECTIONS else "none",
        "polarity": e.get("polarity") if e.get("polarity") in ("good", "bad", "neutral") else "neutral",
        "status": e.get("status")
        if e.get("status") in ("draft", "live", "superseded", "deleted", "expired")
        else "draft",
        "copy_needs_click": e.get("copy_needs_click") is True
        or (e.get("target") == "vitalis" and e.get("category") != "health"),
        "duplicate": e.get("duplicate") is True,
        "source": e.get("source") if e.get("source") in ("rules", "model", "owner_edit") else "rules",
    }
    if out["category"] != "health" and (
        out["type"].split(".")[0] in ("food", "drink", "sleep", "health", "mood", "energy")
        or out["type"] == "habit.smoking"
    ):
        out["category"] = "health"  # never downgraded by the server: the type decides at least this much
    if out["category"] == "health":
        out["approval"] = "PHYSICAL"
    bid = e.get("batch_id")
    if isinstance(bid, str) and _ID.match(bid):
        out["batch_id"] = bid  # the save it belongs to: what the Log page's undo takes back
    sup = e.get("supersedes")
    if isinstance(sup, dict):
        old = clean_entry({**sup, "category": out["category"]})
        if old is not None:
            out["supersedes"] = {k: old[k] for k in ("id", "type", "date", "qty", "unit")}
    return out


class DaybookAdapter:
    def __init__(
        self, cfg: SourceCfg | None = None, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self.cfg = cfg or SourceCfg.default("daybook")
        self.api = JsonApi(self.cfg.url, self.cfg.write_token_file, transport, timeout=TIMEOUT_S)

    async def _req(self, method: str, path: str, **kw: Any) -> dict[str, Any]:
        res = await self.api.request(method, path, **kw)
        if not isinstance(res, dict):
            raise SourceUnavailable("daybook answered in an unexpected shape")
        return res

    async def _write(self, path: str, body: dict[str, Any], key: str) -> dict[str, Any]:
        return await self._req("POST", path, json=body, headers={"Idempotency-Key": _safe_key(key)})

    # ---- reads
    async def health(self) -> dict[str, Any]:
        return await self._req("GET", "/api/v1/health", auth=False)

    async def status(self) -> dict[str, Any]:
        return await self._req("GET", "/api/status")

    async def up(self) -> bool:
        try:
            h = await self.health()
        except SourceUnavailable:
            return False
        return h.get("ok") is True and h.get("api_version") == API_VERSION

    async def extract(
        self, text: str, now: str, tz: str, channel: str, prior: list[dict[str, Any]] | None = None,
        accept_guess: bool = False,
    ) -> dict[str, Any]:  # fmt: skip
        """Rules only; stores nothing. The one route (with /normalise) that sees the utterance text. `prior`: the
        entries a correction may refer to (ids, types, dates and amounts only)."""
        body: dict[str, Any] = {"text": text, "now": now, "tz": tz, "channel": channel}
        if prior is not None:
            body["prior"] = [
                {k: e.get(k) for k in ("id", "type", "date", "qty", "unit", "attrs")} for e in prior[-40:]
            ]
        if accept_guess:  # the user said yes to a clarify question that carried daybook's own guess
            body["accept_guess"] = True
        return await self._req("POST", "/api/v1/extract", json=body)

    async def normalise(
        self, text: str, now: str, tz: str, candidates: list[dict[str, Any]]
    ) -> dict[str, Any]:
        body = {"text": text, "now": now, "tz": tz, "candidates": candidates[:12]}
        return await self._req("POST", "/api/v1/normalise", json=body)

    async def get_batch(self, batch_id: str) -> dict[str, Any]:
        return await self._req("GET", f"/api/v1/batches/{_safe_id(batch_id)}")

    async def entries(self, frm: str, to: str, types: list[str] | None = None) -> list[dict[str, Any]]:
        return (await self.entries_page(frm, to, types))[0]

    async def entries_page(
        self, frm: str, to: str, types: list[str] | None = None
    ) -> tuple[list[dict[str, Any]], bool]:
        """(live entries, oldest day first; whether some were cut). A cut drops the oldest: daybook lists by day."""
        params: dict[str, Any] = {"from": frm, "to": to}
        if types:
            params["types"] = ",".join(t for t in types if t in TYPES)
        res = await self._req("GET", "/api/v1/entries", params=params)
        raw = res.get("entries")
        items: list[Any] = raw if isinstance(raw, list) else []
        kept = [c for c in (clean_entry(x) for x in items[-ENTRIES_MAX:]) if c is not None]
        return kept, len(items) > ENTRIES_MAX

    async def query(self, q: dict[str, Any]) -> dict[str, Any]:
        """A structured query ({metric, type, from, to, unit, where, ranges} or {metric: multi, parts})."""
        import json as _json

        return await self._req("GET", "/api/v1/query", params={"q": _json.dumps(q, separators=(",", ":"))})

    async def scorecard(self, week_of: str | None = None) -> dict[str, Any]:
        return await self._req("GET", "/api/v1/scorecard", params={"week_of": week_of} if week_of else None)

    async def heatmap(self, rows: list[str], weeks: int = 12) -> dict[str, Any]:
        params: dict[str, Any] = {"weeks": int(weeks)}
        if rows:
            params["rows"] = ",".join(rows)
        return await self._req("GET", "/api/v1/heatmap", params=params)

    async def rules(self) -> list[dict[str, Any]]:
        res = await self._req("GET", "/api/v1/rules")
        return [r for r in (res.get("rules") or []) if isinstance(r, dict)][:100]

    async def outbox(
        self, state: str = "pending", target: str | None = None, limit: int = 50
    ) -> list[dict[str, Any]]:
        params: dict[str, Any] = {"state": state, "limit": int(limit)}
        if target:
            params["target"] = target
        res = await self._req("GET", "/api/v1/outbox", params=params)
        return [p for p in (res.get("items") or []) if isinstance(p, dict)][:200]

    # ---- writes (Idempotency-Key on every one)
    async def create_batch(
        self, drafts: list[dict[str, Any]], *, now: str, tz: str, utterance: dict[str, Any] | None, channel: str,
        key: str,
    ) -> dict[str, Any]:  # fmt: skip
        u = utterance if isinstance(utterance, dict) else {}
        body = {
            "drafts": drafts[:40],
            "now": now,
            "tz": tz,
            "channel": channel,
            "utterance": {"sha256": u.get("sha256"), "length": u.get("length")} if u.get("sha256") else None,
        }
        return await self._write("/api/v1/batches", body, key)

    async def commit(
        self, batch_id: str, channel: str, key: str, entry_ids: list[str] | None = None
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"channel": channel}
        if entry_ids is not None:
            body["entry_ids"] = [_safe_id(i) for i in entry_ids]
        return await self._write(f"/api/v1/batches/{_safe_id(batch_id)}/commit", body, key)

    async def supersede(
        self, entry_id: str, changes: dict[str, Any], channel: str, key: str, now: str | None = None
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"changes": changes, "channel": channel}
        if now:
            body["now"] = now
        return await self._write(f"/api/v1/entries/{_safe_id(entry_id)}/supersede", body, key)

    async def undo(self, batch_id: str, key: str) -> dict[str, Any]:
        """Undo a committed batch (7 days) or cancel a draft one."""
        return await self._write(f"/api/v1/batches/{_safe_id(batch_id)}/undo", {}, key)

    async def ack(
        self, pid: str, state: str, key: str, target_ref: str | None = None, reason: str | None = None
    ) -> dict[str, Any]:
        body: dict[str, Any] = {"state": state}
        if target_ref:
            body["target_ref"] = str(target_ref)[:128]
        if reason:
            body["reason"] = str(reason)[:64]
        return await self._write(f"/api/v1/outbox/{_safe_id(pid)}/ack", body, key)


_KEY = re.compile(r"\A[A-Za-z0-9_-]{8,128}\Z")


def _safe_key(v: str) -> str:
    if not _KEY.match(v):
        import hashlib

        return hashlib.sha256(v.encode()).hexdigest()[:40]  # a valid key, stable for the same input
    return v


def _safe_id(v: str) -> str:
    if not isinstance(v, str) or not _ID.match(v):
        raise SourceUnavailable("daybook id is not valid")
    return v
