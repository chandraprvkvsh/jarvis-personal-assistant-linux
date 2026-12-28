"""Per-category consent for sending stored context to a model.

Categories: health, relationship, startup, finance, general. Health and relationship default to DENY; the others keep
today's behaviour (allowed). Consent is checked on top of the existing source policies (share_with_llm) and the
withheld-from-model rule: it can only withhold more, never release what those already hold back.

A denied item is replaced by a neutral placeholder (it is not silently dropped) and the model-visibility audit notes it.
No model tool can read or change consent: it is changed only from the CLI (`pa consent set`, `pa advice ...`) or the
user's own settings page, the same way as the kill switch. Health and relationship can be ALLOWED only through Advice
setup (`advice_setup.apply_setup`: `pa advice setup`, /settings/advice, the first-run wizard, or `pa consent set ... allow
--confirm <host>`, which calls the same grant); `ConsentStore.set` can only deny them. One stored value for all of them.

Host binding: the stored value is `{"cats": {...}, "host": "<host_id>", "granted_utc": "..."}`. Health and relationship
are effective only while the stored host equals `llm_host.current` (the model the app is talking to now). An old flat
`{"health": true, ...}` value reads as UNBOUND: general/startup/finance keep their values, health and relationship are
denied until `pa advice setup` binds them to a host. `get_all` is the single place that computes this.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable
from datetime import UTC, datetime
from typing import Any

from personal_assistant import llm_host
from personal_assistant.contracts.tools import DataClass, ToolSpec
from personal_assistant.data.db import audit, now
from personal_assistant.security import model_audit

__all__ = [
    "BOUND",
    "CATEGORIES",
    "DEFAULTS",
    "LOCAL_HOSTS",
    "PLACEHOLDER",
    "PURPOSES",
    "ConsentStore",
    "category_for_source",
    "category_for_tool",
    "ITEM_LEVEL_SOURCES",
    "UNCLASSIFIED",
    "profile_section_category",
    "withheld_notice",
    "encode_cats",
    "decode_cats",
]

CATEGORIES = ("health", "relationship", "startup", "finance", "general")
# Written by the model or taken from a conversation, and not yet tagged by a human. Always denied: it is not in
# CATEGORIES, so it cannot be set, tagged-as or allowed (an unknown category is denied).
UNCLASSIFIED = "unclassified"
DEFAULTS: dict[str, bool] = {
    "health": False,
    "relationship": False,
    "startup": True,
    "finance": True,
    "general": True,
}
# Categories whose grant is tied to one model host (the ones that can cross the LAN as personal text).
BOUND = ("health", "relationship")
KEY = "consent"
# Purposes (not data categories): what the user's OWN new words may be sent to the model for. Host-bound like health and
# relationship, default OFF, granted only by Advice setup (`pa advice setup --purposes`, /settings/advice), never by a
# tool, the router or chat. "log_structuring": one new life-log utterance, alone, segmented by the model.
# "private_details" (their data may go to their own local model): the advice answer may be
# built from the health and relationship entries themselves, not only from counts. Only for a category that is allowed
# too, and only while the model is on this computer or a private LAN address (`details`).
PURPOSES = ("log_structuring", "private_details")
LOCAL_HOSTS = ("loopback", "lan")
PLACEHOLDER = "[withheld: this stored item is not shared with the model]"


def withheld_notice(counts: dict[str, int], noun: str = "memories") -> str:
    """Neutral, truthful line for "items exist but your privacy settings hold them back". Category names and counts only:
    never text, never ids. Empty when nothing is withheld."""
    counts = {k: n for k, n in counts.items() if n > 0}
    if not counts:
        return ""
    total = sum(counts.values())
    cats = ", ".join(sorted(counts))
    text = f"Some {noun} are withheld by your privacy settings ({total} hidden, categories: {cats})."
    if any(c not in BOUND for c in counts):  # name only the switch that can really allow them
        text += " You can allow this category with `pa consent set`."
    if any(c in counts for c in BOUND):
        text += (
            " Health and relationship items are allowed only with `pa advice setup` (or the Advice mode page), which ties"
            " them to one model host."
        )
    if UNCLASSIFIED in counts:
        text += " Unclassified items are released one by one with `pa consent tag`."
    return text


# Sibling app / tool source -> category. Edit here when a source's content changes character.
SOURCE_CATEGORY: dict[str, str] = {
    "vitalis": "health",
    "wellbeing": "health",
    "daybook": "health",  # the cautious default for raw entries; the query tool filters per entry type
    "business_hub": "startup",
    "momentum": "general",
    "focus_shield": "general",
    "notes": "general",
    "web": "general",
    "desktop": "general",
    "models": "general",
    "voicelog": "general",
    "tracefence": "general",
    "console": "general",
    "time": "general",
    "queue": "general",
}
# Gated per item inside the tool (memory items carry their own category, ops cards map through CARD_SOURCES).
ITEM_LEVEL_SOURCES = {"memory", "ops", "balance"}  # balance rows carry their own area category


def category_for_source(source: str | None) -> str:
    return SOURCE_CATEGORY.get(source or "", "general")


def profile_section_category(section: str) -> str:
    """momentum profile sections: how the user feels day to day is health; the rest follows the source (general)."""
    return "health" if section == "energy" else category_for_source("momentum")


def category_for_tool(spec: ToolSpec) -> str:
    if spec.data_class in (DataClass.HEALTH, DataClass.MENTAL_HEALTH):
        return "health"
    return category_for_source(spec.source)


def encode_cats(cats: Iterable[str]) -> str | None:
    """Categories of stored context a stored message was built from (for replay checks); None when there were none."""
    uniq = sorted({c for c in cats if c})
    return json.dumps(uniq) if uniq else None


def decode_cats(raw: str | None) -> list[str]:
    if not raw:
        return []
    try:
        val = json.loads(raw)
    except ValueError:
        return [UNCLASSIFIED]  # unreadable tag: treat as the strictest category rather than as untagged
    return [str(c) for c in val] if isinstance(val, list) else [UNCLASSIFIED]


class _Live:
    """Marker for "the live model host" (`llm_host.current()`), distinct from an explicit None (no model)."""


LIVE = _Live()


class ConsentStore:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn

    # ---- stored value (raw) and effective value

    def stored(self) -> tuple[dict[str, bool], str | None, str | None]:
        """(cats, host, granted_utc) exactly as stored, before the host check. Reads the old flat dict too (host None).
        Unreadable or missing: defaults, no host."""
        cats = dict(DEFAULTS)
        row = self.conn.execute("SELECT value_json FROM settings WHERE key=?", (KEY,)).fetchone()
        if row is None:
            return cats, None, None
        try:
            raw = json.loads(row["value_json"])
        except ValueError:
            return cats, None, None
        if not isinstance(raw, dict):
            return cats, None, None
        host: str | None = None
        granted: str | None = None
        if isinstance(raw.get("cats"), dict):
            src = raw["cats"]
            h, g = raw.get("host"), raw.get("granted_utc")
            host = h if isinstance(h, str) and h else None
            granted = g if isinstance(g, str) else None
        else:
            src = raw  # legacy flat dict: no host, so health and relationship are unbound
        for cat in CATEGORIES:
            if isinstance(src.get(cat), bool):
                cats[cat] = src[cat]
        return cats, host, granted

    def get_all(self, *, host: str | None | _Live = LIVE) -> dict[str, bool]:
        """Effective consent. The ONE place the host binding is applied: health and relationship are denied unless the
        stored host is the model host in use right now (and one exists). `host` lets a read-only view (`pa doctor`) ask
        "what would hold for this host" without touching the process-level value; everything else uses the live host."""
        out, host_stored, _ = self.stored()
        cur = llm_host.current() if isinstance(host, _Live) else host
        host = host_stored
        if host is None or cur is None or host != cur:
            for cat in BOUND:
                out[cat] = False
        return out

    def advice_state(self, *, host: str | None | _Live = LIVE) -> dict[str, Any]:
        """Read-only summary for the badge, the status API, `pa advice show` and `pa doctor`. Never contains the address.
        `host` as in `get_all` (default: the live host)."""
        live = isinstance(host, _Live)
        cur = llm_host.current() if isinstance(host, _Live) else host
        cats, host, granted = self.stored()
        eff = self.get_all(host=cur)
        wanted = any(cats[c] for c in BOUND)
        if cur is None:
            reason = "no_model" if wanted or host else "not_set_up"
        elif host is None:
            reason = "unbound" if wanted else "not_set_up"
        elif host != cur:
            reason = "moved"
        else:
            reason = "ok"
        return {
            "effective": eff,
            "stored": cats,
            "bound": host is not None,
            "host_class": (llm_host.current_class() or "none") if live else llm_host.host_class(cur),
            "stored_host_class": llm_host.host_class(host),
            "reason": reason,
            "needs_setup": wanted and reason in {"moved", "unbound", "no_model"},
            "granted_utc": granted,
        }

    def allowed(self, category: str) -> bool:
        """Unknown categories are denied."""
        return self.get_all().get(category, False)

    def purposes_stored(self) -> dict[str, bool]:
        """Stored purposes before the host check (all False when missing or unreadable)."""
        out = dict.fromkeys(PURPOSES, False)
        row = self.conn.execute("SELECT value_json FROM settings WHERE key=?", (KEY,)).fetchone()
        try:
            raw = json.loads(row["value_json"]) if row is not None else {}
        except ValueError:
            return out
        src = raw.get("purposes") if isinstance(raw, dict) else None
        if isinstance(src, dict):
            for p in PURPOSES:
                out[p] = src.get(p) is True
        return out

    def purpose_allowed(self, purpose: str, *, host: str | None | _Live = LIVE) -> bool:
        """A purpose is effective only while the stored host is the model host in use now (as health is)."""
        if purpose not in PURPOSES:
            return False
        _cats, stored_host, _g = self.stored()
        cur = llm_host.current() if isinstance(host, _Live) else host
        if stored_host is None or cur is None or stored_host != cur:
            return False
        if purpose == "private_details" and llm_host.host_class(cur) not in LOCAL_HOSTS:
            return False
        return self.purposes_stored()[purpose]

    def details(self) -> frozenset[str]:
        """The private categories whose own text (not only a count) may be in the advice prompt right now."""
        if not self.purpose_allowed("private_details"):
            return frozenset()
        cur = self.get_all()
        return frozenset(c for c in BOUND if cur[c])

    def _write(
        self,
        cats: dict[str, bool],
        host: str | None,
        granted_utc: str | None,
        purposes: dict[str, bool] | None = None,
    ) -> None:
        keep = self.purposes_stored() if purposes is None else {p: bool(purposes.get(p)) for p in PURPOSES}
        value: dict[str, Any] = {"cats": cats, "host": host, "granted_utc": granted_utc}
        if any(keep.values()):
            value["purposes"] = keep
        self.conn.execute(
            "INSERT INTO settings(key,value_json,updated_utc) VALUES(?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_utc=excluded.updated_utc",
            (KEY, json.dumps(value, sort_keys=True), now()),
        )

    def set(self, category: str, allow: bool, actor: str = "user") -> None:
        """`pa consent set`. Denying anything, and allowing general, startup or finance, is done here. ALLOWING health or
        relationship is refused: it binds the grant to a model host, which only Advice setup may do (it shows the host and
        needs the typed confirmation word): `pa advice setup` or the /settings/advice page."""
        if category not in CATEGORIES:
            raise ValueError(f"unknown category {category!r}; use one of: {', '.join(CATEGORIES)}")
        if allow and category in BOUND:
            raise ValueError(
                f"{category} is allowed only through Advice setup, which ties it to one model host: run `pa advice setup`"
            )
        cats, host, granted = self.stored()
        cats[category] = allow
        self._write(cats, host, granted)
        audit(
            self.conn,
            actor,
            "consent.set",
            outcome="allow" if allow else "deny",
            detail={"category": category},
        )

    def bind(self, cats: dict[str, bool], host: str, purposes: dict[str, bool] | None = None) -> None:
        """Advice setup: replace the stored value with these categories (and purposes: all off unless given) bound to
        `host`. Only advice_setup calls this."""
        new = dict(DEFAULTS)
        new.update({c: bool(v) for c, v in cats.items() if c in CATEGORIES})
        self._write(new, host, datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"), purposes or {})

    def revoke(self) -> list[str]:
        """Deny every category except general at once and drop the host binding. Returns the categories now denied."""
        cats, _host, _granted = self.stored()
        denied = [c for c in CATEGORIES if c != "general"]
        for c in denied:
            cats[c] = False
        self._write(cats, None, None, {})  # purposes are revoked with the host binding
        return denied

    # ---- gating helpers used where context is assembled for a model

    def gate_memories(self, items: Iterable[Any], categories: dict[int, str]) -> list[Any]:
        """Return the items with denied ones' text replaced by the placeholder; record visibility (ids only)."""
        consent = self.get_all()
        out: list[Any] = []
        for m in items:
            cat = categories.get(m.id, "general")
            if consent.get(cat, False):
                model_audit.record("memory", str(m.id), cat, included=True)
                out.append(m)
            else:
                model_audit.record("memory", str(m.id), cat, included=False, reason="consent")
                out.append(m.model_copy(update={"text": PLACEHOLDER}))
        return out

    def denied_counts(self, items: Iterable[Any], categories: dict[int, str]) -> dict[str, int]:
        """Per-category count of these memories that consent withholds (no ids, no text; no audit rows)."""
        consent = self.get_all()
        out: dict[str, int] = {}
        for m in items:
            cat = categories.get(m.id, "general")
            if not consent.get(cat, False):
                out[cat] = out.get(cat, 0) + 1
        return out

    def denied_counts_all(self) -> dict[str, int]:
        """Per-category count of EVERY stored memory that consent withholds (live rows, unclassified included), not only
        this turn's retrieval candidates. Counts only: no ids, no text."""
        consent = self.get_all()
        out: dict[str, int] = {}
        for r in self.conn.execute(
            "SELECT CASE WHEN classified=0 THEN ? ELSE category END AS cat, COUNT(*) AS n FROM memories "
            "WHERE deleted_utc IS NULL GROUP BY cat",
            (UNCLASSIFIED,),
        ):
            if not consent.get(r["cat"], False):
                out[r["cat"]] = out.get(r["cat"], 0) + int(r["n"])
        return out

    def denies(self, cats: Iterable[str], consent: dict[str, bool] | None = None) -> bool:
        """True when any of these categories is currently withheld from models (unknown and unclassified always are)."""
        cur = consent if consent is not None else self.get_all()
        return any(not cur.get(c, False) for c in cats)

    def source_allowed(self, source: str | None) -> bool:
        return self.allowed(category_for_source(source))
