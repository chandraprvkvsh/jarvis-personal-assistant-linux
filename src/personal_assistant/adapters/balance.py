"""Balance adapter: read-only GET of the planner's `/api/balance` (counts and one sentence, nothing else).

The planner is the `momentum` entry of the sibling table (its URL, port, allowlist and `PA_SIBLING_URL_MOMENTUM` apply
unchanged). The endpoint needs no token; the planner's own consent switches still decide what it returns (a source the
owner left off shows up as an unavailable row, which is passed on as such).

Everything that comes back is treated as untrusted: it is parsed from a size-capped body, only known metrics are kept,
numbers are coerced and clamped, labels and areas come from the tables below (never from the planner), and the one
free-text field (the early-warning sentence) is cleaned and capped. `snapshot()` never raises: a missing planner, a
planner without the Balance feature, a timeout, malformed JSON all become `unavailable: <plain reason>`.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field, replace
from typing import Any

import httpx

from personal_assistant.adapters.base import JsonApi, SourceCfg, SourceUnavailable, plain_reason
from personal_assistant.adapters.health import probe

__all__ = [
    "AREA_CATEGORY",
    "LOG_KINDS",
    "METRICS",
    "BalanceAdapter",
    "BalanceReport",
    "BalanceRow",
    "BalanceWeek",
    "focus_gym",
    "gym_words",
    "merge_focus",
    "normalise",
]

PATH = "/api/balance"
LOG_KINDS = (
    "deep_work",
    "rest",
)  # what the assistant may quick-log into the Planner's Balance
SCHEMA_VERSION = 1
TIMEOUT_S = 3.0
MAX_COUNT = 99_999  # a hostile or buggy planner cannot make a line longer than this
MAX_WARNING_CHARS = 240

# metric -> (area, label). Labels and areas are ours: the planner's wording never reaches a line or a prompt.
METRICS: dict[str, tuple[str, str]] = {
    "quality_time": ("relationship", "Relationship time"),
    "exercise": ("body", "Exercise sessions"),
    "sleep": ("body", "Sleep nights at your target"),
    "deep_work": ("startup", "Deep work blocks"),
    "outreach": ("startup", "Outreach sent"),
    "rest": ("rest", "Rest blocks"),
}  # insertion order = the order lines are shown in (what quietly loses first)
# Balance area -> consent category (security/consent.py): body is health, relationship is relationship.
AREA_CATEGORY = {"startup": "startup", "body": "health", "relationship": "relationship", "rest": "general"}
# early-warning signal -> categories its sentence draws on; an unknown signal is treated as health (strictest)
SIGNAL_CATEGORY = {
    "exercise": "health",
    "sleep": "health",
    "relationship": "relationship",
    "deadline": "startup",
}

_URL = re.compile(r"(?:https?://|www\.)\S+", re.I)
_MARKUP = re.compile(r"[`*_#>\[\]{}|\\<]")
_CTRL = re.compile(r"[\x00-\x1f\x7f]")


@dataclass(frozen=True)
class BalanceRow:
    metric: str
    area: str
    category: str
    label: str
    target: int
    done: int | None
    planned: int
    met: bool
    available: bool
    minutes: int | None = None  # exercise only: the week's gym minutes logged in focus-shield


@dataclass(frozen=True)
class BalanceWeek:
    rows: tuple[BalanceRow, ...]
    days_left: int | None
    warning: str | None = None
    warning_categories: frozenset[str] = field(default_factory=frozenset)


@dataclass(frozen=True)
class BalanceReport:
    available: bool
    reason: str = ""
    week: BalanceWeek | None = None

    @property
    def has_targets(self) -> bool:
        return self.available and self.week is not None and bool(self.week.rows)

    def sentence(self) -> str:
        return "Balance: available" if self.available else f"Balance: unavailable: {self.reason}"


def _count(v: Any, *, allow_none: bool = False) -> int | None:
    """A non-negative int from an int or a whole float; bool, strings, NaN and negatives are not counts."""
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, float):
        if v != v or v in (float("inf"), float("-inf")) or v != int(v):
            return None
        v = int(v)
    if not isinstance(v, int):
        return None
    return min(max(v, 0), MAX_COUNT)


def clean_text(text: str, limit: int = MAX_WARNING_CHARS) -> str:
    t = _CTRL.sub(" ", text)
    t = _URL.sub("", t)
    t = _MARKUP.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    if len(t) > limit:
        t = t[:limit].rsplit(" ", 1)[0].rstrip(" ,;:-") + "."
    return t


def normalise(data: Any) -> BalanceWeek:
    """Validate the planner's JSON into plain facts. Raises ValueError (a short reason) for anything unusable."""
    if not isinstance(data, dict):
        raise ValueError("the answer was not in the expected shape")
    version = data.get("schema_version")
    if isinstance(version, bool) or not isinstance(version, int) or version != SCHEMA_VERSION:
        raise ValueError("the planner's Balance format is not one this assistant knows")
    raw_rows = data.get("rows")
    if not isinstance(raw_rows, list):
        raise ValueError("the answer was not in the expected shape")
    rows: dict[str, BalanceRow] = {}
    for r in raw_rows[:50]:
        if not isinstance(r, dict):
            continue
        key = r.get("metric")
        if not isinstance(key, str) or key not in METRICS or key in rows:
            continue
        target = _count(r.get("target"))
        if not target:  # 0 or unusable: not tracked
            continue
        area, label = METRICS[key]
        available = r.get("available") is True
        done = _count(r.get("done")) if available else None
        if available and done is None:
            available = False
        rows[key] = BalanceRow(
            metric=key,
            area=area,
            category=AREA_CATEGORY[area],
            label=label,
            target=target,
            done=done,
            planned=(_count(r.get("planned")) or 0) if available else 0,
            met=available and r.get("met") is True,
            available=available,
        )
    ordered = tuple(rows[k] for k in METRICS if k in rows)
    days = _count(data.get("days_left"))
    warning: str | None = None
    cats: frozenset[str] = frozenset()
    w = data.get("early_warning")
    if isinstance(w, dict) and isinstance(w.get("text"), str):
        text = clean_text(w["text"])
        if text:
            sig = w.get("signals")
            names = [s for s in sig if isinstance(s, str)][:8] if isinstance(sig, list) else []
            found = {SIGNAL_CATEGORY.get(s, "health") for s in names}
            warning = text
            cats = frozenset(found or {"health", "relationship"})
    return BalanceWeek(ordered, None if days is None else min(days, 7), warning, cats)


def focus_gym(status: Any) -> dict[str, int] | None:
    """focus-shield's gym target from its /api/status body (whole numbers only), or None."""
    if not isinstance(status, dict) or not isinstance(status.get("targets"), list):
        return None
    for t in status["targets"][:10]:
        if isinstance(t, dict) and t.get("key") == "gym":
            done = _count(t.get("done"))
            if done is None:
                return None
            return {
                "done": done,
                "target": _count(t.get("target")) or 0,
                "minutes_week": _count(t.get("minutes_week")) or 0,
                "minutes_today": _count(t.get("minutes_today")) or 0,
                "count_today": _count(t.get("count_today")) or 0,
            }
    return None


def gym_words(t: Any) -> str:
    """The one wording for focus-shield's gym target (weekly review, context pack): days, minutes, today."""
    g = focus_gym({"targets": [t]}) if isinstance(t, dict) and t.get("key") == "gym" else None
    if g is None:
        return "gym: unavailable"
    out = (
        f"gym: {g['done']} of {g['target']} days this week"
        if g["target"]
        else f"gym: {g['done']} days this week"
    )
    if g["minutes_week"]:
        out += f", {g['minutes_week']} min"
    if g["count_today"]:
        out += f" (today {g['minutes_today']} min in {g['count_today']} log{'' if g['count_today'] == 1 else 's'})"
    return out


def merge_focus(week: BalanceWeek, status: Any) -> BalanceWeek:
    """Gym logged in the Work app counts as exercise. Sessions = the larger of the Planner's count and
    focus-shield's gym days (one session logged in both apps is not counted twice); minutes come from focus-shield; the
    target stays the Planner's, focus-shield's only when Balance tracks no exercise."""
    g = focus_gym(status)
    if g is None:
        return week
    rows = list(week.rows)
    idx = next((i for i, r in enumerate(rows) if r.metric == "exercise"), None)
    if idx is None:
        if not g["target"]:
            return week
        area, label = METRICS["exercise"]
        new = BalanceRow("exercise", area, AREA_CATEGORY[area], label, g["target"], g["done"], 0,
                         g["done"] >= g["target"], True, g["minutes_week"] or None)  # fmt: skip
        rows.append(new)
        order = list(METRICS)
        rows.sort(key=lambda r: order.index(r.metric))
    else:
        r = rows[idx]
        done = max(r.done or 0, g["done"]) if r.available else g["done"]
        rows[idx] = replace(r, done=done, available=True, met=r.met or done >= r.target,
                            minutes=g["minutes_week"] or None)  # fmt: skip
    return replace(week, rows=tuple(rows))


def _reason(exc: BaseException) -> str:
    msg = str(exc)
    if isinstance(exc, ValueError):
        return msg or "the answer could not be read"
    if "returned 404" in msg:
        return "this planner has no Balance feature (update it)"
    if "returned 403" in msg:
        return "the planner refused the request"
    if "did not answer in time" in msg:
        return "the planner did not answer in time"
    if "not on the allowlist" in msg or "sibling" in msg:
        return "the planner address is not allowed (see PA_ALLOWED_SIBLING_HOSTS)"
    text = plain_reason(msg, "planner").rstrip(".")
    return text[:1].lower() + text[1:]


class BalanceAdapter:
    def __init__(
        self,
        cfg: SourceCfg | None = None,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        health_first: bool = True,
        focus: Any = None,
    ) -> None:
        self.cfg = cfg or SourceCfg.default("momentum")
        self.focus = focus  # a focus-shield adapter (`await .status()`): gym logged there counts as exercise
        self.transport = transport
        self.health_first = health_first
        self.api = JsonApi(self.cfg.url, None, transport, timeout=TIMEOUT_S)

    async def week(self) -> BalanceWeek:
        """The validated week, or SourceUnavailable with a plain reason."""
        try:
            raw = await self.api.request("GET", PATH, auth=False, raw=True)
            return normalise(json.loads(raw))
        except (SourceUnavailable, ValueError) as exc:  # JSONDecodeError is a ValueError
            if isinstance(exc, json.JSONDecodeError):
                raise SourceUnavailable("the answer was not valid JSON") from None
            raise SourceUnavailable(_reason(exc)) from None

    async def snapshot(self) -> BalanceReport:
        """Health first (a down planner answers at once), then the counts. Never raises."""
        try:
            if self.health_first:
                h = await asyncio.to_thread(probe, self.cfg, self.transport_sync())
                if not h.up:
                    return BalanceReport(False, "the planner is not reachable right now")
            week = await self.week()
            if self.focus is not None:
                try:
                    week = merge_focus(week, await asyncio.wait_for(self.focus.status(), TIMEOUT_S))
                except Exception:  # focus-shield down: the Planner's counts alone
                    pass
            return BalanceReport(True, week=week)
        except SourceUnavailable as exc:
            return BalanceReport(False, _reason(exc))
        except Exception:  # an adapter must not take a caller down
            return BalanceReport(False, "the planner's answer could not be read")

    async def log(self, kind: str, minutes: int, day: str) -> dict[str, Any]:
        """One Balance quick-log entry (the Planner's own `/balance/log` form). Only the
        kinds in LOG_KINDS; the Planner names the new entry in X-Balance-Log-Id, which is the proof it was saved."""
        from personal_assistant.adapters.web_form import WebFormClient, WriteError

        if kind not in LOG_KINDS:
            raise SourceUnavailable(f"Balance cannot log {kind!r}")
        form = WebFormClient(self.cfg.url, "momentum_csrf", transport=self.transport)
        try:
            status, _loc, hdr = await form.post_form_full(
                "/balance/log", {"kind": kind, "date": day, "minutes": str(int(minutes))}
            )
        except WriteError as exc:
            raise SourceUnavailable(str(exc)) from None
        if status == 404:
            raise SourceUnavailable("this planner has no Balance feature (update it)")
        entry = hdr.get("x-balance-log-id", "")
        if status != 303 or not entry.isdigit():
            raise SourceUnavailable("the planner did not save the Balance entry")
        return {"id": int(entry), "kind": kind, "minutes": int(minutes), "date": day}

    def transport_sync(self) -> httpx.BaseTransport | None:
        t = self.transport
        return t if isinstance(t, httpx.BaseTransport) else None
