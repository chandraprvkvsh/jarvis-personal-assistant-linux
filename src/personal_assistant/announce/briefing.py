"""The spoken morning briefing and the end-of-day look at tomorrow (builder W3b).

Everything here is templated from counts and a few sanitised titles; the model writes none of it. Sources are the
same read adapters the tools use (Momentum deadlines and reminders, business-hub pipeline and deadlines, focus-shield
status). Vitalis and Wellbeing are never read: health data cannot reach a briefing. Each source fails alone, and a
source that is down is named in fixed words (never its error text). Every app-supplied string goes through
`text.speakable` (no markdown, links, addresses, secret-like strings, control characters) and counts are coerced to int.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from personal_assistant.announce import text

MAX_TITLE_WORDS = 6
MAX_NAMED = 3
SOURCE_NAMES = {"momentum": "Momentum", "business_hub": "Business hub", "focus_shield": "Focus shield"}


@dataclass
class Briefing:
    line: str  # full, may contain titles
    generic: str  # same facts, counts only
    has_names: bool = False
    down: list[str] = field(default_factory=list)


def _n(v: Any) -> int:
    try:
        return max(0, int(v))
    except (TypeError, ValueError):
        return 0


def _rows(v: Any) -> list[dict[str, Any]]:
    return [r for r in v if isinstance(r, dict)] if isinstance(v, list) else []


def _day_label(row: dict[str, Any]) -> str:
    raw = str(row.get("title") or row.get("program") or "")
    return text.public_title(raw, MAX_TITLE_WORDS) or ("a private item" if raw.strip() else "")


def _names_list(titles: list[str]) -> str:
    titles = [t for t in titles if t]
    shown, extra = titles[:MAX_NAMED], len(titles) - MAX_NAMED
    if not shown:
        return ""
    body = shown[0] if len(shown) == 1 else ", ".join(shown[:-1]) + " and " + shown[-1]
    return body + (f", and {extra} more" if extra > 0 else "")


async def _safe(name: str, coro: Any, down: list[str]) -> Any:
    try:
        return await coro
    except Exception:  # a down app must not stop the others; its error text is never spoken
        if name not in down:
            down.append(name)
        return None


async def morning(
    env: Any, now: float, tz: Any, *, speak_balance: bool = False, speak_private: bool = False
) -> Briefing:
    local = datetime.fromtimestamp(now, tz)
    down: list[str] = []
    deadlines, reminders, pipeline, focus = await asyncio.gather(
        _safe("momentum", env.momentum.deadlines(days=1, include_overdue=True), down),
        _safe("momentum", env.momentum.reminders(), down),
        _safe("business_hub", env.business_hub.pipeline(), down),
        _safe("focus_shield", env.focus_shield.status(), down),
    )
    rows = _rows(deadlines)
    overdue = [
        r for r in rows if r.get("overdue") or (isinstance(r.get("days_left"), int) and r["days_left"] < 0)
    ]
    today = [r for r in rows if r.get("days_left") == 0]
    left = [
        r for r in _rows(reminders)
        if isinstance(r.get("due_utc"), int | float) and now <= r["due_utc"] <= now + 86400
        and datetime.fromtimestamp(r["due_utc"], tz).date() == local.date()
    ]  # fmt: skip
    greeting = "Good morning." if local.hour < 12 else "Here is your briefing."
    plain: list[str] = []  # counts only
    full: list[str] = []
    names = ""
    if today:
        plain.append(f"Today: {text.plural(len(today), 'deadline')}.")
        names = _names_list([_day_label(r) for r in today])
        full.append(f"Today: {text.plural(len(today), 'deadline')}: {names}." if names else plain[-1])
    if overdue:
        plain.append(f"{len(overdue)} overdue.")
        full.append(plain[-1])
    if left:
        plain.append(f"{text.plural(len(left), 'reminder')} later today.")
        full.append(plain[-1])
    if isinstance(pipeline, dict) and any(
        _n(pipeline.get(k)) for k in ("open_deals", "followups_due", "stale_deals")
    ):
        bits = [text.plural(_n(pipeline.get("open_deals")), "open deal")]
        for key, one, many in (
            ("followups_due", "follow-up due", "follow-ups due"),
            ("stale_deals", "stale deal", "stale deals"),
        ):
            if _n(pipeline.get(key)):
                bits.append(text.plural(_n(pipeline[key]), one, many))
        out = pipeline.get("outreach")
        if isinstance(out, dict) and out.get("target") is not None:
            sent = _n(out.get("sent", out.get("done")))
            bits.append(f"outreach {sent} of {_n(out['target'])} this week")
        plain.append("Business hub: " + ", ".join(bits) + ".")
        full.append(plain[-1])
    if isinstance(focus, dict):
        over = (
            (focus.get("distraction") or {}).get("over_limit")
            if isinstance(focus.get("distraction"), dict)
            else None
        )
        n_over = len(over) if isinstance(over, list) else 0
        if n_over:
            plain.append(f"Focus: {text.plural(n_over, 'focus limit')} passed.")
            full.append(plain[-1])
    for d in down:
        plain.append(f"{SOURCE_NAMES.get(d, d)} is not reachable.")
        full.append(plain[-1])
    if not [p for p in plain if "not reachable" not in p]:
        plain.insert(0, "Nothing urgent today.")
        full.insert(0, plain[0])
    private = False
    bal = getattr(env, "balance", None)
    if speak_balance and bal is not None:  # only fetched when the user opted in
        try:
            from personal_assistant.agent.balance_brief import spoken

            rep = await bal.snapshot()
            b_full, b_plain, private = spoken(
                rep.week if rep.has_targets else None, speak=True, speak_private=speak_private
            )
            if b_full:
                full.append(b_full)
                if b_plain:
                    plain.append(b_plain)
        except Exception:  # noqa: S110 - Balance is optional; the briefing never fails for it
            pass
    return Briefing(
        " ".join([greeting, *full]),
        " ".join([greeting, *plain]),
        has_names=bool(names)
        or private,  # personal counts follow the names rule: generic unless on headphones
        down=down,
    )


@dataclass
class Tomorrow:
    count: int
    titles: list[str]


async def tomorrow(env: Any) -> Tomorrow:
    """Deadlines due tomorrow from Momentum (tasks and goals) and business-hub applications."""
    rows: list[dict[str, Any]] = []
    for name, call in (
        ("momentum", env.momentum.deadlines(days=1, include_overdue=False)),
        ("business_hub", env.business_hub.deadlines()),
    ):
        got = await _safe(name, call, [])
        rows += [r for r in _rows(got) if r.get("days_left") == 1]
    titles = [_day_label(r) for r in rows]
    return Tomorrow(len(rows), [t for t in titles if t])


def tomorrow_line(t: Tomorrow) -> str:
    return f"You have {text.plural(t.count, 'deadline')} tomorrow. Want me to read them?"


def tomorrow_detail(t: Tomorrow) -> str:
    return "Tomorrow: " + (_names_list(t.titles) or "no titles") + "."
