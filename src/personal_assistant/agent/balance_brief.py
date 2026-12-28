"""Balance wording for the assistant: local rendering (plain code, never leaves the machine), the consent-filtered view
a model may see, and the short spoken sentence. All text is built here from validated numbers (adapters/balance.py);
no planner wording except the one cleaned early-warning sentence is ever used.

Two audiences, two functions:
- `local_section` / `local_items`: everything the user tracks, shown on screen, printed by `pa briefing`, in the ops card.
  Health and relationship counts are fine here because nothing is sent anywhere.
- `model_section` / `gate_tool_result`: only areas whose consent category the user allowed (health and relationship are
  denied by default). Every decision writes an audit entry (kind, metric id, category; never a count or any text).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from personal_assistant.adapters.balance import BalanceRow, BalanceWeek
from personal_assistant.contracts.tools import ToolResult
from personal_assistant.security import model_audit
from personal_assistant.security.consent import ConsentStore, withheld_notice

TITLE = "Balance this week"
MAX_LINES = 5
PRIVATE = frozenset({"health", "relationship"})
WITHHELD_NOTE = (
    "Some Balance areas are withheld by your privacy settings"  # prefix; withheld_notice() adds counts
)


@dataclass(frozen=True)
class Section:
    title: str
    lines: list[str]


def _days(n: int | None) -> str:
    return "" if not n else f"{n} day{'' if n == 1 else 's'} left"


def row_sentence(r: BalanceRow, days_left: int | None) -> str:
    if not r.available or r.done is None:
        return f"{r.label}: unavailable"
    bits = [f"{r.done} of {r.target}"]
    if r.minutes:
        bits.append(f"{r.minutes} min logged")
    if r.met:
        bits.append("reached")
    else:
        if r.planned:
            bits.append(f"{r.planned} more planned")
        if _days(days_left):
            bits.append(_days(days_left))
    return f"{r.label}: " + ", ".join(bits)


def _section(rows: list[BalanceRow], week: BalanceWeek, warning: str | None) -> Section | None:
    if not rows and not warning:
        return None
    room = MAX_LINES - (1 if warning else 0)
    lines = [row_sentence(r, week.days_left) for r in rows[:room]]
    if warning:
        lines.append(warning)
    return Section(TITLE, lines[:MAX_LINES])


def local_section(week: BalanceWeek | None) -> Section | None:
    """Only when the user has targets (the planner lists tracked measures only). Facts, at most five lines."""
    if week is None or not week.rows:
        return None
    return _section(list(week.rows), week, week.warning)


def local_items(week: BalanceWeek) -> list[tuple[str, str, str]]:
    """(label, value, detail) for the ops card."""
    out = []
    for r in week.rows:
        if r.available and r.done is not None:
            detail = (
                "reached"
                if r.met
                else ", ".join(
                    x for x in (f"{r.planned} more planned" if r.planned else "", _days(week.days_left)) if x
                )
            )
            out.append((r.label, f"{r.done} of {r.target}", detail))
        else:
            out.append((r.label, "unavailable", ""))
    return out


# ---------------------------------------------------------------- what a model may see
def _decide(consent: ConsentStore | None, kind: str, ref: str, category: str) -> bool:
    ok = consent is not None and consent.allowed(category)
    model_audit.record(kind, ref, category, included=ok, reason="" if ok else "consent")
    return ok


def model_section(week: BalanceWeek | None, consent: ConsentStore | None) -> Section | None:
    """Rows of allowed categories only; the warning only when every category it draws on is allowed."""
    if week is None or not week.rows:
        return None
    rows = [r for r in week.rows if _decide(consent, "balance", r.metric, r.category)]
    warning = None
    if week.warning:
        cats = sorted(week.warning_categories)
        oks = [_decide(consent, "balance", "early_warning", c) for c in cats]
        warning = week.warning if oks and all(oks) else None
    return _section(rows, week, warning)


def tool_result(week: BalanceWeek) -> ToolResult:
    """The full local result of `balance.week`. `data` carries each row's category so the loop can gate it."""
    sec = local_section(week)
    lines = sec.lines if sec else []
    data = {
        "available": True,
        "days_left": week.days_left,
        "rows": [
            {
                "metric": r.metric,
                "category": r.category,
                "sentence": row_sentence(r, week.days_left),
            }
            for r in week.rows
        ],
        "early_warning": week.warning,
        "warning_categories": sorted(week.warning_categories),
    }
    if not lines:
        return ToolResult(ok=True, summary="No Balance targets are set yet.", data=data)
    return ToolResult(ok=True, summary=(TITLE + ": " + "; ".join(lines))[:490], data=data)


def gate_tool_result(res: ToolResult, consent: ConsentStore) -> ToolResult:
    """What the model gets from `balance.week`: allowed categories only, with an audit entry per row."""
    d = res.data
    if not res.ok or not isinstance(d, dict) or not isinstance(d.get("rows"), list):
        return res  # unavailable / empty: no counts in it
    keep: list[dict[str, Any]] = []
    withheld = False
    counts: dict[str, int] = {}
    for r in d["rows"]:
        if _decide(consent, "balance", str(r.get("metric")), str(r.get("category"))):
            keep.append(r)
        else:
            withheld = True
            cat = str(r.get("category"))
            counts[cat] = counts.get(cat, 0) + 1
    warning = None
    if d.get("early_warning"):
        cats = [str(c) for c in d.get("warning_categories") or ["health", "relationship"]]
        oks = [_decide(consent, "balance", "early_warning", c) for c in cats]
        if all(oks):
            warning = d["early_warning"]
        else:
            withheld = True
            if not counts:  # only the warning is held back: name the categories it draws on
                counts = {c: 1 for c, ok in zip(cats, oks, strict=True) if not ok}
    lines = [r["sentence"] for r in keep][: MAX_LINES - (1 if warning else 0)]
    if warning:
        lines.append(warning)
    note = withheld_notice(counts, noun="Balance areas") if withheld else ""
    data = {
        "available": True,
        "days_left": d.get("days_left"),
        "rows": [{"metric": r["metric"], "sentence": r["sentence"]} for r in keep],
        "early_warning": warning,
        "note": note or None,
    }
    head = (TITLE + ": " + "; ".join(lines))[: 490 - len(note) - 1]  # the notice must survive the length cap
    return res.model_copy(update={"summary": (head + " " + note).strip(), "data": data})


# ---------------------------------------------------------------- spoken
def spoken(week: BalanceWeek | None, *, speak: bool, speak_private: bool) -> tuple[str, str, bool]:
    """(line, generic_line, has_private). Nothing unless the user turned speaking Balance on. Health and relationship
    counts only with the second switch; the generic line (guests present, speakers) never has them. The early-warning
    sentence is written, never spoken."""
    if not speak or week is None or not week.rows:
        return "", "", False

    def phrase(rows: list[BalanceRow]) -> str:
        bits = [
            f"{r.label[0].lower() + r.label[1:]} {r.done} of {r.target}"
            for r in rows
            if r.available and r.done is not None
        ]
        return ("Balance this week: " + ", ".join(bits[:3]) + ".") if bits else ""

    plain = phrase([r for r in week.rows if r.category not in PRIVATE])
    full_rows = list(week.rows) if speak_private else [r for r in week.rows if r.category not in PRIVATE]
    full = phrase(full_rows)
    has_private = (
        bool(full) and speak_private and any(r.category in PRIVATE and r.available for r in full_rows[:3])
    )
    return full, plain, has_private
