"""Plain-words lines for the business-hub pipeline, from its `/api/summary` body.

The briefing and the ops board used to print the first few scalar fields of that body ("schema_version: 1",
"app: business-hub", "generated_utc: ..."). This turns the fields that mean something into short sentences and never
prints a field name it does not know: an unknown or minimal body gives no lines, not raw keys.
"""

from __future__ import annotations

from typing import Any

from personal_assistant.announce import text

# open stages in funnel order: (stage, singular phrase, plural phrase)
_STAGES = (
    ("lead", "lead", "leads"),
    ("contacted", "contacted", "contacted"),
    ("call", "on a call", "on a call"),
    ("proposal", "with a proposal", "with a proposal"),
)


def _n(v: Any) -> int:
    return v if isinstance(v, int) and not isinstance(v, bool) and v > 0 else 0


def pipeline_lines(summary: Any, *, limit: int = 6) -> list[str]:
    if not isinstance(summary, dict):
        return []
    out: list[str] = []
    pipe = summary.get("pipeline")
    pipe = pipe if isinstance(pipe, dict) else {}
    open_deals = _n(pipe.get("open_deals", summary.get("open_deals", summary.get("deals"))))
    raw_stages = pipe.get("stages")
    stages: dict[str, Any] = raw_stages if isinstance(raw_stages, dict) else {}
    if open_deals:
        parts = [
            f"{_n(stages.get(s))} {one if _n(stages.get(s)) == 1 else many}"
            for s, one, many in _STAGES
            if _n(stages.get(s))
        ]
        out.append(f"{text.plural(open_deals, 'open deal')}" + (f" ({', '.join(parts)})" if parts else ""))
    moved = _n(pipe.get("moved_forward_this_week"))
    if moved:
        out.append(f"{text.plural(moved, 'deal')} moved forward this week")
    fu = summary.get("followups")
    fu = fu if isinstance(fu, dict) else {}
    overdue, today = _n(fu.get("overdue")), _n(fu.get("due_today"))
    if overdue or today:
        bits = ([f"{overdue} overdue"] if overdue else []) + ([f"{today} due today"] if today else [])
        out.append(f"{text.plural(overdue + today, 'follow-up')}: " + ", ".join(bits))
    outreach = summary.get("outreach")
    if isinstance(outreach, dict) and (
        _n(outreach.get("sent_this_week")) or _n(outreach.get("replies_this_week"))
    ):
        sent, rep = _n(outreach.get("sent_this_week")), _n(outreach.get("replies_this_week"))
        out.append(
            f"Outreach this week: {text.plural(sent, 'message')} sent, {text.plural(rep, 'reply', 'replies')}"
        )
    apps = summary.get("applications")
    ups = apps.get("upcoming_deadlines") if isinstance(apps, dict) else None
    if isinstance(ups, list):
        dated = [
            u for u in ups if isinstance(u, dict) and isinstance(u.get("days_left"), int) and u.get("program")
        ]
        if dated:
            first = min(dated, key=lambda u: u["days_left"])
            when = "today" if first["days_left"] <= 0 else text.days_phrase(first["days_left"])
            out.append(f"{str(first['program'])[:60]} application deadline {when}")
    leads = summary.get("leads")
    if isinstance(leads, dict) and _n(leads.get("awaiting_review")):
        out.append(f"{text.plural(_n(leads['awaiting_review']), 'lead')} awaiting your review")
    return out[:limit]
