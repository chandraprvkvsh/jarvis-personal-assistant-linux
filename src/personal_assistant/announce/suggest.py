"""Deterministic suggestions: (condition over ops data) -> templated line + a PRE-BUILT typed tool call.

A suggestion is only a proposal. "Yes" sends the pre-built call through `Assistant._dispatch`, which applies
`agent.policy.decide` exactly like any other call, with the turn marked tainted (the fields came from another app's
data) and actor `voice_suggestion`. So a LOW tool becomes CONFIRM: it creates an approval card, it does not run.
Nothing here promises "blocking time": momentum has no tool for time blocks, so the offer is always a task.
The model never writes any suggestion text.
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

from personal_assistant.announce import text
from personal_assistant.announce.models import Candidate

CHANNEL = "voice_suggestion"
YES_NO_HINT = "Say yes or no."
_RULES = {
    "gym": ("pace.gym", "Gym session", text.gym_suggestion),
    "outreach": ("pace.outreach", "Outreach", text.outreach_suggestion),
}


def pace_suggestions(status: dict[str, Any], today: date, now: float, day_end: float) -> list[Candidate]:
    out: list[Candidate] = []
    for t in status.get("targets") or []:
        rule = _RULES.get(str(t.get("key")))
        if rule is None or t.get("pace") != "behind":
            continue
        needed, left = t.get("needed"), t.get("days_left")
        if not isinstance(needed, int) or not isinstance(left, int) or needed < 1:
            continue
        kind, title, template = rule
        target = today + timedelta(days=1) if left > 1 else today
        line = template(needed, max(left, 1), text.weekday_name(target))
        call = {"tool": "momentum.add_task", "args": {"title": title, "due_date": target.isoformat()}}
        out.append(
            Candidate(
                key=f"{kind}:{today}",
                kind=kind,
                importance=2,
                line=line,
                generic_line=line,
                due_utc=now,
                expires_utc=day_end,
                suggestion=True,
                payload={"call": call, "rule": kind},
            )  # fmt: skip
        )
    return out
