"""Web-local demo data for `pa serve --fake`. Nothing here is imported in real mode except the page code that
checks `app.state.fake`. The contracts and fakes packages are not touched: this module builds its own data and a
scripted chat assistant on top of the frozen `FakeAssistantService`."""

from __future__ import annotations

import time
from collections.abc import Iterable
from datetime import UTC, date, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

from personal_assistant import ports
from personal_assistant.contracts.events import (
    ApprovalRequired,
    ChatEvent,
    Citation,
    Citations,
    TextDelta,
    Thinking,
    ToolResultEvent,
    ToolStarted,
    TurnDone,
    TurnStarted,
)
from personal_assistant.contracts.fakes import FakeAssistantService
from personal_assistant.contracts.tools import ActionRecord, RiskTier

TZ = UTC  # sample data


def _today(now: int | None = None) -> date:
    return datetime.fromtimestamp(now or time.time(), TZ).date()


def fake_tracker(now: int | None = None) -> dict[str, Any]:
    now = now or int(time.time())
    today = _today(now)
    fellowship_date = today + timedelta(days=67)
    return {
        "source": "fake",
        "generated_utc": now,
        "today": today.isoformat(),
        "timeline": [
            {
                "kind": "reminder",
                "title": "Stand-up notes",
                "start": "09:30",
                "when": "09:30",
                "detail": "pending",
            },
            {"kind": "block", "title": "Deep work: investor update", "start": "10:00", "end": "12:00"},
            {
                "kind": "task",
                "title": "Send the seed deck to two angels",
                "start": None,
                "due": "today",
                "detail": "Draft the intro",
            },
            {"kind": "block", "title": "Gym", "start": "17:30", "end": "18:30"},
            {
                "kind": "reminder",
                "title": "Call the accountant",
                "start": "16:00",
                "when": "Thu 16:00",
                "detail": "pending",
            },
            {
                "kind": "task",
                "title": "Review pull request for the voice client",
                "start": None,
                "due": today.isoformat(),
                "detail": None,
            },
            {
                "kind": "proposal",
                "title": "Pending proposals",
                "start": None,
                "detail": "2",
                "link": "/approvals",
            },
        ],
        "pipeline": {
            "stages": [
                {"name": "lead", "count": 14},
                {"name": "contacted", "count": 9},
                {"name": "meeting", "count": 5},
                {"name": "proposal", "count": 3},
                {"name": "won", "count": 1},
            ],
            "facts": [{"label": "Follow-ups due", "value": "4"}],
        },
        "pace": [
            {"key": "gym", "done": 3, "target": 4, "pace": "on track"},
            {"key": "outreach", "done": 11, "target": 20, "pace": "behind"},
            {"key": "focus", "done": 14.5, "target": 20, "pace": "on track"},
        ],
        "goals": [
            {
                "statement": "Ship the assistant v1",
                "target_date": (today + timedelta(days=24)).isoformat(),
                "days_left": 24,
                "progress": 0.62,
            },
            {
                "statement": "Ten paying design partners",
                "target_date": (today + timedelta(days=67)).isoformat(),
                "days_left": 67,
                "progress": 0.3,
            },
            {
                "statement": "Run a half marathon",
                "target_date": (today + timedelta(days=140)).isoformat(),
                "days_left": 140,
                "progress": 0.12,
            },
        ],
        "fellowship": {"label": "Fellowship", "days": 67, "date": fellowship_date.isoformat()},
        "distraction": [62, 48, 75, 90, 41, 33, 58, 120, 66, 47, 39, 52, 44, 31],
        "habits": [
            {
                "name": "Gym",
                "days": [1, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1],
            },
            {
                "name": "Outreach",
                "days": [1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 0, 1, 1, 0, 1, 1, 1, 1, 1, 0, 1],
            },
            {
                "name": "Deep work",
                "days": [0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1],
            },
        ],
        "states": {},
        "links": {
            "today": ports.link("momentum"),
            "goals": ports.link("momentum"),
            "pipeline": ports.link("business_hub"),
            "focus": ports.link("focus_shield"),
        },
    }


def fake_briefing(now: int | None = None) -> dict[str, Any]:
    """The real /api/v1/briefing shape (functions slice 5)."""
    now = now or int(time.time())
    return {
        "exists": True,
        "date": _today(now).isoformat(),
        "generated_utc": now - 1800,
        "summary_source": "template",
        "summary_lines": [
            "3 tasks are due today and 2 time blocks are planned (deep work 10:00 to 12:00).",
            "Call the accountant at 16:00.",
            "4 follow-ups are due; two have waited more than a week.",
            "Outreach is behind pace: 11 of 20 this week.",
            "Fellowship is 67 days away.",
        ],
        "sections": {
            "due": [
                {"text": "Send the seed deck to two angels", "source": "momentum"},
                {"text": "Review the voice client pull request", "source": "momentum"},
            ],
            "reminders": [{"text": "Call the accountant at 16:00", "source": "momentum"}],
            "deadlines": [{"text": "Fellowship in 67 days", "source": "settings"}],
            "pace": [
                {"text": "outreach 11/20 (behind)", "source": "focus_shield"},
                {"text": "gym 3/4 (on track)", "source": "focus_shield"},
            ],
            "followups": [{"text": "4 follow-ups due", "source": "business_hub"}],
            "wins": [{"text": "Shipped the planner eval yesterday", "source": "momentum"}],
            "pipeline": [{"text": "14 leads, 5 meetings, 1 won", "source": "business_hub"}],
        },
        "unavailable": [],
        "notified_utc": None,
    }


def fake_routines(now: int | None = None) -> list[dict[str, Any]]:
    now = now or int(time.time())
    return [
        {
            "id": 1,
            "name": "Morning pipeline check",
            "trigger": {"kind": "time", "spec": {"at": "07:45", "days": ["mon", "tue", "wed", "thu", "fri"]}},
            "action": {"tool": "ops.snapshot", "args": {}, "notify": True},
            "enabled": True,
            "last_run_utc": now - 86400 + 600,
            "last_status": "ok",
            "run_count": 12,
        },
        {
            "id": 2,
            "name": "Weekly review",
            "trigger": {"kind": "time", "spec": {"at": "17:00", "days": ["fri"]}},
            "action": {"tool": "ops.weekly_review", "args": {}, "notify": False},
            "enabled": True,
            "last_run_utc": now - 5 * 86400,
            "last_status": "ok",
            "run_count": 3,
        },
        {
            "id": 3,
            "name": "After a briefing, read the pipeline",
            "trigger": {"kind": "event", "spec": {"event": "briefing_generated"}},
            "action": {"tool": "ops.snapshot", "args": {}, "notify": False},
            "enabled": False,
            "last_run_utc": None,
            "last_status": None,
            "run_count": 0,
        },
    ]


def fake_suggestions(now: int | None = None) -> list[dict[str, Any]]:
    now = now or int(time.time())
    return [
        {
            "id": 1,
            "text": "Prefers async updates over calls.",
            "kind": "preference",
            "source_message_id": 11,
            "created_utc": now - 3600,
        },
        {
            "id": 2,
            "text": "Plans in mornings.",
            "kind": "fact",
            "source_message_id": 14,
            "created_utc": now - 600,
        },
    ]


def fake_search(query: str) -> dict[str, Any]:
    q = query.strip()
    if not q:
        return {"mode": "bm25", "results": []}
    return {
        "mode": "bm25",
        "results": [
            {
                "doc": "notes/investor-update-template.md",
                "heading": "Monthly update",
                "snippet": f"Open with the one number that moved. Then {q} in two lines, asks last.",
                "score": 8.4,
                "source": "notes",
                "chunk_id": 1,
            },
            {
                "doc": "notes/fellowship-application.md",
                "heading": "Traction",
                "snippet": f"We talked to 40 customers about {q} and 9 asked for a pilot.",
                "score": 6.9,
                "source": "notes",
                "chunk_id": 2,
            },
            {
                "doc": "notes/weekly-review.md",
                "heading": "Friday",
                "snippet": f"Review what blocked {q} this week; pick one thing to drop.",
                "score": 4.1,
                "source": "notes",
                "chunk_id": 3,
            },
        ],
    }


# ---- scripted chat for fake mode: markdown, tool steps, source links and an approval card

_MD_REPLY = """Here is your day, **{name}**.

## Today
- *10:00 to 12:00* deep work on the **investor update**
- 3 tasks are due; the biggest is "Send the seed deck to two angels"
- Call the accountant at 16:00

### Next step
Start with the deck. If you want it tracked, run `/task Send the seed deck for today`.

```python
days_left = (fellowship_date - today).days
print(days_left)  # 67
```

See [Momentum](http://127.0.0.1:8765/) for the full list. Unsafe link test: [click](javascript:alert(1))."""


def _action(tool: str, args: dict[str, Any], preview: str, tier: RiskTier = RiskTier.CONFIRM) -> ActionRecord:
    return ActionRecord(
        id=uuid4(),
        turn_id=uuid4(),
        tool=tool,
        args=args,
        preview=preview,
        tier=tier,
        status="proposed",
        result=None,
        created_utc=int(time.time()),
        decided_utc=None,
    )


def demo_script(turn_id: UUID, text: str, approvals: Any = None) -> Iterable[ChatEvent]:
    low = text.lower()
    evs: list[ChatEvent] = [
        TurnStarted(turn_id=turn_id),
        Thinking(turn_id=turn_id, elapsed_s=0.0, queued=False),
    ]
    if "add task" in low or low.startswith("task") or "approval" in low:
        act = _action(
            "momentum.add_task",
            {"title": "Send the seed deck to two angels", "due_date": "2026-12-12", "priority": "high"},
            "Add task: Send the seed deck to two angels (due 2026-12-12)",
        )
        store = getattr(approvals, "_actions", None)
        if isinstance(store, dict):  # so Accept and Reject work against the fake approval service
            store[act.id] = act
        evs += [
            TextDelta(
                turn_id=turn_id, text="I can add that task. It writes to Momentum, so it needs your approval."
            ),
            ApprovalRequired(action=act),
            TurnDone(turn_id=turn_id, message_id=3),
        ]
        return evs
    if "log" in low and "min" in low:
        act = _action(
            "focus_shield.log_distraction",
            {"category_name": "youtube", "minutes": 20},
            "Log 20 minutes of youtube",
            RiskTier.LOW,
        )
        evs += [
            ToolStarted(action=act),
            ToolResultEvent(
                action_id=act.id,
                ok=True,
                summary="Logged 20 minutes of youtube.",
                link=ports.link("focus_shield"),
            ),
            TextDelta(turn_id=turn_id, text="Logged. You are at **51 minutes** today."),
            TurnDone(turn_id=turn_id, message_id=4),
        ]
        return evs
    if any(w in low for w in ("plan", "today", "day", "markdown", "help")):
        act = _action("momentum.tasks", {"limit": 8}, "Read today's tasks", RiskTier.READ)
        act2 = _action(
            "notes.search", {"query": "investor update"}, "Search notes for investor update", RiskTier.READ
        )
        evs += [
            ToolStarted(action=act),
            ToolResultEvent(
                action_id=act.id, ok=True, summary="3 tasks, 2 blocks", link=ports.link("momentum")
            ),
            ToolStarted(action=act2),
            ToolResultEvent(
                action_id=act2.id, ok=True, summary="2 passages", link="/search?q=investor+update"
            ),
        ]
        body = _MD_REPLY.format(name="friend")
        for i in range(0, len(body), 24):
            evs.append(TextDelta(turn_id=turn_id, text=body[i : i + 24]))
        evs.append(
            Citations(
                turn_id=turn_id,
                items=[
                    Citation(
                        chunk_id=1,
                        doc="notes/investor-update-template.md",
                        heading="Monthly update",
                        snippet="Open with the one number that moved.",
                        source="notes",
                    )
                ],
            )
        )
        evs.append(TurnDone(turn_id=turn_id, message_id=5))
        return evs
    evs += [
        TextDelta(
            turn_id=turn_id,
            text=f"You said: **{text}**\n\nTry `/task`, `/log 20 youtube`, or ask about *your day*.",
        ),
        TurnDone(turn_id=turn_id, message_id=6),
    ]
    return evs


def demo_assistant(approvals: Any = None) -> FakeAssistantService:
    def script(turn_id: UUID, text: str) -> Iterable[ChatEvent]:
        return demo_script(turn_id, text, approvals)

    svc = FakeAssistantService(script=script, delay_s=0.12, first_delay_s=0.6)
    svc.demo = True  # type: ignore[attr-defined]
    return svc
