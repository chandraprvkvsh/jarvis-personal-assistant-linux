# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
from __future__ import annotations

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from personal_assistant.agent.services import build_runtime
from personal_assistant.announce import AnnouncerService, build_announcer
from personal_assistant.announce.models import SysState
from personal_assistant.contracts.fakes import FakeIngestService, FakeOpsService
from personal_assistant.tools.base import ToolEnv

IST = ZoneInfo("Asia/Kolkata")
CANARY = "CANARY-9f3a-sertraline-panic"


def at(h: int, m: int = 0, s: int = 0, day: int = 10) -> float:
    return datetime(2026, 12, day, h, m, s, tzinfo=IST).timestamp()


class Clock:
    def __init__(self, t: float) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def to(self, t: float) -> None:
        self.t = t

    def advance(self, s: float) -> None:
        self.t += s


class FakeMomentum:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self.blocks: list[dict[str, Any]] = []
        self.snoozed: list[tuple[int, str]] = []
        self.tasks_added: list[dict[str, Any]] = []
        self.clock: Clock | None = None
        self.deadline_rows: list[dict[str, Any]] = []
        self.deadlines_error: Exception | None = None
        self.older: list[dict[str, Any]] = []  # due before today (only the missed lookback reads them)
        self.acked: list[int] = []
        self.clock_age: float | None = (
            None  # the Planner daemon's heartbeat age; None = unknown (not running)
        )

    async def reminders(self) -> list[dict[str, Any]]:
        return [dict(r) for r in self.rows]

    async def due_since(self, since_utc: int) -> list[dict[str, Any]]:
        return [dict(r) for r in [*self.older, *self.rows] if int(r["due_utc"]) >= since_utc]

    async def reminder_clock_age(self) -> float | None:
        return self.clock_age

    async def ack(self, instance_id: int) -> dict[str, Any]:
        self.acked.append(instance_id)
        self.rows = [r for r in self.rows if r["id"] != instance_id]
        return {"id": instance_id, "status": "acknowledged"}

    async def deadlines(
        self, days: int = 7, include_overdue: bool = True, limit: int = 30
    ) -> list[dict[str, Any]]:
        if self.deadlines_error is not None:
            raise self.deadlines_error
        return [dict(r) for r in self.deadline_rows if include_overdue or r["days_left"] >= 0]

    async def time_blocks_today(self) -> list[dict[str, Any]]:
        return list(self.blocks)

    async def snooze(self, instance_id: int, option: str) -> dict[str, Any]:
        self.snoozed.append((instance_id, option))
        for r in self.rows:
            if r["id"] == instance_id:
                r["due_utc"] += {"10m": 600, "1h": 3600}.get(option, 600)
                r["status"] = "snoozed"
        return {"id": instance_id}

    async def add_task(
        self, title: str, next_action: Any = None, estimate_min: Any = None, due_date: Any = None
    ) -> dict[str, Any]:
        self.tasks_added.append({"title": title, "due_date": due_date})
        return {"id": 1}


class FakeFocus:
    def __init__(self) -> None:
        self.status_body: dict[str, Any] = {"targets": [], "distraction": {"over_limit": []}}
        self.via: str | Exception = "assistant"

    async def notify_via(self) -> str:
        if isinstance(self.via, Exception):
            raise self.via
        return self.via

    async def status(self) -> dict[str, Any]:
        return self.status_body


class FakeFH:
    def __init__(self) -> None:
        self.task_rows: list[dict[str, Any]] = []
        self.apps: list[dict[str, Any]] = []
        self.pipeline_body: dict[str, Any] = {}
        self.deadline_body: list[dict[str, Any]] = []
        self.pipeline_error: Exception | None = None

    async def pipeline(self) -> dict[str, Any]:
        if self.pipeline_error is not None:
            raise self.pipeline_error
        return dict(self.pipeline_body)

    async def deadlines(self) -> list[dict[str, Any]]:
        return list(self.deadline_body)

    async def tasks(
        self, status: str = "open", due_on_or_before: Any = None, limit: int = 20
    ) -> list[dict[str, Any]]:
        return list(self.task_rows)

    async def applications(self, status: Any = None, limit: int = 20) -> list[dict[str, Any]]:
        return list(self.apps)


class FakeVitalis:
    def __init__(self) -> None:
        self.calls = 0
        self.body: dict[str, Any] = {"notifications": [], "due_reminders": [], "proposals_pending": 0}

    async def today(self) -> dict[str, Any]:
        self.calls += 1
        return self.body


class FakeSys:
    def __init__(self) -> None:
        self.state = SysState(headphones=True)
        self.calls = 0

    def snapshot(
        self, *, ignore_apps: Any = None, headphones: str = "auto", scan_camera: bool = True
    ) -> SysState:
        self.calls += 1
        return self.state


class FakeNotifier:
    def __init__(self, ok: bool = True) -> None:
        self.sent: list[tuple[str, str, str]] = []
        self.ok = ok

    def notify(self, title: str, body: str, *, urgency: str = "normal") -> bool:
        if self.ok:
            self.sent.append((title, body, urgency))
        return self.ok


class FakeClient:
    """A connected voice client that records what it is asked to say."""

    conversation_id = "c1"
    acks = True
    output_ok = True

    def __init__(self) -> None:
        self.said: list[tuple[str, str, bool]] = []
        self.busy = False

    async def speak(self, line: str, announcement_id: str, kind: str, *, chime: bool = False) -> float | None:
        self.said.append((line, kind, chime))
        return 2.0


class World:
    """Everything an end-to-end announcer test needs, on a simulated clock."""

    def __init__(self, tmp_path: Any, start: float, *, with_client: bool = True) -> None:
        self.clock = Clock(start)
        self.mom, self.focus, self.fh, self.vit = FakeMomentum(), FakeFocus(), FakeFH(), FakeVitalis()
        env = ToolEnv(momentum=self.mom, focus_shield=self.focus, business_hub=self.fh, vitalis=self.vit)
        self.rt = build_runtime(
            db_path=tmp_path / "a.db", env=env, llm=None, ops=FakeOpsService(), ingest=FakeIngestService()
        )
        self.sys, self.notifier, self.client = FakeSys(), FakeNotifier(), FakeClient()
        self.svc: AnnouncerService = build_announcer(
            self.rt, self.notifier, sysprobe=self.sys, clock=self.clock
        )
        if with_client:
            self.svc.clients.clients.append(self.client)  # type: ignore[arg-type]

    def remind(self, iid: int, title: str, due: float, status: str = "pending") -> None:
        self.mom.rows.append({"id": iid, "title": title, "due_utc": int(due), "status": status})

    async def tick(self, to: float | None = None) -> Any:
        if to is not None:
            self.clock.to(to)
        return await self.svc.tick()

    @property
    def said(self) -> list[str]:
        return [s[0] for s in self.client.said]

    def row(self, key: str) -> Any:
        return self.svc.store.get(key)
