# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Shared fakes for the end-to-end advice tests: services, a vitalis gate, a model that records every request body."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import httpx

from personal_assistant import llm_host
from personal_assistant.adapters.vitalis_safety import SafetyResult, SafetyUnavailable
from personal_assistant.agent.llm import LLMClient
from personal_assistant.agent.services import build_runtime
from personal_assistant.config import LLMConfig, user_tz
from personal_assistant.contracts.fakes import FakeIngestService, FakeOpsService
from personal_assistant.security import advice_setup
from personal_assistant.tools import access
from personal_assistant.tools.base import ToolEnv
from personal_assistant.voice.speak import normalise

from .conftest import LAN_URL, text_chunks

NOW = datetime(2026, 12, 22, 15, 0, tzinfo=user_tz())  # a Tuesday afternoon
CONFIRM_WORD = "192.168.1.20"  # the full LAN host in conftest (typed to confirm)


class Mom:
    """momentum: the adapter methods the pack reads, plus the writes the loop can queue."""

    def __init__(self, tasks=None, goals=None, stale=0, down=False):
        self._tasks = (
            tasks
            if tasks is not None
            else [
                {"id": 1, "title": "Finish the investor deck", "due_date": "2026-12-24"},
                {"id": 2, "title": "Review pull requests", "due_date": "2026-12-23"},
            ]
        )
        self._goals = goals if goals is not None else [{"id": 1, "statement": "Launch the beta by January"}]
        self._stale, self.down, self.reminders, self.added = stale, down, [], []

    def _chk(self):
        if self.down:
            raise ConnectionError("planner down")

    async def goals(self):
        self._chk()
        return self._goals

    async def tasks(self, limit=20):
        self._chk()
        return self._tasks

    async def stale_tasks(self, older_than_days=14, limit=20):
        self._chk()
        return [{"id": 90 + i} for i in range(self._stale)]

    async def time_blocks_today(self):
        self._chk()
        return []

    async def add_reminder(self, title, when):
        self.reminders.append((title, when))
        return {"id": 1}

    async def add_task(self, title, next_action, est, due):
        self.added.append(title)
        return {"id": 9}


class FH:
    def __init__(self, down=False, notes="", counts=None, empty=False):
        self.down, self.notes, self.counts, self.empty = down, notes, counts or {"open_deals": 4}, empty
        self.logged: list[Any] = []

    async def summary(self):
        if self.down:
            raise ConnectionError("down")
        return {} if self.empty else {"pipeline": self.counts, "followups": {"overdue": 2}}

    async def deadlines(self):
        if self.down:
            raise ConnectionError("down")
        if self.empty:
            return []
        return [{"title": "Grant A", "days_left": 5, "stage": "draft", "notes": self.notes}]

    async def log_interaction(self, body, key):
        self.logged.append((body, key))
        return {"id": 3, "write_id": 8, "undo_until_utc": 9999999999}


class FG:
    def __init__(self, gym=3, down=False, empty=False):
        self.gym, self.down, self.empty, self.logged, self.undone = gym, down, empty, [], []

    async def status(self):
        if self.down:
            raise ConnectionError("down")
        return {} if self.empty else {"gym_sessions": self.gym, "distractions_today": 4}

    async def log_life(self, body, key):
        self.logged.append((body, key))
        self.gym += 1
        return {"write_id": 7, "undo_until_utc": 9999999999}

    async def undo(self, wid):
        self.undone.append(wid)


class Vit:
    def __init__(self):
        self.logged: list[Any] = []

    async def today(self):
        return {"notifications": [{"title": "CANARY_HEALTH_TITLE"}], "proposals_pending": 1}

    async def quick_log(self, *a, **k):
        self.logged.append((a, k))
        return {"id": 1}


class Safety:
    """A stand-in for vitalis' gate: `rule(text, phase) -> (verdict, category, copy_key)`, or unavailable."""

    def __init__(self, rule=None, unavailable=False):
        self.rule, self.unavailable, self.seen = rule, unavailable, []

    async def check(self, text, phase):
        self.seen.append((phase, text))
        if self.unavailable:
            raise SafetyUnavailable("unreachable")
        v = self.rule(text, phase) if self.rule else ("pass", None, None)
        return SafetyResult(*v)


class Model:
    """Scripted model: each item is a string (the answer) or an int (an HTTP error); every request body is kept."""

    def __init__(self, *script):
        self.script = list(script)
        self.requests: list[dict[str, Any]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        self.requests.append(body)
        item = self.script.pop(0) if self.script else "Okay."
        if isinstance(item, int):
            return httpx.Response(item, json={"error": "x"})
        return httpx.Response(200, content=text_chunks(item), headers={"content-type": "text/event-stream"})

    @property
    def calls(self) -> int:
        return len(self.requests)

    def prompt_text(self, i: int = -1) -> str:
        return json.dumps(self.requests[i]["messages"])


def freeze_clock(monkeypatch, now=NOW):
    """The real clock decides "already passed" and whether a read-back says the year; tests with fixed dates need both
    at their own date, or they start failing once that date (or its year) is over."""

    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return now.astimezone(tz) if tz else now.replace(tzinfo=None)

    monkeypatch.setattr(normalise, "datetime", Frozen)
    monkeypatch.setattr(access, "_now", lambda: now)


def make_adv_rt(
    tmp_path,
    *script,
    env=None,
    safety=None,
    setup=("general", "startup", "health", "relationship"),
    model=None,
):
    model = model or Model(*script)
    cfg = LLMConfig(base_url=LAN_URL, api_key="k", model="m", source="env")
    llm = LLMClient(cfg, transport=httpx.MockTransport(model.handler))
    env = env or ToolEnv(momentum=Mom(), business_hub=FH(), focus_shield=FG())
    rt = build_runtime(
        db_path=tmp_path / "a.db", env=env, llm=llm, ops=FakeOpsService(), ingest=FakeIngestService()
    )
    assert llm_host.current() is not None
    if setup:
        advice_setup.apply_setup(
            rt.conn, set(setup), CONFIRM_WORD if {"health", "relationship"} & set(setup) else ""
        )
    rt.assistant.clock = lambda: NOW
    rt.assistant.safety_client = safety or Safety()
    return rt, model


async def say(rt, text, cid="c", source="text"):
    return [e async for e in rt.assistant.run_turn(cid, text, source=source)]


def reply(evs) -> str:
    return "".join(e.text for e in evs if e.type == "text_delta")


def kinds(evs):
    return [e.type for e in evs]


def last_message_id(evs) -> int:
    return [e for e in evs if e.type == "turn_done"][-1].message_id
