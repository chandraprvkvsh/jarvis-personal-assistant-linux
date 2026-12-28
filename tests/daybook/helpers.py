# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs, disable-error-code="type-arg,no-any-return,attr-defined,arg-type"
"""Shared harness for the life logger tests: a fake daybook (ASGI, in memory), fake target apps that record writes, a
model that answers the structuring request (scripted or an oracle), and a runtime wired like the real one."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
from tests import _ports

from personal_assistant import llm_host
from personal_assistant.adapters.base import SourceCfg
from personal_assistant.adapters.daybook import DaybookAdapter
from personal_assistant.agent.llm import LLMClient
from personal_assistant.agent.services import build_runtime
from personal_assistant.config import LLMConfig
from personal_assistant.contracts.fakes import FakeIngestService, FakeOpsService
from personal_assistant.security import advice_setup
from personal_assistant.tools.base import ToolEnv

LAN_URL = "http://192.168.1.20:8000/v1"
CONFIRM_WORD = "192.168.1.20"
TZ = ZoneInfo("Asia/Kolkata")
DAYBOOK_EVALS = Path(
    os.environ.get("DAYBOOK_EVALS", str(Path(__file__).resolve().parents[4] / "daybook" / "evals"))
)


DAYBOOK_SRC = Path(
    os.environ.get("DAYBOOK_SRC", str(Path(__file__).resolve().parents[4] / "daybook" / "src"))
)
HAVE_DAYBOOK = (DAYBOOK_SRC / "daybook" / "web.py").is_file()
needs_daybook = pytest.mark.skipif(not HAVE_DAYBOOK, reason="daybook checkout not found (set DAYBOOK_SRC)")
# never the suite's ports; 28290-28299 are left out: the wiring tests treat them as closed (tests/wiring/conftest.py)
SANDBOX_PORTS = range(28200, 28290)
if os.environ.get("PA_DAYBOOK_TEST_PORTS"):  # an agent's own block, e.g. "28880-28889" (both ends included)
    _lo, _hi = (int(p) for p in os.environ["PA_DAYBOOK_TEST_PORTS"].split("-", 1))
    SANDBOX_PORTS = range(_lo, _hi + 1)


def _free_port() -> int:
    # free right now and claimed between test processes (tests/_ports.py), so two runs never pick the same one
    return _ports.free_port(SANDBOX_PORTS.start, SANDBOX_PORTS.stop - 1)


class RealDaybook:
    """The real daybook (`daybook serve`) from the checkout, on a sandbox port with its own data dir and HOME.
    Tests read its database directly (read-only) to check what was written."""

    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.data = tmp / "lldata"
        self.port = _free_port()
        self.proc: subprocess.Popen[bytes] | None = None
        self.start()

    def start(self) -> None:
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin"),
            "HOME": str(self.tmp / "llhome"),
            "XDG_DATA_HOME": str(self.tmp / "llxdg"),
            "DAYBOOK_DATA_DIR": str(self.data),
            "PYTHONPATH": str(DAYBOOK_SRC),
        }
        code = "import sys; from daybook.cli import main; sys.exit(main(sys.argv[1:]))"
        self.proc = subprocess.Popen(  # noqa: S603 - the checkout's own server, fixed argv
            [sys.executable, "-c", code, "serve", "--port", str(self.port)],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )  # fmt: skip
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            try:
                if httpx.get(f"http://127.0.0.1:{self.port}/api/health", timeout=0.5).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.1)
        self.stop()
        raise RuntimeError("daybook did not start")

    def stop(self) -> None:
        if self.proc is not None:
            self.proc.terminate()
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
            self.proc = None
        _ports.release(self.port)  # a small agent port block is reused test by test

    @property
    def token_file(self) -> Path:
        return self.data / "assistant_token"

    def rows(self, sql: str, args: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        c = sqlite3.connect(f"file:{self.data / 'daybook.db'}?mode=ro", uri=True)
        c.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in c.execute(sql, args)]
        finally:
            c.close()

    def live(self) -> list[dict[str, Any]]:
        return self.rows(
            "SELECT id, type, date, qty, unit, batch_id FROM entries WHERE status='live' ORDER BY rowid"
        )

    def entries(self) -> list[dict[str, Any]]:
        return self.rows(
            "SELECT id, type, date, qty, unit, status, batch_id, category, approval_class FROM entries"
        )

    def projections(self) -> list[dict[str, Any]]:
        return self.rows("SELECT id, entry_id, target, state, reason FROM projections ORDER BY rowid")

    def batch_ids(self) -> set[str]:
        return {r["id"] for r in self.rows("SELECT id FROM batches")}

    def text_columns_hold(self, needle: str) -> bool:
        """True when any text column of any table holds `needle` (decision 5: no utterance text is stored)."""
        c = sqlite3.connect(f"file:{self.data / 'daybook.db'}?mode=ro", uri=True)
        try:
            for (t,) in c.execute("SELECT name FROM sqlite_master WHERE type='table'"):
                for row in c.execute(f"SELECT * FROM {t}"):  # noqa: S608 - table names from sqlite_master
                    if any(isinstance(v, str) and needle.lower() in v.lower() for v in row):
                        return True
            return False
        finally:
            c.close()


def daybook_adapter(srv: RealDaybook) -> DaybookAdapter:
    cfg = SourceCfg.default("daybook")
    cfg.url = f"http://127.0.0.1:{srv.port}"
    cfg.write_token_file = srv.token_file
    return DaybookAdapter(cfg)


class FG:
    """Focus Shield's assistant API, recording writes; `down` raises like an unreachable app."""

    def __init__(self, down=False):
        self.down, self.logged, self.distractions, self.undone, self.keys = down, [], [], [], set()

    async def status(self):
        return {}

    async def log_life(self, body, key):
        from personal_assistant.adapters.base import SourceUnavailable

        if self.down:
            raise SourceUnavailable("the app is not reachable")
        if key not in self.keys:  # Idempotency-Key replay: the same write is not stored twice
            self.keys.add(key)
            self.logged.append(body)
        return {"id": len(self.logged), "write_id": 100 + len(self.logged)}

    async def log_distraction(self, body, key):
        from personal_assistant.adapters.base import SourceUnavailable

        if body.get("category_name") not in ("instagram", "youtube"):
            raise SourceUnavailable("app returned 422 no active category")  # the work app
        self.distractions.append(body)
        return {"id": 1, "write_id": 200}

    async def undo(self, wid):
        self.undone.append(wid)


class Vit:
    def __init__(self, down=False, safety=False):
        self.down, self.safety, self.forms = down, safety, []

    async def today(self):
        return {}

    async def log_form(self, kind, fields):
        from personal_assistant.adapters.base import SourceUnavailable

        if self.down:
            raise SourceUnavailable("the app is not reachable")
        self.forms.append((kind, fields))
        return {"id": len(self.forms), "safety": self.safety, "verified": True}


class Planner:
    """The Planner's `/balance/log` form (CSRF cookie + 303 + X-Balance-Log-Id), recording posts."""

    def __init__(self, down=False):
        self.down, self.posts, self.deleted = down, [], []
        self.cfg = SourceCfg.default("momentum")
        self.cfg.url = "http://127.0.0.1:8765"
        self.transport = httpx.MockTransport(self.handler)

    def handler(self, req: httpx.Request) -> httpx.Response:
        if self.down:
            raise httpx.ConnectError("down")
        if req.method == "GET":
            return httpx.Response(200, headers={"set-cookie": "momentum_csrf=c"})
        if req.url.path.endswith("/delete"):
            self.deleted.append(req.url.path)
            return httpx.Response(303, headers={"location": "/balance"})
        from urllib.parse import parse_qsl

        form = dict(parse_qsl(req.content.decode()))
        form.pop("csrf_token", None)
        self.posts.append(form)
        return httpx.Response(303, headers={"location": "/balance", "x-balance-log-id": str(len(self.posts))})


class StructModel:
    """The LAN model for the structuring request: `answer(utterance) -> dict | str | int` (int: HTTP error).
    Keeps every request body (to check what was sent)."""

    def __init__(self, answer=None):
        self.answer = answer or (lambda u: {"entries": [], "not_a_log": True, "needs_clarification": None})
        self.requests: list[dict[str, Any]] = []
        self.other: list[dict[str, Any]] = []  # any other model call (must stay empty on a log path)

    @staticmethod
    def utterance(body) -> str:
        user = body["messages"][-1]["content"]
        return user.split("<<<\n", 1)[1].rsplit("\n>>>", 1)[0]

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if "<<<\n" not in str(
            body["messages"][-1].get("content")
        ):  # not the structuring request: the chat planner
            self.other.append(body)
            return httpx.Response(200, json={"choices": [{"message": {"content": "OK."}}]})
        self.requests.append(body)
        out = self.answer(self.utterance(body))
        if isinstance(out, int):
            return httpx.Response(out, json={"error": "x"})
        content = out if isinstance(out, str) else json.dumps(out)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def make_rt(tmp_path, srv, *, model=None, purpose=True, categories=("general", "startup", "health", "relationship"),
            fg=None, vit=None, planner=None, now=None):  # fmt: skip
    model = model or StructModel()
    llm = LLMClient(LLMConfig(base_url=LAN_URL, api_key="k", model="m", source="env"),
                    transport=httpx.MockTransport(model.handler))  # fmt: skip
    ll = daybook_adapter(srv)
    planner = planner or Planner()
    env = ToolEnv(daybook=ll, focus_shield=fg or FG(), vitalis=vit or Vit(), balance=planner)
    rt = build_runtime(
        db_path=tmp_path / "a.db", env=env, llm=llm, ops=FakeOpsService(), ingest=FakeIngestService()
    )
    assert llm_host.current() is not None
    cats = set(categories)
    if cats or purpose:
        advice_setup.apply_setup(
            rt.conn, cats, CONFIRM_WORD, purposes={"log_structuring"} if purpose else set()
        )
    clock = {"now": now or datetime(2026, 12, 16, 7, 45, tzinfo=TZ)}
    rt.assistant.clock = lambda: clock["now"]
    return rt, model, srv, clock


async def say(rt, text, cid="c", source="text"):
    return [e async for e in rt.assistant.run_turn(cid, text, source=source)]


def reply(evs) -> str:
    return "".join(e.text for e in evs if e.type == "text_delta")


def proposals(rt, status="proposed"):
    return [
        dict(r)
        for r in rt.conn.execute(
            "SELECT id, tool, args_json, status FROM actions WHERE status=? ORDER BY created_utc, rowid",
            (status,),
        )
    ]


async def click(rt, tool="daybook.log_health"):
    from uuid import UUID

    rows = [r for r in proposals(rt) if r["tool"] == tool]
    assert rows, f"no pending {tool}"
    return await rt.assistant.env.approvals.approve(UUID(rows[-1]["id"]), via="click")


def uid() -> str:
    return uuid.uuid4().hex
