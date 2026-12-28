# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Planner Balance copies are idempotent on the assistant's side: the form has no Idempotency-Key, so a copy whose reply
was lost is checked in the Planner's database before it is ever posted again."""

from __future__ import annotations

import sqlite3

import httpx
import pytest
from tests.daybook.helpers import Planner, daybook_adapter, needs_daybook

from personal_assistant.agent.daybook.ledger import BalanceLedger
from personal_assistant.agent.daybook.projections import drain
from personal_assistant.tools.base import ToolEnv

pytestmark = [pytest.mark.anyio, pytest.mark.enable_socket, needs_daybook]


class DbPlanner(Planner):
    """The Planner form backed by a real balance_log table; `lose_reply` saves the row, then the reply is lost."""

    def __init__(self, path, lose_reply=0, refuse_connect=0):
        super().__init__()
        self.path, self.lose_reply, self.refuse_connect = path, lose_reply, refuse_connect
        self.cfg.db = path

    def handler(self, req):
        if req.method == "POST" and self.refuse_connect:
            self.refuse_connect -= 1
            raise httpx.ConnectError("refused")
        if req.method == "POST" and not req.url.path.endswith("/delete"):
            from urllib.parse import parse_qsl

            f = dict(parse_qsl(req.content.decode()))
            c = sqlite3.connect(self.path)
            cur = c.execute(
                "INSERT INTO balance_log(kind, local_date, minutes, created_utc) VALUES(?,?,?,0)",
                (f["kind"], f["date"], int(f["minutes"]) if "minutes" in f else None),
            )
            c.commit()
            rid = cur.lastrowid
            c.close()
            self.posts.append(f)
            if self.lose_reply:
                self.lose_reply -= 1
                raise httpx.ReadTimeout("reply lost")
            return httpx.Response(303, headers={"location": "/balance", "x-balance-log-id": str(rid)})
        return super().handler(req)


def _db(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    p = tmp_path / "planner.db"
    c = sqlite3.connect(p)
    c.execute(
        "CREATE TABLE balance_log(id INTEGER PRIMARY KEY, kind TEXT, local_date TEXT, minutes INTEGER, label TEXT,"
        " created_utc INTEGER)"
    )
    c.commit()
    c.close()
    return p


async def _deep_work_pending(tmp_path, env):
    ll = env.daybook
    now = "2026-12-16T21:00:00+05:30"
    ex = await ll.extract("four hours of deep work today", now, "Asia/Kolkata", "typed")
    b = await ll.create_batch(ex["drafts"], now=now, tz="Asia/Kolkata", utterance=ex["utterance"], channel="typed",
                              key="k1-deep-work")  # fmt: skip
    await ll.commit(b["id"], "typed_yes", "c1-commit-key")


def _rows(path):
    c = sqlite3.connect(path)
    n = c.execute("SELECT COUNT(*) FROM balance_log").fetchone()[0]
    c.close()
    return n


async def test_lost_reply_is_checked_in_the_planner_and_never_posted_twice(tmp_path, monkeypatch, srv):
    path = _db(tmp_path, monkeypatch)
    planner = DbPlanner(path, lose_reply=1)
    ll = daybook_adapter(srv)
    env = ToolEnv(daybook=ll, balance=planner)
    env.balance_ledger = BalanceLedger(tmp_path / "ledger.json")
    await _deep_work_pending(tmp_path, env)
    assert (await drain(env)) == {"pending": 1}  # reply lost: outcome unknown, stays pending
    assert _rows(path) == 1
    assert (await drain(env)) == {"written": 1}  # found in the Planner, not posted again
    assert _rows(path) == 1 and len(planner.posts) == 1
    assert [p["state"] for p in srv.projections()] == ["written"]


async def test_connection_refused_is_safe_to_post_again(tmp_path, monkeypatch, srv):
    path = _db(tmp_path, monkeypatch)
    planner = DbPlanner(path, refuse_connect=1)
    ll = daybook_adapter(srv)
    env = ToolEnv(daybook=ll, balance=planner)
    env.balance_ledger = BalanceLedger(tmp_path / "ledger.json")
    await _deep_work_pending(tmp_path, env)
    assert (await drain(env)) == {"pending": 1}
    assert (await drain(env)) == {"written": 1}
    assert _rows(path) == 1


async def test_unreadable_planner_db_never_risks_a_second_copy(tmp_path, monkeypatch, srv):
    path = _db(tmp_path, monkeypatch)
    planner = DbPlanner(path, lose_reply=1)
    ll = daybook_adapter(srv)
    env = ToolEnv(daybook=ll, balance=planner)
    env.balance_ledger = BalanceLedger(tmp_path / "ledger.json")
    await _deep_work_pending(tmp_path, env)
    await drain(env)
    planner.cfg.db = tmp_path / "missing.db"
    assert (await drain(env)) == {"skipped": 1}
    assert _rows(path) == 1
    p = srv.projections()[0]
    assert p["state"] == "skipped" and p["reason"] == "unclear_check_planner"


async def test_ledger_file_is_private(tmp_path):
    led = BalanceLedger(tmp_path / "l" / "ledger.json")
    led.posting("k", 3)
    led.done("k", "7")
    assert (tmp_path / "l" / "ledger.json").stat().st_mode & 0o077 == 0
    assert led.get("k")["ref"] == "7"
