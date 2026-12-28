# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""The two steps of "add a task to X and then tell me what time it is" both run, each through its own gate."""

from __future__ import annotations

import pytest

from .helpers import collect, make_runtime

pytestmark = pytest.mark.anyio


async def test_the_task_is_added_and_the_time_is_said(tmp_path):
    rt = make_runtime(tmp_path, None)
    evs = await collect(rt, "add a task to call the bank and then tell me what time it is")
    said = " ".join(getattr(e, "text", "") for e in evs)
    tools = [r["tool"] for r in rt.conn.execute("SELECT tool FROM actions ORDER BY rowid")]
    assert tools == ["momentum.add_task"], (tools, said)  # the clock is a read: it leaves no action row
    args = rt.conn.execute("SELECT args_json FROM actions WHERE tool='momentum.add_task'").fetchone()[0]
    assert '"call the bank"' in args and "time it is" not in args
    assert "It is " in said
