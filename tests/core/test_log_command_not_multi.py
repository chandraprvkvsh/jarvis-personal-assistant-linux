""" "log two hours of deep work on the pitch deck" is one command the fast router files as
balance.log. Domain routing scored it focus + productivity, took the two-domain path and handed it to the model, which
answered "I can't log that myself: say it as a command" (it was the command).

One explicit log command the fast router matches, with no personal or health part, is left to the fast router."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from tests.core.helpers import collect, make_runtime

from personal_assistant.agent import router


class _Model:
    """Any model call here is the defect: the command must not reach it."""

    calls = 0

    async def chat(self, *a: Any, **k: Any) -> Any:
        _Model.calls += 1
        raise AssertionError("the model was asked")

    stream = complete = chat


@pytest.mark.parametrize(
    "text",
    [
        "log two hours of deep work on the pitch deck",
        "log 2 hours of deep work on the pitch deck",
        "log ninety minutes of deep work",
    ],
)
def test_a_deep_work_log_is_the_fast_routers(tmp_path: Path, text: str) -> None:
    m = router.route(text)
    assert isinstance(m, router.Match) and m.tool == "balance.log"

    async def go() -> list[tuple[str, str]]:
        rt = make_runtime(tmp_path, None)
        await collect(rt, text, source="voice")
        return [
            (str(r[0]), str(r[1]))
            for r in rt.conn.execute("SELECT event, outcome FROM audit_log ORDER BY id")
        ]

    audit = asyncio.run(go())
    assert ("advise", "answer") not in audit, audit  # not the advice/planner answer
    assert not any(ev == "route" and "+" in out for ev, out in audit), audit  # not the two-domain path
