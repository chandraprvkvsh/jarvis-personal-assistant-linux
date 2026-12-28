# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""The quick "add task" answered `task_id: null`. The id came from a read-only title lookup that misses when
the Planner cleaned the title (or its database is not where the assistant looks). The Planner now names the row it created
(`X-Task-Id`); the assistant takes the id from there and only falls back to the lookup for an older Planner.
The real Planner is covered in tests/e2e_scenarios/test_fresh_install_real.py."""

from __future__ import annotations

import httpx
import pytest

from personal_assistant.adapters.base import SourceCfg
from personal_assistant.adapters.momentum import MomentumAdapter
from personal_assistant.adapters.quick_writes import QuickWrites

pytestmark = pytest.mark.anyio
URL = "http://127.0.0.1:28911"


def _planner(header: dict[str, str]):
    def app(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, headers={"set-cookie": "momentum_csrf=tok; HttpOnly"})
        return httpx.Response(303, headers={"location": "/?flash=x", **header})

    return httpx.MockTransport(app)


def _cfg(tmp_path):
    return SourceCfg("momentum", URL, tmp_path / "no-such-planner.db")


async def test_quick_task_id_comes_from_the_planner_answer(tmp_path):
    w = QuickWrites({"momentum": _cfg(tmp_path)}, transports={"momentum": _planner({"X-Task-Id": "42"})})
    assert await w.add_task("  Ring   the vet ", None) == {"id": 42}


async def test_quick_task_without_the_header_falls_back_to_the_lookup(tmp_path):
    w = QuickWrites({"momentum": _cfg(tmp_path)}, transports={"momentum": _planner({})})
    assert await w.add_task("Ring the vet", None) == {
        "id": None
    }  # older Planner, unreadable database: still saved


async def test_chat_add_task_id_comes_from_the_planner_answer(tmp_path):
    a = MomentumAdapter(_cfg(tmp_path), transport=_planner({"X-Task-Id": "7"}))
    assert await a.add_task("Ring the vet") == {"id": 7}


async def test_garbage_header_is_not_an_id(tmp_path):
    w = QuickWrites({"momentum": _cfg(tmp_path)}, transports={"momentum": _planner({"X-Task-Id": "7; drop"})})
    assert await w.add_task("Ring the vet", None) == {"id": None}
