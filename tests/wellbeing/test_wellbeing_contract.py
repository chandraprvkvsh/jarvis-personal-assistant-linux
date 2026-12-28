"""Contract tests: streams recorded from a real Project Wellbeing build (test copy, fake model, synthetic questions) are
replayed through the real adapter and tools. CI without Docker still checks the event shapes Wellbeing really sends.
Re-record with PA_WELLBEING_E2E=1 PA_WELLBEING_RECORD=1 (see test_wellbeing_e2e.py)."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from tests.wellbeing.test_wellbeing_tools import Safety

from personal_assistant.adapters.base import SourceCfg
from personal_assistant.adapters.wellbeing import WellbeingAdapter
from personal_assistant.tools.base import Ctx, ToolEnv
from personal_assistant.tools.definitions import build_registry

pytestmark = pytest.mark.anyio
FIX = Path(__file__).parent / "fixtures"


def _adapter(name: str, safety=None) -> WellbeingAdapter:
    raw = (FIX / name).read_bytes()

    def h(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/api/health":
            return httpx.Response(200, content=(FIX / "health.json").read_bytes(),
                                  headers={"content-type": "application/json"})  # fmt: skip
        return httpx.Response(200, content=raw, headers={"content-type": "text/event-stream; charset=utf-8"})

    return WellbeingAdapter(SourceCfg(name="wellbeing", url="http://127.0.0.1:3000"), transport=httpx.MockTransport(h),
                            safety=safety or Safety())  # fmt: skip


def test_fixtures_are_real_recordings():
    for name in ("ask.sse", "research.sse", "model_error.sse"):
        raw = (FIX / name).read_bytes()
        assert raw.startswith(b"data: ") or raw.startswith(b": "), name
        types = {json.loads(line[6:])["type"] for line in raw.splitlines() if line.startswith(b"data: ")}
        assert "meta" in types, name
    assert json.loads((FIX / "health.json").read_text())["status"] == "ok"


async def test_research_recording_parses_with_cited_source():
    res = await _adapter("research.sse").ask("q", research=True)
    assert res["complete"] and res["answer"] and "error" not in res
    assert res["sources"] and all(s["url"].startswith("https://") and s["cited"] for s in res["sources"])


async def test_ask_recording_parses():
    res = await _adapter("ask.sse").ask("q")
    assert res["answer"].strip() and res["status"] == "complete"


async def test_model_error_recording_is_not_shown_as_an_answer():
    res = await _adapter("model_error.sse").ask("q")
    t = build_registry().get("wellbeing.ask")
    out = await t.run(
        t.spec.args_model(question="q"),
        Ctx(
            turn_id=uuid4(),
            idempotency_key="k",
            tainted=False,
            env=ToolEnv(wellbeing=_adapter("model_error.sse")),
        ),
    )
    assert res.get("error") or res["status"] == "error" or not out.ok or "could not" in out.summary.lower()
    assert "Project Wellbeing" in out.summary


async def test_research_recording_through_the_tool_is_gated_and_spoken():
    saf = Safety()
    t = build_registry().get("wellbeing.research")
    out = await t.run(
        t.spec.args_model(question="What does the research say about magnesium for sleep?"),
        Ctx(
            turn_id=uuid4(),
            idempotency_key="k",
            tainted=False,
            env=ToolEnv(wellbeing=_adapter("research.sse", saf)),
        ),
    )
    assert out.ok and "Sources: example-health.org." in out.summary and saf.texts
    assert "[W" not in out.summary and "http" not in out.summary


async def test_health_recording():
    st = await _adapter("ask.sse").status()
    assert st["state"] == "ok" and st["db"] is True and st["model_configured"] is True
