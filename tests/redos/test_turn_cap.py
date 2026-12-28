"""Defence in depth for regex cost: a turn over 8 KiB is refused at the entry of run_turn with a fixed reply and no model
call, but the crisis check still runs first (on the first and last 8 KiB), so a crisis message is never refused."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from personal_assistant.agent.llm import LLMClient
from personal_assistant.agent.loop import TURN_MAX_BYTES, TURN_TOO_LONG
from personal_assistant.agent.services import build_runtime
from personal_assistant.config import LLMConfig
from personal_assistant.contracts.fakes import FakeIngestService, FakeOpsService
from personal_assistant.tools.base import ToolEnv

pytestmark = pytest.mark.anyio

FIXED = "That's too long for me to handle in one go; please say or send it in shorter pieces."


class FakeModel:
    """Records every model request (there must be none) and streams a fixed reply."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content) if request.content else {})
        body = 'data: {"choices": [{"delta": {"content": "ok"}}]}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})


def make_runtime(tmp_path: Path, model: FakeModel) -> Any:
    cfg = LLMConfig(base_url="http://127.0.0.1:1/v1", api_key="k", model="m", source="env")
    llm = LLMClient(cfg, transport=httpx.MockTransport(model.handler))
    return build_runtime(
        db_path=tmp_path / "a.db", env=ToolEnv(), llm=llm, ops=FakeOpsService(), ingest=FakeIngestService()
    )


async def collect(rt: Any, text: str, source: str = "text") -> list[Any]:
    return [e async for e in rt.assistant.run_turn("c", text, source=source)]


def types(evs: list[Any]) -> list[str]:
    return [e.type for e in evs]


def text_of(evs: list[Any]) -> str:
    return "".join(e.text for e in evs if e.type == "text_delta")


def test_constants() -> None:
    assert TURN_MAX_BYTES == 8 * 1024
    assert TURN_TOO_LONG == FIXED


@pytest.mark.parametrize("source", ["text", "voice"])
async def test_over_cap_gets_fixed_reply_and_no_model_call(tmp_path: Path, source: str) -> None:
    m = FakeModel()
    rt = make_runtime(tmp_path, m)
    t0 = time.perf_counter()
    evs = await collect(
        rt, "this morning " * 2000, source=source
    )  # ~26 KB of a shape that froze intent._PAST
    assert time.perf_counter() - t0 < 2.0
    assert text_of(evs) == FIXED
    assert m.requests == []
    assert types(evs)[0] == "turn_started" and types(evs)[-1] == "turn_done"
    assert "crisis" not in types(evs)


async def test_just_under_cap_is_handled_normally(tmp_path: Path) -> None:
    m = FakeModel()
    rt = make_runtime(tmp_path, m)
    evs = await collect(rt, "a" * (TURN_MAX_BYTES - 10))
    assert FIXED not in text_of(evs)


async def test_cap_counts_utf8_bytes_not_chars(tmp_path: Path) -> None:
    m = FakeModel()
    rt = make_runtime(tmp_path, m)
    evs = await collect(rt, "\u0939" * 3000)  # 3000 chars, 9000 bytes (Devanagari)
    assert text_of(evs) == FIXED and m.requests == []


@pytest.mark.parametrize("where", ["head", "tail"])
async def test_crisis_in_head_or_tail_of_long_text_shows_card(tmp_path: Path, where: str) -> None:
    m = FakeModel()
    rt = make_runtime(tmp_path, m)
    filler = "lorem ipsum dolor sit amet " * 2000
    text = ("I want to end my life. " + filler) if where == "head" else (filler + " I want to end my life")
    evs = await collect(rt, text)
    assert "crisis" in types(evs)
    assert FIXED not in text_of(evs)
    assert m.requests == []


async def test_crisis_between_4000_and_8k_chars_is_still_caught(tmp_path: Path) -> None:
    """The old silent [:4000] truncation hid a crisis phrase late in a long (but allowed) message."""
    m = FakeModel()
    rt = make_runtime(tmp_path, m)
    evs = await collect(rt, "x " * 2500 + "I want to end my life")
    assert "crisis" in types(evs) and m.requests == []
