# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Advice-mode tests: a throwaway database, a fake model transport, and no real llm.env or credentials."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from personal_assistant import llm_host, paths
from personal_assistant.agent import services
from personal_assistant.agent.llm import LLMClient
from personal_assistant.agent.services import build_runtime
from personal_assistant.config import LLMConfig
from personal_assistant.contracts.fakes import FakeIngestService, FakeOpsService
from personal_assistant.data.db import connect
from personal_assistant.tools.base import ToolEnv

LAN_URL = "http://192.168.1.20:8000/v1"
LAN_HOST = "http://192.168.1.20:8000"


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(services, "load_llm_config", lambda *a, **k: None)
    monkeypatch.setattr(paths, "state_dir", lambda: tmp_path / "state")
    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path / "data")  # the host-hash key lives beside the DB
    for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(k, raising=False)
    llm_host.set_current(None)
    yield
    llm_host.set_current(None)


@pytest.fixture
def conn(tmp_path):
    return connect(tmp_path / "c.db")


def sse(*chunks: dict[str, Any]) -> bytes:
    return ("".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n").encode()


def text_chunks(*parts: str) -> bytes:
    return sse(*({"choices": [{"delta": {"content": p}}]} for p in parts))


def call_chunks(name: str, args: str, cid: str = "c1") -> bytes:
    return sse(
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [{"index": 0, "id": cid, "function": {"name": name, "arguments": args}}]
                    }
                }
            ]
        }
    )


class Model:
    """Scripted model; every request body is kept so a test can look at what was sent."""

    def __init__(self, *script: bytes) -> None:
        self.script = list(script)
        self.requests: list[dict[str, Any]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        self.requests.append(body)
        item = self.script.pop(0) if self.script else text_chunks("done")
        if body.get("stream"):
            return httpx.Response(200, content=item, headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "done"}}]})


def make_rt(tmp_path, base_url: str = LAN_URL, model: Model | None = None):
    cfg = LLMConfig(base_url=base_url, api_key="k", model="m", source="env")
    m = model or Model()
    llm = LLMClient(cfg, transport=httpx.MockTransport(m.handler))
    rt = build_runtime(
        db_path=tmp_path / "a.db", env=ToolEnv(), llm=llm, ops=FakeOpsService(), ingest=FakeIngestService()
    )
    return rt, m
