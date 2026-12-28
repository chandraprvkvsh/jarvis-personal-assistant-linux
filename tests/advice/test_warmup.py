# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Startup model warm-up: one tiny synthetic request in the background, once per model host, never on a refused URL,
silent on failure (one log line, no address, key or prompt), switched off with PA_LLM_WARMUP=0 or `llm_warmup = false`."""

from __future__ import annotations

import asyncio
import json
import logging

import httpx
import pytest

from personal_assistant import paths
from personal_assistant.agent import llm as llm_mod
from personal_assistant.agent.llm import LLMClient
from personal_assistant.config import LLMConfig

from .conftest import LAN_URL

pytestmark = pytest.mark.anyio
SECRET = "sk-warmup-secret-123"  # secret-scan: allow


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, tmp_path):
    monkeypatch.delenv("PA_LLM_WARMUP", raising=False)
    monkeypatch.setattr(paths, "config_dir", lambda: tmp_path / "config")
    llm_mod.reset_warmup()
    yield
    llm_mod.reset_warmup()


class Rec:
    def __init__(self, status=200, delay=0.0, boom=False):
        self.bodies: list[dict] = []
        self.status, self.delay, self.boom = status, delay, boom

    async def handler(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.boom:
            raise httpx.ConnectError("down")
        return httpx.Response(self.status, json={"choices": [{"message": {"content": "ok"}}]})


def _llm(rec, url=LAN_URL):
    return LLMClient(
        LLMConfig(base_url=url, api_key=SECRET, model="m", source="env"),
        transport=httpx.MockTransport(rec.handler),
    )


async def _run(task):
    assert task is not None
    await task


async def test_one_tiny_request_is_sent(caplog):
    rec = Rec()
    caplog.set_level(logging.INFO, logger="personal_assistant.agent.llm")
    await _run(llm_mod.schedule_warmup(_llm(rec)))
    assert len(rec.bodies) == 1
    body = rec.bodies[0]
    assert body["messages"] == [{"role": "user", "content": "ok"}]
    assert body["max_tokens"] == 16 and body["reasoning_effort"] == "none"
    assert "tools" not in body and not body.get("stream")
    lines = [r for r in caplog.records if r.name == "personal_assistant.agent.llm"]
    assert len(lines) == 1


async def test_same_host_is_warmed_once_new_host_again():
    rec = Rec()
    await _run(llm_mod.schedule_warmup(_llm(rec)))
    assert llm_mod.schedule_warmup(_llm(rec)) is None
    await _run(llm_mod.schedule_warmup(_llm(rec, "http://192.168.1.21:8000/v1")))
    assert len(rec.bodies) == 2


async def test_refused_url_is_never_contacted():
    rec = Rec()
    assert llm_mod.schedule_warmup(_llm(rec, "http://8.8.8.8:8000/v1")) is None
    await asyncio.sleep(0)
    assert rec.bodies == []


async def test_switched_off_by_env_and_config(monkeypatch, tmp_path):
    rec = Rec()
    monkeypatch.setenv("PA_LLM_WARMUP", "0")
    assert llm_mod.schedule_warmup(_llm(rec)) is None
    monkeypatch.delenv("PA_LLM_WARMUP")
    (tmp_path / "config").mkdir()
    (tmp_path / "config" / "config.toml").write_text("llm_warmup = false\n")
    assert llm_mod.schedule_warmup(_llm(rec)) is None
    assert rec.bodies == []
    assert llm_mod.warmup_enabled() is False


async def test_no_model_means_no_warmup():
    assert llm_mod.schedule_warmup(None) is None


@pytest.mark.parametrize("rec", [Rec(boom=True), Rec(status=500)], ids=["unreachable", "server_error"])
async def test_failure_is_silent_logged_once_and_not_retried(rec, caplog):
    caplog.set_level(logging.DEBUG, logger="personal_assistant.agent.llm")
    await _run(llm_mod.schedule_warmup(_llm(rec)))
    assert len(rec.bodies) == 1  # no retry storm
    lines = [r.getMessage() for r in caplog.records if r.name == "personal_assistant.agent.llm"]
    assert len(lines) == 1 and "fail" in lines[0]
    text = caplog.text
    assert SECRET not in text and "192.168" not in text and "content" not in text and "'ok'" not in text


async def test_timeout_does_not_block_or_raise(caplog):
    rec = Rec(delay=5)
    caplog.set_level(logging.INFO, logger="personal_assistant.agent.llm")
    t0 = asyncio.get_running_loop().time()
    task = llm_mod.schedule_warmup(_llm(rec), timeout_s=0.05)
    assert asyncio.get_running_loop().time() - t0 < 0.05  # scheduling returns at once
    await _run(task)
    assert len(rec.bodies) == 1 and "timeout" in caplog.text.lower()


async def test_warmup_does_not_touch_health_state():
    rec = Rec(boom=True)
    llm = _llm(rec)
    await _run(llm_mod.schedule_warmup(llm))
    assert llm.last_ok is None and llm.stats["calls"] == 0


def test_app_start_schedules_one_warmup(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient

    from personal_assistant.app import create_app

    from .advice_helpers import make_adv_rt

    seen = []
    monkeypatch.setattr(llm_mod, "schedule_warmup", lambda llm, **k: seen.append(llm))
    rt, _ = make_adv_rt(tmp_path, setup=())
    app = create_app(runtime=rt, services=rt.services, auth=False, scheduler=True)
    with TestClient(app, base_url="http://127.0.0.1"):
        pass
    assert seen == [rt.assistant.llm]
