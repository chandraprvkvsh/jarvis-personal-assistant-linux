# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Advice latency: no second model call for an ungrounded number when the sentence can be replaced, the advice request
carries a low output cap and temperature, and an answer cut off at that cap is never shown (rules-only text instead)."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from personal_assistant.agent import advise as advise_mod
from personal_assistant.agent.advise import NO_NUMBER
from personal_assistant.agent.llm import LLMClient
from personal_assistant.config import LLMConfig

from .advice_helpers import NOW, Safety
from .conftest import LAN_URL, sse

pytestmark = pytest.mark.anyio
_INTENT = SimpleNamespace(domains=(), sensitivities=())
Q = "should I do the deck or the grant first?"


async def _tasks(_q):
    return [{"id": 1, "title": "Finish the investor deck", "due_date": "2026-12-24"}]


def _sources():
    from personal_assistant.agent.context_pack import adapter_sources

    class Mom:
        async def tasks(self, limit=20):
            return await _tasks("")

        async def goals(self):
            return []

        async def stale_tasks(self, older_than_days=14, limit=20):
            return []

        async def time_blocks_today(self):
            return []

    return adapter_sources(momentum=Mom())


class Server:
    """A fake OpenAI-compatible stream: each script item is (text, finish_reason)."""

    def __init__(self, *script):
        self.script = list(script)
        self.bodies: list[dict] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        text, finish = self.script.pop(0) if self.script else ("Okay.", "stop")
        chunks: list[dict[str, Any]] = [
            {"choices": [{"delta": {"content": text}}]},
            {"choices": [{"delta": {}, "finish_reason": finish}]},
        ]
        return httpx.Response(200, content=sse(*chunks), headers={"content-type": "text/event-stream"})


def _ctx(llm):
    return advise_mod.AdviseCtx(
        llm=llm,
        consent={"general": True, "startup": True, "health": False, "relationship": False},
        clock=lambda: NOW,
        sources=_sources(),
        safety_client=Safety(),
    )


def _client(server):
    cfg = LLMConfig(base_url=LAN_URL, api_key="k", model="m", source="env")
    return LLMClient(cfg, transport=httpx.MockTransport(server.handler))


async def test_ungrounded_sentence_is_replaced_without_a_second_call():
    server = Server(("You have 9 tasks open [c1]. Finish the deck first [c1].", "stop"))
    res = await advise_mod.advise(Q, _INTENT, _ctx(_client(server)))
    assert len(server.bodies) == 1 and res.model_calls == 1 and not res.retried
    assert "number_replaced" in res.flags and "number_retry" not in res.flags
    assert NO_NUMBER in res.text and "9" not in res.text and "Finish the deck first" in res.text


async def test_retry_only_when_replacing_would_leave_nothing():
    server = Server(("You have 9 tasks open [c1].", "stop"), ("Finish the deck first [c1].", "stop"))
    res = await advise_mod.advise(Q, _INTENT, _ctx(_client(server)))
    assert len(server.bodies) == 2 and res.retried and "number_retry" in res.flags
    assert res.text.endswith("Finish the deck first [c1].") and "9" not in res.text


async def test_advice_request_carries_the_output_cap_and_temperature():
    server = Server(("Finish the deck first [c1].", "stop"))
    await advise_mod.advise(Q, _INTENT, _ctx(_client(server)))
    body = server.bodies[0]
    assert body["max_tokens"] == advise_mod.ADVICE_MAX_TOKENS
    assert body["temperature"] == advise_mod.ADVICE_TEMPERATURE
    assert body["reasoning_effort"] == "none" and "tools" not in body and body["stream"] is True
    assert advise_mod.ADVICE_MAX_TOKENS <= 400


async def test_truncated_answer_falls_back_to_rules_only_text():
    server = Server(("Finish the deck first [c1]. Then I would also suggest that you", "length"))
    res = await advise_mod.advise(Q, _INTENT, _ctx(_client(server)))
    assert res.kind == "rules_only" and "truncated" in res.flags
    assert "I would also suggest" not in res.text and "Finish the investor deck" in res.text
    assert len(server.bodies) == 1  # no retry after a cut-off answer


async def test_a_dropped_connection_falls_back_to_rules_only_text():
    half = b'data: {"choices": [{"delta": {"content": "Finish the deck first [c1]. Then I would also"}}]}\n\n'
    cfg = LLMConfig(base_url=LAN_URL, api_key="k", model="m", source="env")
    llm = LLMClient(cfg, transport=httpx.MockTransport(lambda _req: httpx.Response(200, content=half)))
    res = await advise_mod.advise(Q, _INTENT, _ctx(llm))
    assert res.kind == "rules_only" and "truncated" not in res.flags
    assert "I would also" not in res.text and "cut off" not in res.text


async def test_truncated_retry_keeps_the_replaced_first_answer():
    server = Server(
        ("You have 9 tasks open [c1].", "stop"), ("Finish the deck first [c1]. And then", "length")
    )
    res = await advise_mod.advise(Q, _INTENT, _ctx(_client(server)))
    assert len(server.bodies) == 2 and "And then" not in res.text and "9" not in res.text
    # what is stored and one question, not only a note that a number was left out
    assert "Finish the investor deck" in res.text and "?" in res.text and res.kind == "answer"


async def test_fake_model_without_params_still_works():
    class Old:
        calls = 0

        async def stream(self, messages, tools):
            Old.calls += 1
            yield ("done", {"text": "Finish the deck first [c1]."})

    res = await advise_mod.advise(Q, _INTENT, _ctx(Old()))
    assert res.kind == "answer" and Old.calls == 1


async def test_client_stream_reports_finish_reason_and_filters_params():
    server = Server(("Hi.", "length"))
    llm = _client(server)
    out = [
        v
        async for k, v in llm.stream(
            [{"role": "user", "content": "x"}],
            [],
            params={"max_tokens": 50, "temperature": 0.2, "model": "evil"},
        )
        if k == "done"
    ]
    assert out[0]["finish_reason"] == "length"
    assert server.bodies[0]["model"] == "m" and server.bodies[0]["max_tokens"] == 50
