"""The model stream never asked for token usage, so `stats["prompt"]` stayed 0 on servers that report it only on
request, and cached prompt tokens were not read at all. Numbers only are kept; a server that refuses the option is
asked without it from then on."""

from __future__ import annotations

import asyncio
import json
import logging

import httpx
import pytest

from personal_assistant.agent.llm import LLMClient, LLMError
from personal_assistant.config import LLMConfig

TEXT = 'data: {"choices": [{"delta": {"content": "Hello."}, "finish_reason": "stop"}]}\n\n'
DONE = "data: [DONE]\n\n"


def _usage(use: object, **extra: object) -> str:
    return "data: " + json.dumps({"choices": [], "usage": use, **extra}) + "\n\n"


class Server:
    def __init__(self, body: str, refuse: tuple[int, ...] = (), always: int | None = None) -> None:
        self.body, self.refuse, self.always = body, refuse, always
        self.seen: list[dict[str, object]] = []

    def client(self) -> LLMClient:
        cfg = LLMConfig(base_url="http://127.0.0.1:1/v1", api_key="k", model="m", source="env")
        return LLMClient(cfg, transport=httpx.MockTransport(self.handle))

    def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.seen.append(body)
        if self.always:
            return httpx.Response(self.always, json={"error": "no"})
        if self.refuse and "stream_options" in body:
            return httpx.Response(self.refuse[0], json={"error": "unknown field stream_options"})
        return httpx.Response(200, content=self.body.encode(), headers={"content-type": "text/event-stream"})


def _say(llm: LLMClient) -> str:
    async def go() -> str:
        return "".join(
            [str(v) async for k, v in llm.stream([{"role": "user", "content": "hi"}], []) if k == "text"]
        )

    return asyncio.run(go())


def test_the_stream_asks_for_usage_and_keeps_prompt_and_cached_tokens(
    caplog: pytest.LogCaptureFixture,
) -> None:
    use = {"prompt_tokens": 9000, "completion_tokens": 12, "prompt_tokens_details": {"cached_tokens": 8200}}
    srv = Server(TEXT + _usage(use) + DONE)
    llm = srv.client()
    with caplog.at_level(logging.INFO, logger="personal_assistant.agent.llm"):
        assert _say(llm) == "Hello."
    assert srv.seen[0]["stream_options"] == {"include_usage": True}
    assert (llm.stats["prompt"], llm.stats["cached"], llm.stats["completion"]) == (9000, 8200, 12)
    assert (
        llm.last_usage == {"prompt": 9000, "completion": 12, "cached": 8200} and llm.stats["usage_calls"] == 1
    )
    assert "prompt 9000 (cached 8200)" in caplog.text and "Hello" not in caplog.text
    _say(llm)
    assert llm.stats["prompt"] == 18000 and llm.stats["usage_calls"] == 2


def test_running_totals_on_every_chunk_are_counted_once() -> None:
    a, b = {"prompt_tokens": 50, "completion_tokens": 1}, {"prompt_tokens": 50, "completion_tokens": 7}
    llm = Server(_usage(a) + TEXT + _usage(b) + DONE).client()
    _say(llm)
    assert (llm.stats["prompt"], llm.stats["completion"], llm.stats["usage_calls"]) == (50, 7, 1)


@pytest.mark.parametrize(
    "use",
    [None, [], "many", {"prompt_tokens": "9"}, {"prompt_tokens": -4}, {"prompt_tokens_details": [1]}, {}],
)
def test_missing_or_malformed_usage_never_breaks_an_answer(use: object) -> None:
    llm = Server(TEXT + _usage(use) + 'data: {"choices": null, "usage": null}\n\n' + DONE).client()
    assert _say(llm) == "Hello."
    assert llm.stats["prompt"] == llm.stats["cached"] == 0


@pytest.mark.parametrize("status", [400, 422])
def test_a_server_that_refuses_the_option_is_asked_without_it_from_then_on(status: int) -> None:
    srv = Server(TEXT + DONE, refuse=(status,))
    llm = srv.client()
    assert _say(llm) == "Hello." and _say(llm) == "Hello."
    assert ["stream_options" in b for b in srv.seen] == [True, False, False]
    assert llm.last_usage is None


def test_another_400_is_still_an_error_and_does_not_switch_usage_off() -> None:
    srv = Server("", always=400)
    llm = srv.client()
    with pytest.raises(LLMError) as e:
        _say(llm)
    assert e.value.code == "unsupported" and len(srv.seen) == 1 and llm.usage_supported


def test_a_server_error_is_not_sent_twice() -> None:
    srv = Server("", always=503)
    with pytest.raises(LLMError):
        _say(srv.client())
    assert len(srv.seen) == 1
