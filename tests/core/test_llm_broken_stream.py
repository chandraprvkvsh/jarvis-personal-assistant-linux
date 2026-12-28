"""a 200 answer that is not a completion stream (a proxy's
HTML error page) gave an EMPTY assistant turn with no error, and a stream that ended mid-answer was shown as if it were
the whole answer."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from personal_assistant.agent.llm import LLMClient, LLMError
from personal_assistant.config import LLMConfig


def _client(body: bytes, ctype: str = "text/event-stream") -> LLMClient:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body, headers={"content-type": ctype})

    cfg = LLMConfig(base_url="http://127.0.0.1:1/v1", api_key="k", model="m", source="env")
    return LLMClient(cfg, transport=httpx.MockTransport(handler))


def _run(llm: LLMClient):
    async def go():
        return [item async for item in llm.stream([{"role": "user", "content": "hi"}], [])]

    return asyncio.run(go())


def _chunk(**delta) -> str:
    return "data: " + json.dumps({"choices": [{"delta": delta}]}) + "\n\n"


def test_a_200_that_is_not_a_completion_is_an_error_not_an_empty_answer():
    llm = _client(b"<html>502 Bad Gateway</html>", "text/html")
    with pytest.raises(LLMError) as e:
        _run(llm)
    assert e.value.code == "bad_response" and e.value.retryable and "could not read" in str(e.value)
    assert llm.last_ok is False


def test_an_empty_body_is_an_error_too():
    with pytest.raises(LLMError) as e:
        _run(_client(b""))
    assert e.value.code == "bad_response"


def test_a_stream_that_ends_mid_answer_says_so_and_drops_half_made_tool_calls():
    body = _chunk(content="The plan is ") + _chunk(
        tool_calls=[{"index": 0, "id": "c1", "function": {"name": "x.y", "arguments": '{"a": '}}]
    )
    items = _run(_client(body.encode()))
    kind, done = items[-1]
    text = "".join(v for k, v in items if k == "text")
    assert kind == "done" and done["finish_reason"] == "cut_off" and done["tool_calls"] == []
    assert text.startswith("The plan is ") and "cut off" in text and "cut off" in done["text"]


@pytest.mark.parametrize(
    "ending",
    [
        "data: [DONE]\n\n",
        "data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}) + "\n\n",
    ],
)
def test_a_properly_ended_stream_is_unchanged(ending):
    items = _run(_client((_chunk(content="Hello") + ending).encode()))
    assert items[0] == ("text", "Hello") and "cut off" not in items[-1][1]["text"]
    assert items[-1][1]["text"] == "Hello"


def test_a_real_empty_completion_is_not_an_error():
    items = _run(
        _client(
            (
                "data: "
                + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]})
                + "\n\ndata: [DONE]\n\n"
            ).encode()
        )
    )
    assert items == [("done", {"text": "", "tool_calls": [], "finish_reason": "stop"})]
