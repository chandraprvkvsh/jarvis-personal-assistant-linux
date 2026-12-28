# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Fakes web search tests: a scripted model, a scripted SearXNG, a vitalis gate."""

from __future__ import annotations

import json
from typing import Any

import httpx

from personal_assistant.adapters.base import SourceUnavailable
from personal_assistant.adapters.vitalis_safety import SafetyResult
from personal_assistant.adapters.web_search import SearxClient
from personal_assistant.agent.llm import LLMClient
from personal_assistant.agent.services import build_runtime
from personal_assistant.config import LLMConfig
from personal_assistant.contracts.fakes import FakeIngestService, FakeOpsService
from personal_assistant.security.safe_fetch import FetchRefused
from personal_assistant.tools.base import ToolEnv


def sse(*chunks: dict[str, Any]) -> bytes:
    return ("".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n").encode()


def text_sse(text: str) -> bytes:
    return sse(
        {"choices": [{"delta": {"content": text}}]}, {"choices": [{"delta": {}, "finish_reason": "stop"}]}
    )


def call_sse(name: str, args: dict[str, Any]) -> bytes:
    return sse(
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c1",
                                "function": {"name": name, "arguments": json.dumps(args)},
                            }
                        ]
                    }
                }
            ]
        },
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    )


class Model:
    """Each script item: a str (answer text), bytes (raw SSE) or an int (HTTP status). Every request body is kept."""

    def __init__(self, *script):
        self.script = list(script)
        self.requests: list[dict[str, Any]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        self.requests.append(body)
        item = self.script.pop(0) if self.script else "Okay."
        if isinstance(item, int):
            return httpx.Response(item, json={"error": "x"})
        raw = item if isinstance(item, bytes) else text_sse(item)
        return httpx.Response(200, content=raw, headers={"content-type": "text/event-stream"})

    @property
    def calls(self) -> int:
        return len(self.requests)


def result(i: int, *, title=None, content=None, url=None, published=None) -> dict[str, Any]:
    return {
        "url": url or f"https://www.site{i}.com/story/{i}",
        "title": title or f"Story {i}",
        "content": content or f"Snippet {i}.",
        "engine": "mwmbl",
        "publishedDate": published,
    }


class Searx:
    """Scripted SearXNG: each script item is a payload dict, an int status, or an Exception to raise."""

    def __init__(self, *script):
        self.script = list(script)
        self.requests: list[httpx.Request] = []

    async def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        item = self.script.pop(0) if self.script else {"results": []}
        if isinstance(item, Exception):
            raise item
        if isinstance(item, int):
            return httpx.Response(item, json={})
        return httpx.Response(200, json=item)

    @property
    def queries(self) -> list[str]:
        return [str(r.url.params.get("q")) for r in self.requests]


class Extra:
    """Scripted Wikipedia / Open-Meteo / page reader (adapters.open_sources.OpenSources). Default: nothing found."""

    def __init__(self, *, wiki=None, weather=None, pages=None, fail=()):
        self.wiki, self.weather_v, self.pages, self.fail = wiki or [], weather, pages or {}, set(fail)
        self.calls: list[tuple[str, str]] = []

    async def wikipedia(self, q):
        self.calls.append(("wiki", q))
        if "wiki" in self.fail:
            raise SourceUnavailable("down")
        return list(self.wiki)

    async def weather(self, place):
        self.calls.append(("weather", place))
        if "weather" in self.fail:
            raise SourceUnavailable("down")
        return self.weather_v

    async def page(self, url):
        self.calls.append(("page", url))
        if url in self.pages:
            return self.pages[url]
        raise FetchRefused("not scripted")

    def kinds(self, kind):
        return [v for k, v in self.calls if k == kind]


class Safety:
    def __init__(self, rule=None):
        self.rule, self.seen = rule, []

    async def check(self, text, phase):
        self.seen.append((phase, text))
        v = self.rule(text, phase) if self.rule else ("pass", None, None)
        return SafetyResult(*v)


def make_rt(tmp_path, model: Model | None, searx: Searx, *, web_on=True, safety=None, extra=None):
    llm = None
    if model is not None:
        cfg = LLMConfig(base_url="http://127.0.0.1:1/v1", api_key="k", model="m", source="env")
        llm = LLMClient(cfg, transport=httpx.MockTransport(model.handler))
    env = ToolEnv()
    env.web = SearxClient(base_url="http://127.0.0.1:29050", transport=httpx.MockTransport(searx.handler))
    env.web_extra = extra if extra is not None else Extra()
    rt = build_runtime(
        db_path=tmp_path / "a.db", env=env, llm=llm, ops=FakeOpsService(), ingest=FakeIngestService()
    )
    rt.assistant.safety_client = safety or Safety()
    if web_on:
        rt.conn.execute("UPDATE source_policies SET enabled=1, share_with_llm=1 WHERE source='web'")
    return rt


async def turn(rt, text, cid="c", source="text", tts_recent=False):
    return [e async for e in rt.assistant.run_turn(cid, text, source=source, tts_recent=tts_recent)]


def reply(evs) -> str:
    return "".join(e.text for e in evs if e.type == "text_delta")
