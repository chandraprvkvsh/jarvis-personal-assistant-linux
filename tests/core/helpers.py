import json
from typing import Any, cast

import httpx

from personal_assistant.agent.llm import LLMClient
from personal_assistant.agent.services import build_runtime
from personal_assistant.config import LLMConfig
from personal_assistant.contracts.fakes import FakeIngestService, FakeOpsService
from personal_assistant.tools.base import ToolEnv


def sse(*chunks: dict[str, Any]) -> bytes:
    return ("".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n").encode()


def text_chunks(*parts: str) -> bytes:
    return sse(*({"choices": [{"delta": {"content": p}}]} for p in parts))


def call_chunks(name: str, args_parts: list[str], cid: str = "c1") -> bytes:
    first = {
        "choices": [
            {
                "delta": {
                    "tool_calls": [
                        {"index": 0, "id": cid, "function": {"name": name, "arguments": args_parts[0]}}
                    ]
                }
            }
        ]
    }
    rest = [
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": a}}]}}]}
        for a in args_parts[1:]
    ]
    return sse(first, *rest)


class FakeModel:
    """Scripted responses; each item is bytes (200 SSE), int (status) or a callable(request)->Response."""

    def __init__(self, *script):
        self.script = list(script)
        self.requests: list[dict[str, Any]] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        self.requests.append(body)
        item = self.script.pop(0) if self.script else text_chunks("done")
        if callable(item):
            return cast(httpx.Response, item(request))
        if isinstance(item, int):
            return httpx.Response(item, json={"error": "x"})
        if body.get("stream"):
            return httpx.Response(200, content=item, headers={"content-type": "text/event-stream"})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": item.decode() if isinstance(item, bytes) else item}}]},
        )


def make_runtime(tmp_path, model: FakeModel | None, env: ToolEnv | None = None, **kw):
    llm = None
    if model is not None:
        cfg = LLMConfig(base_url="http://127.0.0.1:1/v1", api_key="k", model="m", source="env")
        llm = LLMClient(cfg, transport=httpx.MockTransport(model.handler))
    rt = build_runtime(
        db_path=tmp_path / "a.db",
        env=env or ToolEnv(),
        llm=llm,
        ops=FakeOpsService(),
        ingest=FakeIngestService(),
    )
    for k, v in kw.items():
        setattr(rt.assistant, k, v)
    return rt


async def collect(rt, text, cid="c", source="text"):
    return [e async for e in rt.assistant.run_turn(cid, text, source=source)]


def types(evs):
    return [e.type for e in evs]


def grant_bound(conn, *cats: str) -> None:
    """Test shortcut for what `pa advice setup` does: allow health/relationship for the live model host. (`ConsentStore.set`
    refuses to allow these since the advice-layer review, M2.)"""
    from personal_assistant import llm_host
    from personal_assistant.security.consent import ConsentStore

    st = ConsentStore(conn)
    stored, _host, _g = st.stored()
    host = llm_host.current()
    assert host is not None, "grant_bound needs a model host (build the runtime with a model)"
    st.bind({**stored, **dict.fromkeys(cats, True)}, host)
