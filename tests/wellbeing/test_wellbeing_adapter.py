"""Project Wellbeing adapter: stream parsing, loopback-only URL, timeouts, errors, health/status (no network)."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from personal_assistant.adapters.base import SourceCfg, SourceUnavailable
from personal_assistant.adapters.breaker import guard
from personal_assistant.adapters.wellbeing import WellbeingAdapter
from personal_assistant.adapters.wellbeing_stream import StreamParser

pytestmark = pytest.mark.anyio
URL = "http://127.0.0.1:28394"


def sse(*events: object, heartbeat: bool = True) -> bytes:
    out = b": heartbeat\n\n" if heartbeat else b""
    for e in events:
        out += b"data: " + (e if isinstance(e, bytes) else json.dumps(e).encode()) + b"\n\n"
    return out


DONE = {
    "type": "done",
    "message": {
        "id": "m",
        "conversationId": "c",
        "role": "assistant",
        "content": "Keep a regular wake time [W1]. A short wind-down helps [W2].",
        "status": "complete",
        "createdAt": "2026-12-23T00:00:00Z",
        "metadata": {
            "webSources": [
                {
                    "url": "https://www.nhs.uk/sleep",
                    "title": "Sleep tips",
                    "domain": "www.nhs.uk",
                    "cited": True,
                },
                {
                    "url": "https://example.org/x",
                    "title": "Consulted only",
                    "domain": "example.org",
                    "cited": False,
                },
            ],
            "degraded": ["rag_failed"],
        },
    },
}


def adapter(handler, **kw) -> WellbeingAdapter:
    return WellbeingAdapter(
        SourceCfg(name="wellbeing", url=URL), transport=httpx.MockTransport(handler), **kw
    )


def test_parser_tolerates_noise_and_prefers_done_text():
    p = StreamParser()
    raw = sse(
        {
            "type": "meta",
            "conversationId": "c1",
            "userMessageId": "u",
            "assistantMessageId": "a",
            "requestId": "r",
        },
        {"type": "delta", "text": "Draft with [W9] fake label"},
        b"{not json",
        {"type": "brand_new_event", "x": 1},
        {"type": "web_source", "source": {"url": "javascript:alert(1)", "title": "bad"}},
        {"type": "web_source", "source": {"url": "https://user:pw@evil.example/", "title": "creds"}},
        {"type": "warning", "code": "web_search_failed", "message": "x"},
        DONE,
    )
    for i in range(0, len(raw), 7):  # arbitrary chunk boundaries
        p.feed(raw[i : i + 7])
    r = p.close()
    assert r.text.startswith("Keep a regular wake time")
    assert [s.domain for s in r.sources] == ["www.nhs.uk"]  # only cited, only safe URLs
    assert r.warnings == ["web_search_failed"] and r.degraded == ["rag_failed"]
    assert r.conversation_id == "c1" and r.done and r.skipped >= 2


def test_parser_without_done_uses_deltas_and_caps_runaway_line():
    p = StreamParser()
    p.feed(sse({"type": "delta", "text": "Part one. "}, {"type": "delta", "text": "Part two."}))
    p.feed(b"data: " + b"x" * (600 * 1024))  # never terminated
    r = p.close()
    assert r.text == "Part one. Part two." and not r.done


async def test_ask_posts_question_without_origin_and_returns_answer():
    seen: list[httpx.Request] = []

    def h(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return httpx.Response(200, content=sse(DONE), headers={"content-type": "text/event-stream"})

    res = await adapter(h).ask("How do I sleep better?")
    req = seen[0]
    body = json.loads(req.content)
    assert req.url.path == "/api/chat" and req.method == "POST"
    assert "origin" not in req.headers and req.headers["host"] == "127.0.0.1:28394"
    assert body["message"] == "How do I sleep better?"
    # Jarvis asks in quick (voice) mode and never lets the question pull in, or be recalled from, other chats
    assert body["overrides"] == {"quick": True, "isolated": True}
    assert res["answer"].startswith("Keep a regular") and res["sources"][0]["domain"] == "www.nhs.uk"
    assert res["complete"] is True


async def test_research_forces_web_search_override():
    bodies: list[dict] = []

    def h(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content))
        return httpx.Response(200, content=sse(DONE))

    await adapter(h).ask("What does the research say about magnesium for sleep?", research=True)
    assert bodies[0]["overrides"] == {"webSearch": True, "quick": True, "isolated": True}


async def test_error_event_is_a_result_not_an_outage():
    def h(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, content=sse({"type": "error", "code": "ai_not_configured", "message": "Set a model."})
        )

    res = await adapter(h).ask("q")
    assert res["error"] == "ai_not_configured" and res["complete"] is False


@pytest.mark.parametrize(
    "url",
    [
        "http://10.0.0.5:3000",
        "http://169.254.169.254",
        "https://wellbeing.example.com",
        "http://127.0.0.1.nip.io:3000",
        "file:///etc/passwd",
    ],
)
async def test_non_loopback_base_url_is_refused_before_any_request(url):
    calls: list[int] = []

    def h(req: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, content=sse(DONE))

    a = WellbeingAdapter(SourceCfg(name="wellbeing", url=url), transport=httpx.MockTransport(h))
    with pytest.raises(SourceUnavailable):
        await a.ask("q")
    with pytest.raises(SourceUnavailable):
        await a.status()
    assert calls == []


async def test_redirect_is_never_followed():
    def h(req: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"location": "http://169.254.169.254/"})

    with pytest.raises(SourceUnavailable):
        await adapter(h).ask("q")


@pytest.mark.parametrize(
    "code,needle", [(403, "refused"), (422, "refused"), (429, "busy"), (500, "error"), (503, "error")]
)
async def test_http_errors_are_plain(code, needle):
    def h(req: httpx.Request) -> httpx.Response:
        return httpx.Response(code, json={"error": {"code": "x", "message": "secret detail"}})

    with pytest.raises(SourceUnavailable) as e:
        await adapter(h).ask("q")
    assert "secret detail" not in str(e.value)
    assert f"returned {code}" in str(e.value)


async def test_connection_refused_is_unavailable():
    def h(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(SourceUnavailable, match="not reachable"):
        await adapter(h).ask("q")


async def test_overall_deadline_bounds_a_slow_stream():
    async def slow():
        yield sse({"type": "status", "stage": "generating"})
        await asyncio.sleep(5)
        yield sse(DONE)

    def h(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=slow())

    with pytest.raises(SourceUnavailable, match="did not answer in time"):
        await adapter(h, deadline_s=0.2).ask("q")


async def test_status_reads_health_and_degraded():
    def h(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/api/health"
        return httpx.Response(
            503,
            json={"status": "degraded", "db": True, "pgvector": False, "migrations": 3, "openaiConfigured": False,
                  "model": "m", "version": "1.2.3", "disk": None, "extra": "ignored"},
        )  # fmt: skip

    st = await adapter(h).status()
    assert st == {"state": "degraded", "db": True, "model_configured": False, "version": "1.2.3"}


async def test_status_tolerates_garbage():
    def h(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>not json</html>")

    st = await adapter(h).status()
    assert st["state"] == "unknown"


async def test_guarded_ask_uses_write_breaker_and_status_read_breaker():
    def h(req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    g = guard(adapter(h), "wellbeing", burst_s=0.0)
    for _ in range(3):
        with pytest.raises(SourceUnavailable):
            await g.ask("q")
    assert g.write_breaker.state() == "open" and g.breaker.state() == "closed"
    with pytest.raises(SourceUnavailable, match="not reachable"):
        await g.ask("q")  # fails at once, no request


async def test_web_off_sends_override_false():
    bodies: list[dict] = []

    def h(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content))
        return httpx.Response(200, content=sse(DONE))

    await adapter(h).ask("how do I wind down", web=False)
    assert bodies[0]["overrides"] == {"webSearch": False, "quick": True, "isolated": True}


async def test_deep_research_drops_quick_mode_and_keeps_the_long_deadline():
    bodies: list[dict] = []

    def h(req: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(req.content))
        return httpx.Response(200, content=sse(DONE))

    await adapter(h).ask("sleep and caffeine", research=True, quick=False)
    assert bodies[0]["overrides"] == {"webSearch": True, "isolated": True}


async def test_quick_requests_use_the_short_deadline():
    a = adapter(lambda req: httpx.Response(200, content=sse(DONE)), deadline_s=180)
    assert a.deadline_for(quick=True) <= 75 and a.deadline_for(quick=False) == 180


async def test_quick_budget_error_event_is_reported_not_raised():
    err = {
        "type": "error",
        "code": "quick_budget_exceeded",
        "message": "That took longer than the quick-answer time limit.",
    }
    res = await adapter(lambda req: httpx.Response(200, content=sse(err))).ask("x?")
    assert res["error"] == "quick_budget_exceeded"


async def test_quick_is_not_sent_unless_opted_in(monkeypatch):
    monkeypatch.delenv("PA_WELLBEING_QUICK", raising=False)
    seen: list[dict[str, object]] = []

    def h(req: httpx.Request) -> httpx.Response:
        seen.append(json.loads(req.content)["overrides"])
        return httpx.Response(200, content=sse({"type": "delta", "text": "Sleep first."}))

    await adapter(h).ask("should I nap?", quick=True)
    assert seen == [{"isolated": True}]


async def test_a_wellbeing_without_quick_mode_is_asked_the_ordinary_way():
    """The public Project Wellbeing refuses unknown override keys with a 400; `isolated` is known, `quick` is not."""
    seen: list[dict[str, object]] = []

    def h(req: httpx.Request) -> httpx.Response:
        o = json.loads(req.content)["overrides"]
        seen.append(o)
        if set(o) - {"webSearch", "rag", "personalContext", "debug", "isolated"}:
            return httpx.Response(400, json={"error": {"code": "bad_request"}})
        return httpx.Response(200, content=sse({"type": "delta", "text": "Sleep first."}))

    out = await adapter(h).ask("should I nap?", quick=True)
    assert "Sleep first." in str(out)
    assert [("quick" in o, o["isolated"]) for o in seen] == [(True, True), (False, True)]


async def test_a_second_refusal_is_an_error():
    n = 0

    def h(_req: httpx.Request) -> httpx.Response:
        nonlocal n
        n += 1
        return httpx.Response(400, json={})

    with pytest.raises(SourceUnavailable):
        await adapter(h).ask("should I nap?", quick=True)
    assert n == 2
