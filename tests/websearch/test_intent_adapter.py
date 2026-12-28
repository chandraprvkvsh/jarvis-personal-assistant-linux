# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Which turns are web searches, what the query is, and how SearXNG is asked (snippets only)."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from personal_assistant.adapters.base import SourceUnavailable
from personal_assistant.adapters.web_search import MAX_BODY_BYTES, SearxClient
from personal_assistant.agent import websearch as ws

pytestmark = pytest.mark.anyio


# ------------------------------------------------------------------------------------------------ intent
@pytest.mark.parametrize(
    ("text", "query"),
    [
        ("search the web for best budget mechanical keyboard", "best budget mechanical keyboard"),
        ("Search the internet for python 3.13 release date", "python 3.13 release date"),
        ("Jarvis, search online for cheap flights to Goa", "cheap flights to Goa"),
        ("google how tall is the eiffel tower", "how tall is the eiffel tower"),
        ("look up the population of Pune", "the population of Pune"),
        ("can you look up who wrote the Gita", "who wrote the Gita"),
        ("web search rust vs go performance", "rust vs go performance"),
        ("who won the IPL final", "who won the IPL final"),
        ("who won the 2026 world cup?", "who won the 2026 world cup"),
        ("internet pe dhoondo best pizza in Bangalore", "best pizza in Bangalore"),
        ("best pizza in Bangalore internet pe dhoondo", "best pizza in Bangalore"),
        ("google karo sensex today", "sensex today"),
        ("search karo latest iphone price", "latest iphone price"),
    ],
)
def test_detects_search_turns(text, query):
    it = ws.detect(text)
    assert it is not None, text
    assert it.query == query


@pytest.mark.parametrize(
    ("text", "query", "time_range"),
    [
        ("what's the latest on the Chandrayaan mission", "the Chandrayaan mission latest news", "week"),
        ("latest news about OpenAI", "OpenAI latest news", "week"),
        ("what is the latest news on the budget", "the budget latest news", "week"),
        ("search the web for news today about Mumbai rain", "news today about Mumbai rain", "day"),
        ("look up this week's top tech stories", "this week's top tech stories", "week"),
    ],
)
def test_time_words_set_a_time_range(text, query, time_range):
    it = ws.detect(text)
    assert it is not None
    assert (it.query, it.time_range) == (query, time_range)


def test_weather_is_a_search_with_the_weather_flag():
    it = ws.detect("what is the weather in Pune today")
    assert it is not None and it.weather and it.query == "weather in Pune today"
    it = ws.detect("Pune ka mausam kaisa hai")
    assert it is not None and it.weather


@pytest.mark.parametrize(
    "text",
    [
        "search my notes for the investor list",
        "look up my fixture notes",  # CI: a word between "my" and "notes" was read as a web search
        "look up my investor list",
        "can you look up my old meeting notes from monday",
        "look up my tasks for today",
        "search notes for pricing",
        "what is the latest on my tasks",
        "remind me to search the web for flights tomorrow",
        "who won",  # nothing to search
        "search the web",
        "add a task: google the venue",
        "what should I focus on today?",
        "log 30 minutes gym",
        "how am I doing this week",
    ],
)
def test_not_search_turns(text):
    assert ws.detect(text) is None


def test_query_is_capped_at_200_chars():
    it = ws.detect("search the web for " + "word " * 100)
    assert it is not None and len(it.query) <= ws.MAX_QUERY_CHARS and it.truncated


def test_non_latin_query_asks_all_languages():
    it = ws.detect("search the web for दिल्ली का मौसम")
    assert it is not None and it.language == "all"
    assert ws.detect("search the web for pune weather").language == "en"


# ------------------------------------------------------------------------------------------------ adapter
def _searx(payload=None, *, status=200, headers=None, body=None, seen=None, delay=0.0):
    async def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        if delay:
            await asyncio.sleep(delay)
        if body is not None:
            return httpx.Response(status, content=body, headers=headers or {})
        return httpx.Response(
            status, json=payload if payload is not None else {"results": []}, headers=headers or {}
        )

    return httpx.MockTransport(handler)


def _row(i, **kw):
    r = {
        "url": f"https://site{i}.example.org/a/{i}",
        "title": f"Title {i}",
        "content": f"Snippet {i}",
        "engine": "mwmbl",
        "publishedDate": None,
    }
    r.update(kw)
    return r


async def test_query_params_and_caps():
    seen: list[httpx.Request] = []
    rows = [_row(i) for i in range(20)]
    rows[0]["content"] = "x" * 5000
    rows[1]["publishedDate"] = "2026-12-20T08:00:00"
    payload = {
        "results": rows,
        "answers": ["42"],
        "infoboxes": [
            {
                "infobox": "Pune",
                "content": "City in India",
                "urls": [{"url": "https://en.wikipedia.org/wiki/Pune"}],
            }
        ],
        "unresponsive_engines": [["google", "access denied"]],
    }
    c = SearxClient(base_url="http://127.0.0.1:29050", transport=_searx(payload, seen=seen))
    res = await c.query("pune population", time_range="week", language="en")
    q = dict(seen[0].url.params)
    assert seen[0].method == "GET" and seen[0].url.path == "/search"
    assert q["q"] == "pune population" and q["format"] == "json" and q["language"] == "en-IN"
    assert q["safesearch"] == "1" and q["time_range"] == "week" and q["categories"] == "general,news"
    assert len(res.results) == 8  # max 8 results
    assert len(res.results[0].snippet) <= 400 and res.results[1].published == "2026-12-20"
    assert res.results[0].domain == "site0.example.org"
    assert res.answers == ["42"] and res.infobox and "City in India" in res.infobox
    assert res.engines_down == ["google"]


async def test_no_time_range_param_when_none():
    seen: list[httpx.Request] = []
    c = SearxClient(base_url="http://127.0.0.1:29050", transport=_searx(seen=seen))
    await c.query("x")
    assert "time_range" not in dict(seen[0].url.params)
    assert seen[0].url.params["categories"] == "general"  # news engines only for time-bound questions


async def test_only_http_urls_are_kept():
    rows = [_row(1, url="javascript:alert(1)"), _row(2, url="file:///etc/passwd"), _row(3)]
    c = SearxClient(base_url="http://127.0.0.1:29050", transport=_searx({"results": rows}))
    res = await c.query("x")
    assert [r.url for r in res.results] == ["https://site3.example.org/a/3"]


@pytest.mark.parametrize(
    "kw",
    [
        {"status": 502},
        {"status": 429},
        {"status": 302, "headers": {"location": "http://169.254.169.254/latest/meta-data"}, "body": b""},
        {"body": b"<html>not json</html>", "headers": {"content-type": "text/html"}},
        {"body": b"[1,2]", "headers": {"content-type": "application/json"}},
    ],
)
async def test_failures_raise_source_unavailable(kw):
    c = SearxClient(base_url="http://127.0.0.1:29050", transport=_searx(**kw))
    with pytest.raises(SourceUnavailable):
        await c.query("x")


async def test_redirect_is_never_followed():
    seen: list[httpx.Request] = []
    c = SearxClient(
        base_url="http://127.0.0.1:29050",
        transport=_searx(status=301, headers={"location": "http://127.0.0.1:8770/x"}, body=b"", seen=seen),
    )
    with pytest.raises(SourceUnavailable):
        await c.query("x")
    assert len(seen) == 1


async def test_oversized_body_is_refused():
    big = json.dumps({"results": [_row(i, content="y" * 2000) for i in range(2000)]}).encode()
    assert len(big) > MAX_BODY_BYTES
    c = SearxClient(
        base_url="http://127.0.0.1:29050",
        transport=_searx(body=big, headers={"content-type": "application/json"}),
    )
    with pytest.raises(SourceUnavailable):
        await c.query("x")


async def test_hard_timeout(monkeypatch):
    monkeypatch.setattr("personal_assistant.adapters.web_search.QUERY_TIMEOUT_S", 0.2)
    c = SearxClient(base_url="http://127.0.0.1:29050", transport=_searx(delay=2.0))
    t0 = asyncio.get_running_loop().time()
    with pytest.raises(SourceUnavailable):
        await c.query("x")
    assert asyncio.get_running_loop().time() - t0 < 1.5


async def test_all_engines_blocked_is_flagged():
    payload = {
        "results": [],
        "unresponsive_engines": [["duckduckgo", "CAPTCHA"], ["brave", "too many requests"]],
    }
    c = SearxClient(base_url="http://127.0.0.1:29050", transport=_searx(payload))
    res = await c.query("x")
    assert res.results == [] and set(res.engines_down) == {"duckduckgo", "brave"}


async def test_legacy_search_still_works():
    c = SearxClient(base_url="http://127.0.0.1:29050", transport=_searx({"results": [_row(1)]}))
    rows = await c.search("x", limit=5)
    assert rows[0]["url"] == "https://site1.example.org/a/1" and rows[0]["snippet"] == "Snippet 1"
