# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Search gaps, second scan: Wikipedia's places in a full list, malformed SearXNG replies, robots.txt after a
redirect, honest date labels, the weather deadline, borrowed citations and the Wikipedia status line. No network."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from personal_assistant.adapters.web_search import WebResult, parse
from personal_assistant.agent import websearch as ws
from personal_assistant.agent import websearch_read as wsread
from personal_assistant.security import safe_fetch as sf
from personal_assistant.security.safe_fetch import FetchRefused

from .helpers import Extra, Model, Searx, make_rt, reply, result, turn


def _wiki(n: int) -> WebResult:
    return WebResult(
        title=f"Article {n}",
        url=f"https://en.wikipedia.org/wiki/A{n}",
        snippet="Lead text.",
        domain="en.wikipedia.org",
        published="2026-12-01",
        source="wikipedia",
        date_kind="last edited",
    )


@pytest.mark.anyio
async def test_wikipedia_keeps_its_places_when_searxng_fills_the_list(tmp_path):
    model = Model("It is so [1].")
    full = {"results": [result(i, title=f"Red Fort history {i}") for i in range(1, 11)], "answers": ["42"]}
    rt = make_rt(tmp_path, model, Searx(full), extra=Extra(wiki=[_wiki(1), _wiki(2)]))
    await turn(rt, "search the web for red fort history")
    content = model.requests[0]["messages"][1]["content"]
    assert "Article 1" in content and "Article 2" in content
    assert f"[{ws.MAX_ITEMS}] " in content and f"[{ws.MAX_ITEMS + 1}] " not in content
    assert "last edited 2026-12-01" in content and "published 2026-12-01" not in content


@pytest.mark.parametrize("key", ["results", "answers", "infoboxes", "unresponsive_engines"])
@pytest.mark.parametrize("bad", [5, True, "text", {"a": 1}])
def test_a_malformed_field_is_ignored(key, bad):
    data = {"results": [result(1)], key: bad}
    out = parse(data)
    assert len(out.results) == (0 if key == "results" else 1)
    assert out.answers == [] and out.infobox is None and out.engines_down == []


def test_one_broken_address_does_not_lose_the_other_results():
    out = parse({"results": [result(1, url="http://[bad"), result(2)]})
    assert [r.title for r in out.results] == ["Story 2"]


# ------------------------------------------------------------------------------------------------ robots.txt
async def _public(host: str, port: int) -> list[str]:
    return ["93.184.216.34"]


def _redirecting(location: str, hits: list[str]):
    def handler(req: httpx.Request) -> httpx.Response:
        host = req.headers["host"]
        hits.append(f"{host}{req.url.path}")
        if req.url.path == "/robots.txt":
            rule = "Disallow: /closed" if host == "a.example" else "Disallow: /no"
            return httpx.Response(
                200, headers={"content-type": "text/plain"}, content=f"User-agent: *\n{rule}\n".encode()
            )
        if req.url.path == "/start":
            return httpx.Response(302, headers={"location": location})
        return httpx.Response(200, headers={"content-type": "text/html"}, content=b"<p>Target page.</p>")

    return httpx.MockTransport(handler)


@pytest.mark.parametrize("target", ["https://b.example/no/x", "https://a.example/closed"])
@pytest.mark.anyio
async def test_a_redirect_target_is_not_requested_when_its_robots_disallows(monkeypatch, target):
    monkeypatch.setattr(sf, "_ROBOTS", {})
    hits: list[str] = []
    with pytest.raises(FetchRefused, match="robots.txt disallows"):
        await sf.fetch_page("https://a.example/start", resolve=_public, transport=_redirecting(target, hits))
    assert target.removeprefix("https://") not in hits


@pytest.mark.anyio
async def test_an_allowed_redirect_is_followed(monkeypatch):
    monkeypatch.setattr(sf, "_ROBOTS", {})
    hits: list[str] = []
    t = _redirecting("https://b.example/yes", hits)
    assert "Target page" in await sf.fetch_page("https://a.example/start", resolve=_public, transport=t)
    assert hits == ["a.example/robots.txt", "a.example/start", "b.example/robots.txt", "b.example/yes"]


# ------------------------------------------------------------------------------------------------ dates
@pytest.mark.parametrize(
    ("html", "kind"),
    [
        ('<meta property="article:published_time" content="2026-12-04">', "published"),
        ('<meta itemprop="dateModified" content="2026-07-19">', "last edited"),
        ('<script>{"dateModified": "2026-07-19"}</script>', "last edited"),
        ('<time datetime="2025-06-03">3 June</time>', "date on page"),
    ],
)
def test_date_kind(html, kind):
    assert wsread.date_kind(html) == kind and wsread.page_date(html)


class Html(Extra):
    async def page_html(self, url):
        return '<meta itemprop="dateModified" content="2026-07-19"><p>' + "Repo rate news item. " * 20


@pytest.mark.anyio
async def test_an_edit_date_is_not_called_published(tmp_path):
    model = Model("Rates rose [1].")
    rows = {"results": [result(1), result(2, published="2026-12-20T08:00:00")]}
    rt = make_rt(tmp_path, model, Searx(rows), extra=Html())
    await turn(rt, "search the web for repo rate news")
    content = model.requests[0]["messages"][1]["content"]
    assert "last edited 2026-07-19" in content and "published 2026-07-19" not in content
    assert "published 2026-12-20" in content  # SearXNG's own date stays what it was


# ------------------------------------------------------------------------------------------------ weather
def _weather_error(rt) -> str:
    row = rt.conn.execute(
        "SELECT detail_json FROM audit_log WHERE event='web_search' ORDER BY id DESC LIMIT 1"
    ).fetchone()
    return str(row[0])


@pytest.mark.anyio
async def test_a_slow_weather_service_is_given_up_at_the_deadline(tmp_path, monkeypatch):
    class Slow(Extra):
        async def weather(self, place):
            await asyncio.sleep(30)

    monkeypatch.setattr(ws, "WEATHER_WAIT_S", 0.05)
    rt = make_rt(tmp_path, Model("x"), Searx({"results": [result(1)]}), extra=Slow())
    evs = await asyncio.wait_for(turn(rt, "weather in Pune"), 10)
    assert ws.NO_WEATHER in reply(evs)
    assert "TimeoutError" in _weather_error(rt)


@pytest.mark.anyio
async def test_a_malformed_weather_reply_is_recorded_by_its_class(tmp_path):
    class Broken(Extra):
        async def weather(self, place):
            raise KeyError("text from the reply")

    rt = make_rt(tmp_path, Model("x"), Searx({"results": [result(1)]}), extra=Broken())
    assert ws.NO_WEATHER in reply(await turn(rt, "weather in Pune"))
    assert "KeyError" in _weather_error(rt) and "text from the reply" not in _weather_error(rt)


# ------------------------------------------------------------------------------------------------ citations
CAPITAL = {
    "c1": "Australia facts | site: x.com | The capital of Australia is a planned city, says Parliament."
}


@pytest.mark.parametrize(
    ("lead", "query", "lent"),
    [
        ("Sydney is the capital of Australia.", "capital of australia", False),
        ("The capital of Australia is Sydney.", "capital of australia", False),
        ("The capital of Australia is planned.", "", True),
        ("Currently the capital of Australia is a planned city.", "", True),
        ("The capital city of Australia, Canberra, is planned.", "is canberra planned", True),
    ],
)
def test_a_name_the_result_never_mentions_borrows_no_citation(lead, query, lent):
    out = ws._lend_citations(f"{lead} It is a planned city [c1].", CAPITAL, query)
    assert (out.count("[c1]") == 2) is lent


# ------------------------------------------------------------------------------------------------ Wikipedia status
def test_the_wikipedia_line_follows_the_contact(monkeypatch):
    monkeypatch.delenv("PA_WEB_CONTACT", raising=False)
    assert ws.wiki_line() == ws.WIKI_OFF
    monkeypatch.setenv("PA_WEB_CONTACT", "mailto:owner@example.org")
    assert ws.wiki_line() == ws.WIKI_ON and "owner@example.org" not in ws.wiki_line()
