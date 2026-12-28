"""ticking "web search" in Settings did not make search work: only `web_search_enabled` changed, the agent
reads the `web` source policy, and with share_with_llm off the model never saw the results. Now one switch sets all
three (both settings pages), the SearXNG address is a setting, and the page can test it."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest

from personal_assistant import ports
from personal_assistant.adapters import web_search
from personal_assistant.adapters.base import SourceUnavailable
from personal_assistant.agent.policy import decide, withhold_from_model
from personal_assistant.tools.definitions import build_registry


def _settings(site: Any) -> Any:
    return asyncio.run(site.app.state.services.settings.get())


def test_switch_makes_the_agent_allow_and_share_search(site: Any) -> None:
    tool = build_registry().get("web.search")
    assert tool is not None
    spec = tool.spec
    s = _settings(site)
    assert decide(spec, kill_switch=False, sources=s.sources, tainted=False).refused
    assert site.post("/console/settings/web", {"enabled": "on"}).status_code == 303
    s = _settings(site)
    assert not decide(spec, kill_switch=False, sources=s.sources, tainted=False).refused
    assert not withhold_from_model(spec, s.sources)


def test_old_settings_page_checkbox_sets_both_gates_too(site: Any) -> None:
    assert site.post("/settings/privacy", {"web_search_enabled": "on"}).status_code == 303
    s = _settings(site)
    assert s.web_search_enabled and s.sources["web"].enabled and s.sources["web"].share_with_llm
    site.post("/settings/privacy", {})
    s = _settings(site)
    assert not s.web_search_enabled and not s.sources["web"].enabled and not s.sources["web"].share_with_llm


@pytest.mark.parametrize(
    "bad", ["https://searx.example.com", "http://169.254.169.254", "ftp://127.0.0.1", "http://u:p@127.0.0.1"]
)
def test_search_address_must_be_local(site: Any, bad: str) -> None:
    r = site.post("/console/settings/web", {"enabled": "on", "searxng_url": bad})
    assert r.status_code == 422 and bad not in r.text
    assert _settings(site).web_search_url == "" and not _settings(site).web_search_enabled


def test_saved_address_is_used_per_search() -> None:
    seen: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(f"{req.url.scheme}://{req.url.host}:{req.url.port}")
        return httpx.Response(
            200, json={"results": [{"title": "t", "url": "https://example.org/a", "content": "c"}]}
        )

    current = {"url": "http://192.168.1.50:8080"}
    c = web_search.SearxClient(transport=httpx.MockTransport(handler), url_provider=lambda: current["url"])
    assert len(asyncio.run(c.search("q"))) == 1
    current["url"] = ""
    asyncio.run(c.search("q"))
    # blank: the default rule (ports.searxng_endpoint; under tests nothing is probed, so Jarvis's own instance)
    assert seen == ["http://192.168.1.50:8080", ports.searxng_endpoint()[0]]
    current["url"] = "https://public.example.com"
    with pytest.raises(SourceUnavailable):
        asyncio.run(c.search("q"))


def test_test_button_reports_plainly(site: Any) -> None:
    site.app.state.web_transport = httpx.MockTransport(lambda _r: httpx.Response(200, json={"results": []}))
    r = site.post("/console/settings/web/test", {"searxng_url": "http://127.0.0.1:28899"})
    assert r.status_code == 200 and "Search answered (0 results)" in r.text
    site.app.state.web_transport = httpx.MockTransport(lambda _r: httpx.Response(500))
    r = site.post("/console/settings/web/test", {"searxng_url": ""})
    assert "Search did not answer" in r.text


def test_blank_test_field_tests_the_saved_address(site: Any) -> None:
    hosts: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        hosts.append(f"{req.url.host}:{req.url.port}")
        return httpx.Response(200, json={"results": []})

    site.post("/console/settings/web", {"enabled": "on", "searxng_url": "http://192.168.1.50:8080"})
    site.app.state.web_transport = httpx.MockTransport(handler)
    site.post("/console/settings/web/test", {"searxng_url": ""})
    assert hosts == ["192.168.1.50:8080"]


def test_page_shows_the_policy_set_by_the_cli(site: Any) -> None:
    """`pa sources web on` writes only the `web` source policy; the page must show it as on."""
    from personal_assistant.contracts.settings import SourcePolicy

    async def flip() -> None:
        st = site.app.state.services.settings
        cur = await st.get()
        cur.sources = {**cur.sources, "web": SourcePolicy(enabled=True, share_with_llm=True)}
        cur.web_search_enabled = False
        await st.put(cur)

    asyncio.run(flip())
    body = site.client.get("/console/settings").text
    assert 'name="enabled" checked' in body
