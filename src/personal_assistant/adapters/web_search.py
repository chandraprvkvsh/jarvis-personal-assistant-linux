"""SearXNG client (off by default; the `web` source policy must be enabled). Which instance: ports.searxng_port
(a setting; else Jarvis's own on 28888 when /healthz answers; else the legacy shared one, with a logged notice).

`query` is search path (agent/websearch.py): one GET to the configured SearXNG only, JSON format, category
general (general+news when a time range is set), language, safesearch=1 (moderate), an optional time_range. Hard
limits: 6 s for the whole request, redirects are never followed (a 3xx is a failure), the body is read up to
MAX_BODY_BYTES and refused beyond it, at most 8 results, titles/snippets/URLs capped, only http(s) result URLs kept.
Result pages are fetched elsewhere, only through security/safe_fetch (SSRF-safe, robots.txt obeyed): at most five of the
top results per question (agent/websearch._read_pages).
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

import httpx

from personal_assistant import ports
from personal_assistant.adapters.base import SourceUnavailable
from personal_assistant.tls import shared_ssl_context

_NOTICED: list[bool] = []  # the fallback notice is logged once per process (`pa doctor` shows it every time)
QUERY_TIMEOUT_S = 6.0
# What "en" is sent as. Measured on with plain "en" SearXNG's DuckDuckGo engine answers "parsing error"
# every time (its request then carries no region), which left only Bing's off-topic rows; with a region it answers in 0.7 s
ENGLISH = "en-IN"
MAX_BODY_BYTES = 1_500_000
MAX_RESULTS = 8
TITLE_CHARS, SNIPPET_CHARS, URL_CHARS = 200, 400, 300


@dataclass(frozen=True)
class WebResult:
    title: str
    url: str
    snippet: str
    domain: str
    published: str | None = None  # ISO date (YYYY-MM-DD) when SearXNG gives one
    page: str = ""  # the page's own text (security/safe_fetch), only when the snippets were too thin
    source: str = "searxng"  # which pipeline source gave it: searxng, wikipedia, open-meteo
    date_kind: str = "published"  # what `published` is: published, last edited, date on page


@dataclass
class WebAnswer:
    results: list[WebResult] = field(default_factory=list)
    answers: list[str] = field(default_factory=list)
    infobox: str | None = None
    engines_down: list[str] = field(default_factory=list)


def domain_of(url: str) -> str:
    host = (urlsplit(url).hostname or "").lower().rstrip(".")
    return host[4:] if host.startswith("www.") else host


def _published(raw: Any) -> str | None:
    s = str(raw or "")
    if len(s) >= 10 and s[4] == "-" and s[7] == "-" and s[:4].isdigit():
        return s[:10]
    return None


def _clean(raw: Any, n: int) -> str:
    return " ".join(str(raw or "").split())[:n]


def _rows(raw: Any) -> list[Any]:
    return raw if isinstance(raw, list) else []


def parse(data: Any, limit: int = MAX_RESULTS) -> WebAnswer:
    if not isinstance(data, dict):
        raise SourceUnavailable("web search gave an unreadable answer")
    out = WebAnswer()
    for x in _rows(data.get("results")):
        if not isinstance(x, dict):
            continue
        url = str(x.get("url") or "")[:URL_CHARS]
        try:
            if urlsplit(url).scheme not in {"http", "https"} or not domain_of(url):
                continue
        except ValueError:  # "http://[bad": one broken address must not lose the other results
            continue
        out.results.append(
            WebResult(
                title=_clean(x.get("title"), TITLE_CHARS),
                url=url,
                snippet=_clean(x.get("content"), SNIPPET_CHARS),
                domain=domain_of(url),
                published=_published(x.get("publishedDate")),
            )
        )
        if len(out.results) >= limit:
            break
    out.answers = [
        _clean(a.get("answer") if isinstance(a, dict) else a, SNIPPET_CHARS)
        for a in _rows(data.get("answers"))
    ][:3]
    out.answers = [a for a in out.answers if a]
    boxes = [b for b in _rows(data.get("infoboxes")) if isinstance(b, dict)]
    if boxes:
        b = boxes[0]
        out.infobox = _clean(f"{b.get('infobox') or ''}: {b.get('content') or ''}", SNIPPET_CHARS) or None
    for e in _rows(data.get("unresponsive_engines")):
        name = e[0] if isinstance(e, list | tuple) and e else e
        if isinstance(name, str):
            out.engines_down.append(name[:40])
    return out


def checked_url(url: str) -> str:
    """The SearXNG address the user typed, or ValueError with a plain reason (never echoing the URL). Same local-only
    policy as the model URL: loopback, a private LAN address, or a .lan/.local/.home.arpa/.internal name."""
    from personal_assistant.llm_url import LLMURLRefused, check_llm_endpoint

    u = url.strip().rstrip("/")
    try:
        check_llm_endpoint(u, allow_public_https=False)
    except LLMURLRefused as e:
        raise ValueError(
            str(e).replace("model endpoint", "search address").replace("model host", "search host")
        ) from None
    return u


def apply_switch(settings: Any, on: bool) -> None:
    """ONE web-search switch: `web_search_enabled` alone did nothing; the agent reads the `web` source
    policy, and with share_with_llm off the model never saw the results ("I could not look that up just now"). On
    sets all three; off clears all three. Queries leave this computer for the SearXNG address; that is the trade-off."""
    from personal_assistant.contracts.settings import SourcePolicy

    settings.web_search_enabled = on
    settings.sources = {**settings.sources, "web": SourcePolicy(enabled=on, share_with_llm=on)}


class SearxClient:
    def __init__(
        self,
        base_url: str | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        url_provider: Callable[[], str | None] | None = None,
    ) -> None:
        self._base_url, self.transport, self._provider = base_url, transport, url_provider

    @property
    def base_url(self) -> str:
        """A fixed URL if one was given; else the address saved on the settings page (local-only, checked
        on every use); else resolved per call (ports.searxng_port: own instance, then legacy)."""
        if self._base_url:
            return self._base_url
        if self._provider is not None:
            try:
                configured = self._provider()
            except Exception:  # noqa: BLE001 - an unreadable setting falls back to the default rule
                configured = None
            if configured:
                try:
                    return checked_url(configured)
                except ValueError:
                    raise SourceUnavailable("the saved search address is not allowed") from None
        url, how = ports.searxng_endpoint()
        if (notice := ports.searxng_notice(how)) is not None and not _NOTICED:
            _NOTICED.append(True)
            logging.getLogger(__name__).warning(notice)
        return url

    async def search(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        """The `web.search` tool's shape (kept for callers; the planner is no longer offered the tool)."""
        res = await self.query(query)
        return [{"title": r.title, "url": r.url, "snippet": r.snippet} for r in res.results[:limit]]

    async def _get(self, params: dict[str, str]) -> bytes:
        async with (
            httpx.AsyncClient(
                base_url=self.base_url,
                transport=self.transport,
                trust_env=False,
                follow_redirects=False,
                timeout=QUERY_TIMEOUT_S,
                verify=shared_ssl_context(),
            ) as c,
            c.stream("GET", "/search", params=params, headers={"accept": "application/json"}) as r,
        ):
            if r.status_code != 200:
                raise SourceUnavailable(f"web search answered HTTP {r.status_code}")
            buf = bytearray()
            async for chunk in r.aiter_bytes():
                buf += chunk
                if len(buf) > MAX_BODY_BYTES:
                    raise SourceUnavailable("web search answer too large")
            return bytes(buf)

    async def query(
        self,
        q: str,
        *,
        time_range: str | None = None,
        language: str = "en",
        limit: int = MAX_RESULTS,
        engines_s: float | None = None,
    ) -> WebAnswer:
        """`engines_s`: how long SearXNG waits for its engines (its own setting otherwise): a slow one is left out."""
        params = {
            "q": q,
            "format": "json",
            # news only for time-bound questions ("latest", "today"): for facts the news engines crowd out the web
            # results (own instance, 'who invented the telephone' returned bing news first)
            "categories": "general,news" if time_range else "general",
            "language": ENGLISH if language == "en" else language,
            "safesearch": "1",
        }
        if engines_s is not None:
            params["timeout_limit"] = str(engines_s)
        if time_range in {"day", "week", "month", "year"}:
            params["time_range"] = str(time_range)
        try:
            raw = await asyncio.wait_for(self._get(params), QUERY_TIMEOUT_S)
            data = json.loads(raw)
        except (httpx.HTTPError, ValueError, TimeoutError):
            raise SourceUnavailable("web search is not reachable") from None
        return parse(data, min(limit, MAX_RESULTS))
