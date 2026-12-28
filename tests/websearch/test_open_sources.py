# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""The Wikipedia and Open-Meteo adapters parse what those APIs return; fixed hosts only; failures are
SourceUnavailable. MockTransport only: no network."""

from __future__ import annotations

import httpx
import pytest

from personal_assistant.adapters import open_sources as osrc
from personal_assistant.adapters.base import SourceUnavailable

pytestmark = pytest.mark.anyio


def transport(routes, seen):
    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        for prefix, resp in routes.items():
            if str(req.url).startswith(prefix):
                assert isinstance(resp, httpx.Response)
                return resp
        return httpx.Response(404, json={})

    return httpx.MockTransport(handler)


SEARCH = {
    "pages": [{"key": "Telephone", "title": "Telephone"}, {"key": "Bell_(disambiguation)", "title": "Bell"}]
}
SUMMARY = {"type": "standard", "title": "Telephone", "description": "Telecommunications device",
           "extract": "A telephone is a device. <b>Bell</b> patented it in 1876.", "timestamp": "2026-12-01T10:00:00Z"}  # fmt: skip


@pytest.fixture
def contact(monkeypatch):
    monkeypatch.setenv(osrc.CONTACT_ENV, "mailto:owner@example.org")


async def test_wikipedia_needs_an_owner_contact_and_sends_nothing_without_it(monkeypatch):
    monkeypatch.delenv(osrc.CONTACT_ENV, raising=False)
    seen: list[httpx.Request] = []
    with pytest.raises(SourceUnavailable, match=osrc.CONTACT_ENV):
        await osrc.wikipedia("x", transport=transport({}, seen))
    assert seen == []
    monkeypatch.setenv(osrc.CONTACT_ENV, "x)\r\nEvil: 1")  # never a header injection
    with pytest.raises(SourceUnavailable):
        await osrc.wikipedia("x", transport=transport({}, seen))
    assert seen == []


async def test_wikipedia_summaries_skip_disambiguation(contact):
    seen: list[httpx.Request] = []
    routes = {
        "https://en.wikipedia.org/w/rest.php/v1/search/page": httpx.Response(200, json=SEARCH),
        "https://en.wikipedia.org/api/rest_v1/page/summary/Telephone": httpx.Response(200, json=SUMMARY),
        "https://en.wikipedia.org/api/rest_v1/page/summary/Bell_": httpx.Response(
            200, json={"type": "disambiguation"}
        ),
    }
    out = await osrc.wikipedia("who invented the telephone", transport=transport(routes, seen))
    assert len(out) == 1
    r = out[0]
    assert r.url == "https://en.wikipedia.org/wiki/Telephone" and r.domain == "en.wikipedia.org"
    assert r.snippet == "Telecommunications device. A telephone is a device. Bell patented it in 1876."
    assert r.published == "2026-12-01" and r.source == "wikipedia"
    assert all(q.url.host == "en.wikipedia.org" for q in seen)
    assert all("cookie" not in q.headers for q in seen)
    assert seen[0].headers["user-agent"] == osrc.UA[:-1] + "; mailto:owner@example.org)"


async def test_wikipedia_down_is_source_unavailable(contact):
    with pytest.raises(SourceUnavailable):
        await osrc.wikipedia("x", transport=transport({}, []))


async def test_redirects_not_followed_and_size_capped(monkeypatch, contact):
    seen: list[httpx.Request] = []
    r302 = {"https://en.wikipedia.org/": httpx.Response(302, headers={"location": "http://127.0.0.1/"})}
    with pytest.raises(SourceUnavailable):
        await osrc.wikipedia("x", transport=transport(r302, seen))
    assert len(seen) == 1
    monkeypatch.setattr(osrc, "MAX_BODY", 10)
    with pytest.raises(SourceUnavailable):
        await osrc.wikipedia("x", transport=transport({"https://en": httpx.Response(200, json=SEARCH)}, []))


async def test_open_meteo_weather():
    seen: list[httpx.Request] = []
    geo = {"results": [{"name": "Pune", "admin1": "Sindh", "country": "Pakistan", "latitude": 25.0, "longitude": 68.0,
                        "population": 900},
                       {"name": "Pune", "admin1": "Maharashtra", "country": "India", "latitude": 18.51957,
                        "longitude": 73.85535, "population": 3124458}]}  # fmt: skip
    fc = {"current": {"temperature_2m": 17.8, "weather_code": 2, "wind_speed_10m": 2.1},
          "daily": {"time": ["2026-12-23", "2026-12-24"], "temperature_2m_max": [31.6, 31.7],
                    "temperature_2m_min": [17.2, 17.6], "precipitation_probability_max": [0, 10],
                    "weather_code": [2, 0]}}  # fmt: skip
    routes = {osrc.GEO: httpx.Response(200, json=geo), osrc.FORECAST: httpx.Response(200, json=fc)}
    w = await osrc.weather("Pune", transport=transport(routes, seen))
    assert w is not None and w.place == "Pune, Maharashtra, India" and w.now_c == 17.8
    assert seen[0].url.params["name"] == "Pune" and seen[1].url.params["latitude"] == "18.52"
    assert osrc.weather_text(w, tomorrow=False) == (
        "Pune, Maharashtra, India: 18°C now and partly cloudy. Today partly cloudy, 17 to 32°C, 0% chance of rain. [1]"
    )


async def test_old_city_names_and_exact_matches():
    seen: list[httpx.Request] = []
    geo = {"results": [{"name": "Bangalore Town", "country": "Pakistan", "latitude": 25.0, "longitude": 68.0},
                       {"name": "Bengaluru", "country": "India", "latitude": 12.97, "longitude": 77.59,
                        "population": 100}]}  # fmt: skip
    fc = {"current": {}, "daily": {}}
    routes = {osrc.GEO: httpx.Response(200, json=geo), osrc.FORECAST: httpx.Response(200, json=fc)}
    w = await osrc.weather("Bangalore", transport=transport(routes, seen))
    assert seen[0].url.params["name"] == "Bengaluru" and w is not None and w.place == "Bengaluru, India"


async def test_unknown_place_is_none():
    routes = {osrc.GEO: httpx.Response(200, json={})}
    assert await osrc.weather("Nowhereville", transport=transport(routes, [])) is None
