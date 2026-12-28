# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""(acceptance N1/N2/N10) end to end through Assistant.run_turn with a scripted model and SearXNG.

- A search turn shows the search as a tool call (tool_started web.search with the query, then tool_result): the
  acceptance step d1.17 checks for it, and the chat page shows what left the machine.
- Weather: Open-Meteo answers with no SearXNG and no model (recorded fixture through the real OpenSources adapter);
  no place named -> the user's home city (setting), none set -> a plain question, nothing sent; an unknown place is
  said plainly; an explicit "search the web for ..." whose place Open-Meteo does not know still gets web results.
- "how many runs did I do this week?" gets a fixed, honest reply (health entries are not read back), no model call."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from personal_assistant.adapters import open_sources
from personal_assistant.agent import websearch as ws

from .helpers import Extra, Model, Searx, make_rt, reply, result, turn

pytestmark = pytest.mark.anyio

FIXTURE = json.loads((Path(__file__).parent / "fixtures" / "open_meteo_bengaluru.json").read_text())
GST = {"results": [result(1, title="GST threshold", content="Service providers must register above Rs 20 lakh.",
                          url="https://cbic-gst.gov.in/x")]}  # fmt: skip


def meteo(seen: list[httpx.Request]) -> open_sources.OpenSources:
    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.host == "geocoding-api.open-meteo.com":
            name = request.url.params.get("name", "")
            return httpx.Response(
                200, json=FIXTURE["geo"] if name.lower() == "bengaluru" else {"results": []}
            )
        if request.url.host == "api.open-meteo.com":
            return httpx.Response(200, json=FIXTURE["forecast"])
        return httpx.Response(404)

    return open_sources.OpenSources(transport=httpx.MockTransport(handler))


def tools(evs):
    return [(e.action.tool, e.action.args) for e in evs if e.type == "tool_started"]


# ------------------------------------------------------------------------------------------------ N1
@pytest.mark.parametrize(
    "text",
    [
        "search the web: what is the GST registration threshold for services in India?",
        "Search the web - what is the GST registration threshold for services in India",
        "please search the web, what is the GST registration threshold for services in India",
        "what is the GST registration threshold for services in India? google it",
        "internet pe dekho what is the GST registration threshold for services in India",
    ],
)
async def test_colon_and_other_phrasings_search_and_show_the_tool(tmp_path, text):
    model, searx = Model("Service providers must register above Rs 20 lakh [1]."), Searx(GST)
    rt = make_rt(tmp_path, model, searx)
    evs = await turn(rt, text)
    q = "what is the GST registration threshold for services in India"
    assert searx.queries == [q]
    assert tools(evs) == [("web.search", {"query": q})]
    res = [e for e in evs if e.type == "tool_result"]
    assert len(res) == 1 and res[0].ok
    assert "20 lakh" in reply(evs)
    kinds = [e.type for e in evs]
    assert kinds.index("tool_started") < kinds.index("tool_result") < kinds.index("text_delta")
    assert model.calls == 1 and "tools" not in model.requests[0]


async def test_search_off_says_so_for_the_colon_form(tmp_path):
    model, searx = Model("x"), Searx(GST)
    rt = make_rt(tmp_path, model, searx, web_on=False)
    evs = await turn(rt, "search the web: what is the GST threshold")
    assert reply(evs) == ws.OFF_LINE and searx.requests == [] and model.calls == 0 and tools(evs) == []


# ------------------------------------------------------------------------------------------------ N2 weather
@pytest.mark.parametrize(
    "text",
    [
        "what's the weather in Bengaluru today",
        "search the web: weather in Bengaluru this evening",
        "will it rain in Bangalore today",
        "how hot is it in Bengaluru",
        "Bengaluru mein kitni garmi hai",
        "Bengaluru weather today",
    ],
)
async def test_weather_from_open_meteo_recorded(tmp_path, text):
    seen: list[httpx.Request] = []
    model, searx = Model(), Searx(GST)
    rt = make_rt(tmp_path, model, searx, extra=meteo(seen))
    evs = await turn(rt, text)
    out = reply(evs)
    assert out.startswith("Bengaluru, Karnataka, India: 24°C now and light rain.")
    assert "% chance of rain" in out and ws.OPEN_METEO in out
    assert searx.requests == [] and model.calls == 0  # weather needs no SearXNG and no model
    assert [r.url.host for r in seen] == ["geocoding-api.open-meteo.com", "api.open-meteo.com"]
    assert seen[0].url.params["name"] == "Bengaluru"
    assert tools(evs) and tools(evs)[0][0] == "web.search"


async def test_no_place_uses_the_home_city(tmp_path):
    seen: list[httpx.Request] = []
    rt = make_rt(tmp_path, Model(), Searx(), extra=meteo(seen))
    ws.set_home_city(rt.conn, "Bengaluru")
    for text in ("will it rain today", "kitna garam hai aaj", "how's the weather"):
        out = reply(await turn(rt, text))
        assert out.startswith("Bengaluru, Karnataka, India:"), text
    assert all(r.url.params.get("name") in (None, "Bengaluru") for r in seen)


async def test_no_place_and_no_home_city_asks_and_sends_nothing(tmp_path, monkeypatch):
    monkeypatch.delenv("PA_HOME_CITY", raising=False)
    seen: list[httpx.Request] = []
    model, searx = Model(), Searx()
    rt = make_rt(tmp_path, model, searx, extra=meteo(seen))
    out = reply(await turn(rt, "will it rain today"))
    assert out == ws.NO_HOME and seen == [] and searx.requests == [] and model.calls == 0


async def test_home_city_from_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("PA_HOME_CITY", "Bengaluru")
    seen: list[httpx.Request] = []
    rt = make_rt(tmp_path, Model(), Searx(), extra=meteo(seen))
    assert reply(await turn(rt, "will it rain today")).startswith("Bengaluru, Karnataka, India:")


@pytest.mark.parametrize("bad", ["", "x", "Bengaluru; rm -rf /", "a" * 80, "https://evil.example"])
def test_home_city_is_validated(tmp_path, bad):
    rt = make_rt(tmp_path, Model(), Searx())
    with pytest.raises(ValueError):
        ws.set_home_city(rt.conn, bad)


async def test_unknown_place_is_said_plainly(tmp_path):
    seen: list[httpx.Request] = []
    model, searx = Model(), Searx({"results": [result(1)]})
    rt = make_rt(tmp_path, model, searx, extra=meteo(seen))
    out = reply(await turn(rt, "what's the weather in Atlantisville"))
    assert out == ws.NO_PLACE.format(place="Atlantisville") and model.calls == 0


async def test_weather_off_says_web_search_is_off(tmp_path):
    seen: list[httpx.Request] = []
    model = Model("x")
    rt = make_rt(tmp_path, model, Searx(), web_on=False, extra=meteo(seen))
    assert reply(await turn(rt, "will it rain in Mumbai tomorrow")) == ws.OFF_LINE
    assert seen == [] and model.calls == 0


async def test_explicit_search_with_unknown_place_still_searches(tmp_path):
    model = Model("The sun's surface is about 5500 degrees [1].")
    searx = Searx({"results": [result(1, content="The surface temperature of the Sun is about 5500 C.")]})
    rt = make_rt(tmp_path, model, searx, extra=Extra())
    out = reply(await turn(rt, "search the web for temperature of the sun"))
    assert searx.queries == ["temperature of the sun"] and "5500" in out


async def test_weather_source_down_records_why(tmp_path):
    rt = make_rt(tmp_path, Model(), Searx({"results": [result(1)]}), extra=Extra(fail={"weather"}))
    assert reply(await turn(rt, "what's the weather in Pune")) == ws.NO_WEATHER
    rows = [json.loads(r[0] or "{}") for r in rt.conn.execute(
        "SELECT detail_json FROM audit_log WHERE event='web_search' AND outcome='no_weather'")]  # fmt: skip
    assert rows and rows[-1].get("weather_error") == "down"  # the adapter's reason, never the place


# ------------------------------------------------------------------------------------------------ Open-Meteo retry
async def test_open_meteo_retries_once_after_a_timeout():
    # live the first Open-Meteo request after an idle spell timed out (5 s), the next took 1.7 s; the
    # acceptance step v12 and two of three live Bengaluru checks hit exactly this
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        if len(calls) == 1:
            raise httpx.ConnectTimeout("slow first connect", request=request)
        if request.url.host == "geocoding-api.open-meteo.com":
            return httpx.Response(200, json=FIXTURE["geo"])
        return httpx.Response(200, json=FIXTURE["forecast"])

    w = await open_sources.weather("Bengaluru", transport=httpx.MockTransport(handler))
    assert w is not None and w.place == "Bengaluru, Karnataka, India"
    assert calls == ["geocoding-api.open-meteo.com", "geocoding-api.open-meteo.com", "api.open-meteo.com"]


async def test_open_meteo_does_not_retry_an_http_refusal():
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.host)
        return httpx.Response(429)

    with pytest.raises(open_sources.SourceUnavailable):
        await open_sources.weather("Bengaluru", transport=httpx.MockTransport(handler))
    assert len(calls) == 1


async def test_search_off_says_so_for_a_plain_search_for(tmp_path):
    model, searx = Model("I'll ask the search app. Say yes."), Searx(GST)
    rt = make_rt(tmp_path, model, searx, web_on=False)
    evs = await turn(rt, "search for standing desks")
    assert reply(evs) == ws.OFF_LINE and searx.requests == [] and model.calls == 0 and tools(evs) == []


@pytest.mark.parametrize(
    ("ask", "where"),
    [("look up Priya", "person"), ("look up Priya", "memory"), ("search for the pricing decision", "memory")],
)
async def test_search_off_does_not_hide_the_owners_own_data(tmp_path, ask, where):
    model, searx = Model("Here is what I have."), Searx(GST)
    rt = make_rt(tmp_path, model, searx, web_on=False)
    if where == "person":
        rt.conn.execute("INSERT INTO rel_people(name,created_utc) VALUES('Priya Rao', 1)")
    else:
        await rt.assistant.env.memory.create(
            "Priya Rao runs finance. The pricing decision was to stay at 49 dollars."
        )
    evs = await turn(rt, ask)
    assert ws.OFF_LINE not in reply(evs) and searx.requests == [] and model.calls >= 1


@pytest.mark.parametrize("ask", ["look up Priya", "search for the pricing decision"])
async def test_search_off_is_said_when_nothing_of_the_owners_matches(tmp_path, ask):
    model, searx = Model("unused"), Searx(GST)
    rt = make_rt(tmp_path, model, searx, web_on=False)
    await rt.assistant.env.memory.create("The board meets in March.")
    evs = await turn(rt, ask)
    assert reply(evs) == ws.OFF_LINE and searx.requests == [] and model.calls == 0


async def test_search_off_line_comes_after_the_advice_path(tmp_path, monkeypatch):
    rt = make_rt(tmp_path, Model("unused"), Searx(GST), web_on=False)
    seen = []

    async def advice(turn_id, cid, text, source, tts_recent):
        seen.append(text)
        for ev in rt.assistant._reply_events(turn_id, cid, "advice"):
            yield ev

    monkeypatch.setattr(rt.assistant, "_advice_turn", advice)
    assert reply(await turn(rt, "look up ways to calm down")) == "advice" and len(seen) == 1
