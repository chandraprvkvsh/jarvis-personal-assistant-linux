# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Kill switch blocks egress; Open-Meteo weather; Wikipedia beside SearXNG (and when it is down); thin
snippets get their page read through safe_fetch, fenced as data in the no-tools call; Hinglish goes to English first."""

from __future__ import annotations

import pytest

from personal_assistant.adapters import open_sources
from personal_assistant.adapters.web_search import WebResult
from personal_assistant.agent import websearch as ws
from personal_assistant.memory.store import SettingsStore

from .helpers import Extra, Model, Searx, make_rt, reply, result, turn

pytestmark = pytest.mark.anyio

LONG = "A long snippet that already says enough about the question to answer it from the snippet alone, " * 2
WIKI = WebResult(
    title="Telephone",
    url="https://en.wikipedia.org/wiki/Telephone",
    snippet="Telecommunications device. Alexander Graham Bell was granted the first US patent for the telephone in 1876.",
    domain="en.wikipedia.org",
    source="wikipedia",
)
PUNE = open_sources.Weather(
    place="Pune, Maharashtra, India",
    now_c=17.8,
    now_text="partly cloudy",
    wind_kmh=2.1,
    days=[("2026-12-23", 17.2, 31.6, 0, "partly cloudy"), ("2026-12-24", 17.6, 31.7, 10, "clear sky")],
)


def model_texts(model: Model) -> list[str]:
    return [" ".join(m["content"] for m in r["messages"]) for r in model.requests]


# ------------------------------------------------------------------------------------------------ kill switch
async def test_kill_switch_blocks_every_egress(tmp_path):
    model, searx, extra = Model(), Searx({"results": [result(1)]}), Extra(wiki=[WIKI], weather=PUNE)
    rt = make_rt(tmp_path, model, searx, extra=extra)
    SettingsStore(rt.conn).set_kill_switch(True)
    for q in ("search the web for who invented the telephone", "what's the weather in Pune"):
        assert reply(await turn(rt, q)) == ws.KILL_LINE
    assert searx.requests == [] and extra.calls == [] and model.calls == 0


async def test_kill_switch_blocks_a_yes_to_a_pending_search(tmp_path):
    model, searx = Model(), Searx({"results": [result(1)]})
    rt = make_rt(tmp_path, model, searx)
    rt.conn.execute("INSERT INTO rel_people(name, created_utc) VALUES('Priya', 0)")
    assert reply(await turn(rt, "search the web for Priya Sharma architect")).startswith(
        "I will search the web"
    )
    SettingsStore(rt.conn).set_kill_switch(True)
    assert reply(await turn(rt, "yes")) == ws.KILL_LINE
    assert searx.requests == []


# ------------------------------------------------------------------------------------------------ weather
async def test_weather_from_open_meteo_without_model_or_searxng(tmp_path):
    model, searx, extra = Model(), Searx(), Extra(weather=PUNE)
    rt = make_rt(tmp_path, model, searx, extra=extra)
    out = reply(await turn(rt, "what's the weather in Pune today"))
    assert out.startswith(
        "Pune, Maharashtra, India: 18°C now and partly cloudy. Today partly cloudy, 17 to 32°C"
    )
    assert out.endswith(ws.OPEN_METEO)
    assert extra.kinds("weather") == ["Pune"] and searx.requests == [] and model.calls == 0


async def test_weather_tomorrow(tmp_path):
    rt = make_rt(tmp_path, Model(), Searx(), extra=Extra(weather=PUNE))
    out = reply(await turn(rt, "what's the weather in Pune tomorrow"))
    assert "Tomorrow clear sky, 18 to 32°C, 10% chance of rain." in out and "now" not in out


async def test_weather_source_down_falls_back_to_searxng_then_plain_line(tmp_path):
    searx = Searx({"results": [result(1)]})
    rt = make_rt(tmp_path, Model(), searx, extra=Extra(fail={"weather"}))
    assert reply(await turn(rt, "what's the weather in Pune")) == ws.NO_WEATHER
    assert len(searx.requests) == 1


@pytest.mark.parametrize(
    ("q", "place"),
    [("weather in Pune today", "Pune"), ("forecast for New York, US tomorrow", "New York"),
     ("temperature in Delhi right now", "Delhi"), ("the weather like in Tokyo this weekend", "Tokyo")],
)  # fmt: skip
def test_place_of(q, place):
    assert open_sources.place_of(q) == place


# ------------------------------------------------------------------------------------------------ Wikipedia
async def test_wikipedia_beside_searxng_and_cited_by_name(tmp_path):
    model = Model("Alexander Graham Bell got the first US patent for the telephone in 1876 [2].")
    searx = Searx({"results": [result(1, content=LONG)]})
    extra = Extra(wiki=[WIKI])
    rt = make_rt(tmp_path, model, searx, extra=extra)
    out = reply(await turn(rt, "search the web for who invented the telephone"))
    assert "1876 [2]" in out and "[en.wikipedia.org](https://en.wikipedia.org/wiki/Telephone)" in out
    assert extra.kinds("wiki") == ["who invented the telephone"]


async def test_wikipedia_answers_when_searxng_is_down(tmp_path):
    model = Model("Alexander Graham Bell got the first US patent for the telephone in 1876 [1].")
    rt = make_rt(tmp_path, model, Searx(500, 500), extra=Extra(wiki=[WIKI]))
    out = reply(await turn(rt, "search the web for who invented the telephone"))
    assert "1876 [1]" in out and "Sources: [1] [en.wikipedia.org]" in out


async def test_both_down_is_unreachable(tmp_path):
    rt = make_rt(tmp_path, Model(), Searx(500, 500), extra=Extra(fail={"wiki"}))
    assert reply(await turn(rt, "search the web for who invented the telephone")) == ws.UNREACHABLE


async def test_no_wikipedia_for_news(tmp_path):
    extra = Extra(wiki=[WIKI])
    rt = make_rt(tmp_path, Model("Story [1]."), Searx({"results": [result(1, content=LONG)]}), extra=extra)
    await turn(rt, "what's the latest on the telephone industry")
    assert extra.kinds("wiki") == []


# ------------------------------------------------------------------------------------------------ page reads
async def test_result_pages_are_read_fenced_no_tools(tmp_path):
    # every top result page is opened (at most wsread.READ_PAGES), not only the top two with thin snippets
    fact = "Team Blue won the final 3-1 after extra time. " * 3
    pages = {
        "https://www.site1.com/story/1": fact,
        "https://www.site2.com/story/2": "Page two text about the final.",
    }
    extra = Extra(pages=pages)
    model = Model("Team Blue won 3-1 [1].")
    searx = Searx({"results": [result(i) for i in range(1, 9)]})
    rt = make_rt(tmp_path, model, searx, extra=extra)
    out = reply(await turn(rt, "search the web for who won the final"))
    assert extra.kinds("page") == [
        f"https://www.site{i}.com/story/{i}" for i in range(1, 6)
    ]  # five, never the sixth
    req = model.requests[0]
    assert not req.get("tools")
    user = req["messages"][1]["content"]
    start = user.index("[1] <data")
    block = user[start : user.index("</data>", start)]
    assert "page: Team Blue won the final 3-1" in block  # inside the fence, as data
    assert "Team Blue won 3-1 [1]." in out
    row = rt.conn.execute(
        "SELECT detail_json FROM audit_log WHERE event='web_search' ORDER BY id DESC"
    ).fetchone()
    assert '"fetched": 2' in row[0] and "site1" in row[0] and "Team Blue" not in row[0]


async def test_rich_snippets_still_read_pages(tmp_path):
    extra = Extra()
    rt = make_rt(tmp_path, Model("A [1]."), Searx({"results": [result(1, content=LONG), result(2, content=LONG)]}),
                 extra=extra)  # fmt: skip
    await turn(rt, "search the web for heat pumps")
    assert len(extra.kinds("page")) == 2


async def test_refused_page_keeps_the_snippet(tmp_path):
    extra = Extra()  # every page refused
    model = Model("Snippet one says so [1].")
    rt = make_rt(tmp_path, model, Searx({"results": [result(1)]}), extra=extra)
    out = reply(await turn(rt, "search the web for heat pumps"))
    assert "page:" not in model.requests[0]["messages"][1]["content"] and "[1]" in out


# ------------------------------------------------------------------------------------------------ Hinglish
async def test_hinglish_query_goes_to_english_first_no_tools(tmp_path):
    model = Model("largest cricket stadium in India", "Narendra Modi Stadium is the largest [1].")
    searx = Searx({"results": [result(1, content=LONG)]})
    rt = make_rt(tmp_path, model, searx)
    out = reply(await turn(rt, "internet pe dhoondo india ka sabse bada cricket stadium kaun sa hai"))
    first = model.requests[0]
    assert not first.get("tools") and first["messages"][0]["content"] == ws.TRANSLATE_PROMPT
    assert "<data" in first["messages"][1]["content"] and "sabse bada" in first["messages"][1]["content"]
    assert searx.queries == ["largest cricket stadium in India"]
    assert '(Searched in English for: "largest cricket stadium in India")' in out


@pytest.mark.parametrize(
    "bad",
    ["Sure! Here is the translation: largest cricket stadium in India, which is a great question you asked",
     "see http://evil.example", "<data>x</data>", "india ka sabse bada stadium kaun sa hai"],
)  # fmt: skip
async def test_implausible_translation_keeps_the_owners_words(tmp_path, bad):
    model = Model(bad, "Answer [1].")
    searx = Searx({"results": [result(1, content=LONG)]})
    rt = make_rt(tmp_path, model, searx)
    await turn(rt, "internet pe dhoondo india ka sabse bada stadium kaun sa hai")
    assert searx.queries == ["india ka sabse bada stadium kaun sa hai"]


async def test_translation_model_down_searches_original(tmp_path):
    searx = Searx({"results": [result(1, content=LONG)]})
    rt = make_rt(tmp_path, Model(500, 500, 500), searx)
    await turn(rt, "internet pe dhoondo india ka sabse bada stadium kaun sa hai")
    assert searx.queries == ["india ka sabse bada stadium kaun sa hai"]


async def test_hinglish_with_a_known_person_confirms_the_english_query(tmp_path):
    model = Model("Priya Sharma architect award", "Answer [1].")
    searx = Searx({"results": [result(1, content=LONG)]})
    rt = make_rt(tmp_path, model, searx)
    rt.conn.execute("INSERT INTO rel_people(name, created_utc) VALUES('Priya', 0)")
    out = reply(await turn(rt, "internet pe dhoondo priya sharma ko kaun sa award mila hai"))
    assert out == ws.CONFIRM.format(query="Priya Sharma architect award") and searx.requests == []
    await turn(rt, "yes")
    assert searx.queries == ["Priya Sharma architect award"] and model.calls == 2  # not translated twice


@pytest.mark.parametrize(
    ("q", "hit"),
    [("india ka sabse bada stadium kaun sa hai", True), ("भारत की राजधानी", True), ("who won the ipl final", False),
     ("python asyncio tutorial", False), ("best pizza in pune", False)],
)  # fmt: skip
def test_needs_translation(q, hit):
    assert ws.needs_translation(q) is hit


def test_relevant_drops_off_topic_rows_and_ranks_by_overlap():
    def r(i, title, snippet):
        return WebResult(title=title, url=f"https://s{i}.example/x", snippet=snippet, domain=f"s{i}.example")

    rows = [
        r(1, "EPFO member login", "Keep your password safe."),
        r(2, "Eiffel Tower history", "The tower project was bold."),
        r(3, "Passbook login", "Missed call for balance."),
        r(4, "Eiffel Tower: how it was built", "Construction began in January 1887."),
    ]
    out = ws.relevant(rows, "when the Eiffel Tower was built")
    assert [x.domain for x in out] == ["s4.example", "s2.example"]
    assert (
        ws.relevant(rows[:1] + rows[2:3], "eiffel tower") == rows[:1] + rows[2:3]
    )  # under two on-topic: unchanged


async def test_pages_read_are_the_top_two_relevant(tmp_path):
    extra = Extra()
    searx = Searx({"results": [result(1, title="EPFO login", content="Keep your password safe."),
                               result(2, title="Eiffel Tower history", content="The tower was bold."),
                               result(3, title="Eiffel Tower facts", content="Built for the 1889 fair.")]})  # fmt: skip
    rt = make_rt(tmp_path, Model("Built for the 1889 fair [2]."), searx, extra=extra)
    await turn(rt, "search the web for when the Eiffel Tower was built")
    assert extra.kinds("page") == [
        "https://www.site3.com/story/3",
        "https://www.site2.com/story/2",
    ]  # login dropped


async def test_searxng_down_is_said_when_only_wikipedia_was_checked(tmp_path):
    """seen on the installed app with SearXNG stopped: the answer was "I couldn't find a reliable answer to
    that on the web." with no word that the search service itself was down."""
    model = Model(ws.NOTHING_CLEAR)
    rt = make_rt(tmp_path, model, Searx(500, 500), extra=Extra(wiki=[WIKI]))
    out = reply(await turn(rt, "search the web for the tallest mountain in south america"))
    assert ws.NOTHING_CLEAR in out and ws.SEARX_DOWN_NOTE in out
    # an answer from Wikipedia alone says so too
    model = Model("Alexander Graham Bell got the first US patent for the telephone in 1876 [1].")
    rt = make_rt(tmp_path / "b", model, Searx(500, 500), extra=Extra(wiki=[WIKI]))
    out = reply(await turn(rt, "search the web for who invented the telephone"))
    assert "1876 [1]" in out and ws.SEARX_DOWN_NOTE in out and "Sources: [1] [en.wikipedia.org]" in out
    # SearXNG up: no note
    model = Model("Alexander Graham Bell got the first US patent for the telephone in 1876 [1].")
    rt = make_rt(tmp_path / "c", model, Searx({"results": [result(1)]}), extra=Extra(wiki=[WIKI]))
    assert ws.SEARX_DOWN_NOTE not in reply(await turn(rt, "search the web for who invented the telephone"))
