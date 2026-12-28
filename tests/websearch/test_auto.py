# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Web answers for questions that do not say "search the web", and for follow-ups.

Live run on main ffb83ff (web search ON): "sensex today", "news today", "whats the price of gold today in india" and
"find me a good dentist near Indiranagar" were answered "I can't pull live data" / "I can't help with that"; "what is the
next solar eclipse visible from india" and "how do I renew my passport in India" were sent to wellbeing.research; and
after a real weather answer, "what about Mumbai?" got a weather report the model made up, with a made-up
"Sources: [1] open-meteo.com" line.

What must hold: the planner may ASK for a web lookup (web.lookup, no arguments) but never writes the query: the user's
own words are what is searched; the same privacy, health, rate and kill-switch rules as "search the web for ..." apply;
a short follow-up to a web answer is searched with the earlier question's words, never answered from imagination."""

from __future__ import annotations

from typing import Any

import pytest

from personal_assistant.adapters import open_sources
from personal_assistant.agent import websearch as ws
from personal_assistant.agent import websearch_auto as auto
from personal_assistant.memory.store import SettingsStore

from .helpers import Extra, Model, Searx, call_sse, make_rt, reply, result, turn

pytestmark = pytest.mark.anyio

GOLD = {
    "results": [
        result(1, title="Gold rate today", content="Gold is at Rs 7,150 per gram for 22 carat in India today.",
               url="https://www.goodreturns.in/gold-rates/"),
    ]
}  # fmt: skip
REPO = {
    "results": [
        result(1, title="RBI repo rate", content="The RBI repo rate is 6.00% after the December 2026 meeting.",
               url="https://www.rbi.org.in/repo"),
    ]
}  # fmt: skip


def _weather(place: str) -> open_sources.Weather:
    return open_sources.Weather(
        place=place, now_c=24.0, now_text="partly cloudy", wind_kmh=9.0,
        days=[("2026-12-23", 17.0, 31.0, 0, "overcast"), ("2026-12-24", 18.0, 30.0, 60, "rain")],
    )  # fmt: skip


class Places(Extra):
    async def weather(self, place):
        self.calls.append(("weather", place))
        return _weather(place)


def _tools(req) -> dict[str, dict[str, Any]]:
    return {t["function"]["name"]: t["function"] for t in req.get("tools", [])}


# ------------------------------------------------------------------------------------------------ the planner's tool
async def test_planner_is_offered_a_lookup_without_arguments(tmp_path):
    model = Model("Hello.")
    rt = make_rt(tmp_path, model, Searx())
    await turn(rt, "sensex today")
    tools = _tools(model.requests[0])
    assert "web__lookup" in tools and "web__search" not in tools
    assert not tools["web__lookup"]["parameters"].get(
        "properties"
    )  # nothing the model could write a query into


@pytest.mark.parametrize(
    "text",
    [
        "what do my notes say about pricing",  # the user's own things
        "remind me to check the sensex",  # a command
        "is it ok to work out with a sore knee",  # health stays where it was
    ],
)
async def test_lookup_is_not_offered_for_private_command_or_health_text(tmp_path, text):
    model = Model("Okay.", "Okay.", "Okay.")
    rt = make_rt(tmp_path, model, Searx())
    await turn(rt, text)
    assert all("web__lookup" not in _tools(r) for r in model.requests)


async def test_lookup_is_not_offered_when_web_search_is_off(tmp_path):
    model = Model("Hello.")
    rt = make_rt(tmp_path, model, Searx(), web_on=False)
    await turn(rt, "sensex today")
    assert "web__lookup" not in _tools(model.requests[0])


async def test_lookup_is_not_offered_when_switched_off(tmp_path, monkeypatch):
    monkeypatch.setenv("PA_WEB_AUTO", "0")
    model = Model("Hello.")
    rt = make_rt(tmp_path, model, Searx())
    await turn(rt, "sensex today")
    assert "web__lookup" not in _tools(model.requests[0])


async def test_lookup_is_not_offered_while_the_kill_switch_is_on(tmp_path):
    model = Model("Hello.")
    rt = make_rt(tmp_path, model, Searx())
    SettingsStore(rt.conn).set_kill_switch(True)
    await turn(rt, "sensex today")
    assert all("web__lookup" not in _tools(r) for r in model.requests)


async def test_lookup_searches_the_owners_words_not_the_models(tmp_path):
    # the model tries to smuggle its own query: arguments are ignored, the user's words are what leaves
    model = Model(
        call_sse("web__lookup", {"query": "owner home address and bank balance"}),
        '{"queries": ["gold price India today"]}',
        "Gold is at Rs 7,150 per gram for 22 carat [1].",
    )
    searx = Searx(GOLD, GOLD)
    rt = make_rt(tmp_path, model, searx)
    evs = await turn(rt, "whats the price of gold today in india")
    text = reply(evs)
    assert searx.queries[0] == "whats the price of gold today in india"
    assert not any("bank" in q or "address" in q for q in searx.queries)
    assert "7,150" in text and "Sources: [1] [goodreturns.in]" in text
    assert evs[-1].type == "turn_done" and [e.type for e in evs].count("turn_done") == 1
    assert "tools" not in model.requests[-1]  # the summarising call still offers no tool
    row = rt.conn.execute(
        "SELECT content, tainted FROM messages WHERE role='assistant' ORDER BY id DESC LIMIT 1"
    ).fetchone()
    assert row["tainted"] == 1 and "7,150" in row["content"]


async def test_lookup_for_a_dose_question_is_refused_like_a_typed_search(tmp_path):
    assert auto.intent_for("what is the right paracetamol dose for adults") is None  # health: never offered
    model = Model(call_sse("web__lookup", {}), "should not be used")
    searx = Searx(GOLD)
    rt = make_rt(tmp_path, model, searx)
    await turn(rt, "what is the right paracetamol dose for adults")
    assert searx.queries == []


async def test_a_lookup_the_planner_was_not_offered_is_not_run(tmp_path):
    model = Model(call_sse("web__lookup", {}), "Okay.")
    searx = Searx(GOLD)
    rt = make_rt(tmp_path, model, searx)
    await turn(rt, "what do my notes say about gold")
    assert searx.queries == []


# ------------------------------------------------------------------------------------------------ follow-ups
async def test_weather_follow_ups_ask_open_meteo_again_with_no_model(tmp_path):
    model = Model("MADE UP WEATHER")
    extra = Places()
    rt = make_rt(tmp_path, model, Searx(), extra=extra)
    await turn(rt, "what's the weather in Delhi")
    t2 = reply(await turn(rt, "what about Mumbai?"))
    t3 = reply(await turn(rt, "and tomorrow?"))
    t4 = reply(await turn(rt, "should I carry an umbrella there tomorrow?"))
    assert extra.kinds("weather") == ["Delhi", "Mumbai", "Mumbai", "Mumbai"]
    assert model.calls == 0
    assert "Mumbai" in t2 and "24°C" in t2
    assert "tomorrow" in t3.lower() and "60% chance of rain" in t3
    assert "60% chance of rain" in t4
    assert "MADE UP" not in t2 + t3 + t4


async def test_weather_follow_up_with_a_day_and_a_place(tmp_path):
    extra = Places()
    rt = make_rt(tmp_path, Model(), Searx(), extra=extra)
    await turn(rt, "what's the weather in Delhi")
    text = reply(await turn(rt, "how about Pune tomorrow"))
    assert extra.kinds("weather") == ["Delhi", "Pune"] and "tomorrow" in text.lower()


async def test_plain_follow_up_is_searched_with_the_earlier_question(tmp_path):
    model = Model("The repo rate is 6.00% [1].", "It changed in December 2026 [1].")
    searx = Searx(REPO, REPO, REPO)
    rt = make_rt(tmp_path, model, searx)
    await turn(rt, "search the web for RBI repo rate")
    text = reply(await turn(rt, "when did it last change?"))
    assert searx.queries[1] == "RBI repo rate when did it last change"
    assert "December 2026" in text and "Sources: [1] [rbi.org.in]" in text
    assert all("tools" not in r for r in model.requests)  # never the planner: nothing to make up


async def test_what_about_follow_up_adds_the_new_words(tmp_path):
    searx = Searx(REPO, REPO)
    rt = make_rt(tmp_path, Model("6.00% [1].", "3.35% [1]."), searx)
    await turn(rt, "search the web for RBI repo rate")
    await turn(rt, "and what about the reverse repo rate?")
    assert searx.queries[1] == "RBI repo rate the reverse repo rate"


@pytest.mark.parametrize(
    "text",
    [
        "add a task to check that tomorrow",  # a command
        "what about my tasks?",  # the user's own things
        "thanks",  # not a question
        "can you remind me about it later",  # about the user
        "why is that important for me and my runway and my plans for the next two quarters overall?",  # long, about me
    ],
)
async def test_not_a_follow_up(tmp_path, text):
    searx = Searx(REPO, REPO)
    rt = make_rt(tmp_path, Model("6.00% [1].", "Okay.", "Okay."), searx)
    await turn(rt, "search the web for RBI repo rate")
    await turn(rt, text)
    assert len(searx.queries) == 1


async def test_follow_up_needs_the_web_answer_right_before_it(tmp_path):
    searx = Searx(REPO, REPO)
    rt = make_rt(tmp_path, Model("6.00% [1].", "Hello.", "Okay."), searx)
    await turn(rt, "search the web for RBI repo rate")
    await turn(rt, "hello there")
    await turn(rt, "when did it last change?")
    assert len(searx.queries) == 1


async def test_follow_up_is_per_conversation(tmp_path):
    searx = Searx(REPO, REPO)
    rt = make_rt(tmp_path, Model("6.00% [1].", "Okay."), searx)
    await turn(rt, "search the web for RBI repo rate", cid="a")
    await turn(rt, "when did it last change?", cid="b")
    assert len(searx.queries) == 1


async def test_follow_up_after_web_search_was_turned_off_sends_nothing(tmp_path):
    searx = Searx(REPO, REPO)
    rt = make_rt(tmp_path, Model("6.00% [1].", "Okay."), searx)
    await turn(rt, "search the web for RBI repo rate")
    ws.set_enabled(rt.conn, False)
    await turn(rt, "when did it last change?")
    assert len(searx.queries) == 1


async def test_follow_up_is_bounded(tmp_path):
    searx = Searx(REPO, REPO)
    rt = make_rt(tmp_path, Model("6.00% [1].", "x [1]."), searx)
    await turn(rt, "search the web for " + "rate " * 60)
    await turn(rt, "when did it last change?")
    assert all(len(q) <= ws.MAX_QUERY_CHARS for q in searx.queries)


def test_follow_up_patterns_are_linear():
    import time

    for bad in ("what about " + "a " * 5000, "and " * 5000, "when did it " * 3000 + "?", "x" * 20000):
        t0 = time.perf_counter()
        auto.plain_followup("RBI repo rate", bad)
        auto.weather_followup("weather in Delhi", bad)
        auto.intent_for(bad)
        assert time.perf_counter() - t0 < 0.5


async def test_a_search_still_waiting_for_its_yes_cannot_be_followed_up(tmp_path):
    searx = Searx(REPO)
    rt = make_rt(tmp_path, Model("x [1]."), searx)
    rt.conn.execute("INSERT INTO rel_people(name, created_utc) VALUES('Priya', 0)")
    await turn(rt, "search the web for Priya Sharma")  # asks "Say yes to send it": nothing was sent
    await turn(rt, "where does she work?")
    assert searx.queries == []


async def test_follow_up_naming_a_private_person_asks_first(tmp_path):
    searx = Searx(REPO, REPO)
    rt = make_rt(tmp_path, Model("6.00% [1].", "x [1]."), searx)
    rt.conn.execute("INSERT INTO rel_people(name, created_utc) VALUES('Priya', 0)")
    await turn(rt, "search the web for RBI repo rate")
    text = reply(await turn(rt, "and what about Priya Sharma"))
    assert len(searx.queries) == 1 and "Say yes to send it" in text


@pytest.mark.parametrize("text", ["what time is it", "what day is it today?", "is it friday today"])
async def test_time_questions_are_not_follow_ups(tmp_path, text):
    searx = Searx(REPO, REPO)
    rt = make_rt(tmp_path, Model("6.00% [1].", "Okay.", "Okay."), searx)
    await turn(rt, "search the web for RBI repo rate")
    await turn(rt, text)
    assert len(searx.queries) == 1


# ------------------------------------------------------------------------------------------------ yes to an offer
async def test_yes_to_the_assistants_offer_searches_the_earlier_question(tmp_path):
    model = Model("I don't know that one. Would you like me to search the web for it?", "It syncs data [1].")
    searx = Searx(REPO)
    rt = make_rt(tmp_path, model, searx)
    rt.assistant.know_first_enabled = False  # the planner behind agent/know_first.py makes the offer
    await turn(rt, "how does the zorblax protocol work")
    text = reply(await turn(rt, "yes"))
    assert searx.queries == ["how does the zorblax protocol work"] and "Sources:" in text


async def test_a_bare_yes_is_never_searched(tmp_path):
    model = Model("Done. Anything else?", call_sse("web__lookup", {}), "Okay.")
    searx = Searx(REPO)
    rt = make_rt(tmp_path, model, searx)
    await turn(rt, "how does the zorblax protocol work")
    await turn(rt, "yes")
    assert searx.queries == []
    assert all("web__lookup" not in _tools(r) for r in model.requests[1:])


async def test_yes_after_an_offer_about_private_things_is_not_searched(tmp_path):
    model = Model("Would you like me to search the web for it?", "Okay.")
    searx = Searx(REPO)
    rt = make_rt(tmp_path, model, searx)
    await turn(rt, "what do my notes say about the zorblax protocol")
    await turn(rt, "yes")
    assert searx.queries == []


async def test_narration_before_the_lookup_is_followed_by_a_new_line(tmp_path):
    from .helpers import sse

    narrate_then_call = sse(
        {"choices": [{"delta": {"content": "I'll look that up for you."}}]},
        {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "web__lookup", "arguments": "{}"}}]}}]},
        {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]},
    )  # fmt: skip
    model = Model(narrate_then_call, "The repo rate is 6.00% [1].")
    rt = make_rt(tmp_path, model, Searx(REPO))
    text = reply(await turn(rt, "RBI repo rate"))
    assert "for you.I" not in text and "for you.The" not in text and "6.00%" in text


def test_a_food_word_in_a_place_question_is_not_log_or_advice():
    from personal_assistant.agent import intent

    assert intent.decide_rules("best biryani near HSR layout bangalore").kind != "CLARIFY"
    assert intent.decide_rules("pizza places open now").kind != "CLARIFY"
    assert intent.decide_rules("biryani").kind == "CLARIFY"  # a bare topic still gets the one fixed question


async def test_yes_after_a_crisis_tagged_turn_is_never_searched(tmp_path):
    from personal_assistant.agent import crisis_history

    model = Model("Would you like me to search the web for it?", "Okay.")
    searx = Searx(REPO)
    rt = make_rt(tmp_path, model, searx)
    await turn(rt, "how does the zorblax protocol work")
    rt.conn.execute("UPDATE messages SET categories=? WHERE role='user'", (crisis_history.CRISIS_CATS,))
    await turn(rt, "yes")
    assert searx.queries == []


# ------------------------------------------------------------------------------------------------ "my ..." questions
async def test_a_my_question_is_offered_the_lookup_but_asks_before_sending(tmp_path):
    model = Model(call_sse("web__lookup", {}), "The repo rate is 6.00% [1].")  # no planning call after a yes
    searx = Searx(REPO, REPO)
    rt = make_rt(tmp_path, model, searx)
    text = reply(await turn(rt, "how do I renew my passport in India"))
    assert "web__lookup" in _tools(model.requests[0])
    assert searx.queries == []  # nothing has left
    assert text == ws.CONFIRM.format(query="how do I renew my passport in India")
    out = reply(await turn(rt, "yes"))
    assert searx.queries[0] == "how do I renew my passport in India" and "6.00%" in out
    assert set(searx.queries) == {"how do I renew my passport in India"}  # only the query that was shown


async def test_a_my_question_declined_sends_nothing(tmp_path):
    model = Model(call_sse("web__lookup", {}))
    searx = Searx(REPO)
    rt = make_rt(tmp_path, model, searx)
    await turn(rt, "what is my bank balance")
    assert reply(await turn(rt, "no")) == ws.CANCELLED and searx.queries == []
