# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""(E2E domains). Live run on main 5b154e2 (web search ON):

- "is it cold in Shimla right now" was sent to Vitalis ("I can't check live weather information ... Asked: Vitalis");
  "kal bangalore mein baarish hogi kya" went to a general web search for "today".
- "weather" -> "Which city? ..." -> "Hyderabad" was answered with a countdown to a stored deadline.
- after a web answer, "and the day after?" was searched as the words "and the day after" (a film came back).

What must hold: these are weather questions (Open-Meteo, no model); the city given in answer to "Which city?" is the
place of the question just asked; a short "and ..." continuation the planner wants looked up is searched together with
the earlier question, never alone."""

from __future__ import annotations

import pytest

from personal_assistant.agent import websearch as ws
from personal_assistant.agent import websearch_auto as auto

from .helpers import Model, Searx, make_rt, reply, turn
from .test_auto import REPO, Places

pytestmark = pytest.mark.anyio


@pytest.mark.parametrize(
    "text, query",
    [
        ("is it cold in Shimla right now", "weather in Shimla right now"),
        ("is it raining in Pune", "weather in Pune"),
        ("is it hot in Delhi today?", "weather in Delhi today"),
        ("how cold is Manali", "weather in Manali"),
        ("how hot is Jaipur tomorrow", "weather in Jaipur tomorrow"),
        ("kal bangalore mein baarish hogi kya", "weather in bangalore tomorrow"),
        ("aaj Delhi mein garmi hai kya", "weather in Delhi today"),
    ],
)
def test_more_weather_questions_are_weather(text, query):
    it = ws.detect(text)
    assert it is not None and it.weather and it.query == query


@pytest.mark.parametrize(
    "text",
    [
        "is it cold in my room",  # the user's own place
        "is it hot",  # could be the food, the laptop ...: not a place question
        "how cold is my coffee",
        "how hot is the sun",  # 'the ...' is not a city
        "is it ok in Pune",
        "kal meeting mein kya hoga",  # no weather word
    ],
)
def test_not_weather(text):
    it = ws.detect(text)
    assert it is None or not it.weather


async def test_the_city_given_after_which_city_is_the_place(tmp_path):
    model = Model("MADE UP")
    extra = Places()
    rt = make_rt(tmp_path, model, Searx(), extra=extra)
    assert reply(await turn(rt, "weather tomorrow")) == ws.NO_HOME
    text = reply(await turn(rt, "Hyderabad"))
    assert extra.kinds("weather") == ["Hyderabad"] and model.calls == 0
    assert "Hyderabad" in text and "tomorrow" in text.lower() and "MADE UP" not in text


@pytest.mark.parametrize(
    "text", ["thanks", "never mind", "no", "add a task to buy milk", "my office", "it is 42"]
)
async def test_other_replies_after_which_city_are_not_a_place(tmp_path, text):
    extra = Places()
    rt = make_rt(tmp_path, Model("Okay.", "Okay.", "Okay."), Searx(), extra=extra)
    await turn(rt, "weather")
    await turn(rt, text)
    assert extra.kinds("weather") == []


async def test_a_city_is_only_a_place_right_after_which_city(tmp_path):
    extra = Places()
    rt = make_rt(tmp_path, Model("Okay.", "Okay.", "Okay.", "Okay."), Searx(), extra=extra)
    await turn(rt, "weather")
    await turn(rt, "hello")
    await turn(rt, "Hyderabad")
    assert extra.kinds("weather") == []


async def test_and_continuation_is_searched_with_the_earlier_question(tmp_path):
    model = Model(
        "6.00% [1].", "It was 6.25% [1]."
    )  # never the planner: live, it made up a "Sources: [3]" line
    searx = Searx(REPO, REPO, REPO)
    rt = make_rt(tmp_path, model, searx)
    await turn(rt, "search the web for RBI repo rate")
    await turn(rt, "and the year before?")
    assert searx.queries[1] == "RBI repo rate the year before"
    assert "and the year before" not in searx.queries


def test_and_continuation_is_not_a_new_question_chatter_or_about_the_owner():
    assert auto.plain_followup("RBI repo rate", "and the year before") == "RBI repo rate the year before"
    assert auto.plain_followup("RBI repo rate", "and what is 2+2") is None
    assert auto.plain_followup("RBI repo rate", "and thanks") is None
    for command in (
        "and add task milk",
        "and start focus",
        "and delete all tasks",
        "and log 2 glasses water",
    ):
        assert auto.plain_followup("RBI repo rate", command) is None
    assert (
        auto.plain_followup("RBI repo rate", "and one more thing about the rate cut history please") is None
    )
    assert (
        auto.plain_followup("RBI repo rate", "and the year before", loose=True)
        == "RBI repo rate the year before"
    )
    assert auto.plain_followup("RBI repo rate", "and my tasks", loose=True) is None
    assert (
        auto.plain_followup("RBI repo rate", "aur Chennai mein", loose=True) == "RBI repo rate Chennai mein"
    )


async def test_hinglish_place_follow_up_drops_the_postposition(tmp_path):
    extra = Places()
    rt = make_rt(tmp_path, Model(), Searx(), extra=extra)
    await turn(rt, "kal bangalore mein baarish hogi kya")
    text = reply(await turn(rt, "aur Chennai mein?"))
    assert extra.kinds("weather") == ["bangalore", "Chennai"] and "Chennai" in text


def test_weather_plus_a_command_is_not_one_forecast():
    it = ws.detect("weather in Mumbai and add a task to buy an umbrella")
    assert it is None or not it.weather
    assert ws.detect("weather in Port Blair and Havelock").weather  # two places stay a weather question


async def test_a_question_plus_a_command_is_not_offered_the_lookup(tmp_path):
    # live: the planner asked for the lookup, the whole sentence became the "place" and the task was never added
    model = Model("Okay.", "Okay.")
    rt = make_rt(tmp_path, model, Searx(), extra=Places())
    await turn(rt, "weather in Mumbai and add a task to buy an umbrella")
    assert model.requests and all(
        "web__lookup" not in {t["function"]["name"] for t in r.get("tools", [])} for r in model.requests
    )
