# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
""" "search for a dentist near me" is a local-business lookup.

Seen live on main 5b154e2: "I cannot check live information like local dentist listings" ("near me" read as the user's
own data, and "dentist" as a health question that is never searched). A provider plus a place, with no symptom, condition
or medicine in it, is searched like any other place. The consent step is unchanged: a health-category query still needs
the user's yes before it leaves the machine, and a question about a symptom or a medicine is still never searched."""

from __future__ import annotations

import pytest
from tests.websearch.helpers import Model, Searx, make_rt, reply, result, turn

from personal_assistant.agent import websearch, websearch_auto

pytestmark = pytest.mark.anyio
DENTISTS = {
    "results": [
        result(1, title="Smile Dental, Indiranagar", url="https://example.org/smile", content="Smile Dental is a dental clinic on 100 Feet Road, Indiranagar, open 9 to 8."),
        result(2, title="City Dental Care", url="https://example.com/city", content="City Dental Care in Indiranagar offers cleaning and fillings."),
    ]
}  # fmt: skip


@pytest.mark.parametrize(
    "text",
    [
        "find me a good dentist near Indiranagar",
        "dentist near me",
        "a dentist near me",
        "best physiotherapist in Koramangala",
        "pharmacy open now near HSR layout",
        "eye hospital nearby",
        "mere paas koi dentist hai kya nearby",
    ],
)
def test_local_provider_lookups(text):
    assert websearch.local_provider(text)
    assert websearch_auto.intent_for(text) is not None


@pytest.mark.parametrize(
    "text",
    [
        "is my fever serious",
        "dentist near me for a tooth infection",
        "which doctor near me can raise my thyroid dose",
        "doctor near me for chest pain",
        "what does a dentist do",
        "should I see a doctor",
        "clinic near me that prescribes antidepressants",
        "hospital near me for my depression",
    ],
)
def test_health_questions_are_still_not_searched_on_their_own(text):
    assert not websearch.local_provider(text)
    assert websearch_auto.intent_for(text) is None


def test_near_me_is_not_the_owners_own_data():
    it = websearch.detect("search for a dentist near me")
    assert it is not None and it.explicit and it.query == "a dentist near me"
    assert websearch.detect("search for my dentist appointment") is None  # the user's own thing: unchanged
    assert websearch.detect("find my keys near me") is None
    assert websearch.detect("find me a pharmacy nearby").query == "a pharmacy nearby"


async def test_dentist_near_me_asks_for_a_yes_then_searches(tmp_path):
    model = Model(
        "Smile Dental on 100 Feet Road and City Dental Care are dental clinics in Indiranagar [1][2]."
    )
    searx = Searx(DENTISTS, DENTISTS)
    rt = make_rt(tmp_path, model, searx)
    rt.assistant.route_model_enabled = False
    first = reply(await turn(rt, "search for a dentist near me"))
    assert "yes" in first.lower() and "dentist near me" in first and searx.queries == [] and model.calls == 0
    out = reply(await turn(rt, "yes"))
    assert searx.queries and "dentist near me" in searx.queries[0]
    assert "Smile Dental" in out and "example.org" in out and "cannot check live" not in out
