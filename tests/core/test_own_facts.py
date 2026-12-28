"""A saved allergy is used, by code, and never reaches a model."""

import json

import pytest

from personal_assistant.agent import own_facts

from .helpers import FakeModel, collect, make_runtime, text_chunks, types

pytestmark = pytest.mark.anyio


def said(evs):
    return "".join(e.text for e in evs if e.type == "text_delta")


@pytest.fixture
def model():
    return FakeModel(*[text_chunks("I don't have any allergy information.")] * 6)


async def test_the_saved_allergy_is_named_without_a_model(tmp_path, model):
    rt = make_runtime(tmp_path, model)
    await rt.assistant.memory.create("I am allergic to peanuts")
    evs = await collect(rt, "what am I allergic to")
    assert "peanuts" in said(evs) and types(evs).count("turn_done") == 1 and model.requests == []


async def test_a_spoken_answer_is_shown_and_not_said(tmp_path, model):
    rt = make_runtime(tmp_path, model)
    await rt.assistant.memory.create("I am allergic to peanuts")
    parts = [
        e.text for e in await collect(rt, "What am I allergic to?", source="voice") if e.type == "text_delta"
    ]
    assert (
        parts[0] == own_facts.ON_SCREEN
        and parts[1].strip().startswith("[memory.allergy:")
        and "peanuts" in parts[1]
    )


async def test_the_answer_is_never_replayed_to_the_model(tmp_path, model):
    rt = make_runtime(tmp_path, model)
    await rt.assistant.memory.create("I am allergic to peanuts")
    await collect(rt, "what am I allergic to")
    await collect(rt, "tell me a short joke about cricket")
    assert model.requests and "peanut" not in json.dumps(model.requests)


async def test_after_forgetting_it_says_none_is_saved_and_proposes_nothing(tmp_path, model):
    rt = make_runtime(tmp_path, model)
    m = await rt.assistant.memory.create("I am allergic to peanuts")
    await rt.assistant.memory.delete(m.id)
    evs = await collect(rt, "what am I allergic to now")
    assert said(evs) == own_facts.NONE_SAVED and "approval_required" not in types(evs)


async def test_someone_elses_allergy_is_not_the_owners(tmp_path, model):
    rt = make_runtime(tmp_path, model)
    await rt.assistant.memory.create("Riya is allergic to shellfish")
    out = said(await collect(rt, "what are my allergies"))
    assert own_facts.NONE_SAVED in out and "Other saved notes" in out


async def test_a_snack_leaves_out_the_allergen(tmp_path, model):
    rt = make_runtime(tmp_path, model)
    await rt.assistant.memory.create("I am allergic to peanuts and bananas")
    out = said(await collect(rt, "suggest a snack"))
    assert "apple" in out and "banana" not in out and "peanut" not in out and model.requests == []


async def test_an_allergy_it_cannot_match_gets_no_food(tmp_path, model):
    rt = make_runtime(tmp_path, model)
    await rt.assistant.memory.create("I am allergic to kiwi")
    assert said(await collect(rt, "suggest a snack")) == own_facts.CANT_MATCH


@pytest.mark.parametrize(
    "text",
    ["what am I allergic to", "What are my allergies?", "do I have any allergies", "am I allergic to peanuts?",
     "jarvis, remind me what I'm allergic to", "mujhe kis cheez se allergy hai"],
)  # fmt: skip
def test_ways_to_ask(text):
    assert own_facts.allergy_question(text)


@pytest.mark.parametrize(
    "text",
    ["forget that I'm allergic to peanuts", "remember that I am allergic to peanuts", "what is Riya allergic to",
     "I think I'm having an allergic reaction", "what helps with allergies"],
)  # fmt: skip
def test_not_that_question(text):
    assert not own_facts.allergy_question(text)


@pytest.mark.parametrize(
    ("text", "meal"),
    [("suggest a snack", "snack"), ("what should I eat for dinner", "meal"), ("recommend a quick breakfast", "breakfast"),
     ("what should i eat", "meal"), ("suggest a name for the app", None), ("suggest a thai dinner recipe", None),
     ("what should I make a priority", None), ("give me an idea", None), ("what can I make", None)],
)  # fmt: skip
def test_food_questions(text, meal):
    assert own_facts.food_question(text) == meal


@pytest.mark.parametrize(
    ("memory", "groups", "understood"),
    [("I am allergic to peanuts", {"nut", "pulse"}, True), ("I have a milk allergy", {"milk"}, True),
     ("I'm allergic to dust and eggs", {"egg"}, True), ("I am not allergic to milk", set(), False),
     ("mujhe doodh se allergy hai", {"milk"}, True), ("I have an allergy", set(), False)],
)  # fmt: skip
def test_allergens(memory, groups, understood):
    assert own_facts.allergens(memory) == (groups, understood)
