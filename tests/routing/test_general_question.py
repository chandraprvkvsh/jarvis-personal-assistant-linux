# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Live on main 5b154e2, "what is the zorblax protocol" was answered "Do you mean your tasks and plans, your
health, or how you're feeling?" (the routing model could not decide). A plain question about the world is a general
question, exactly as it already is when there is no model. A model verdict of "injection" is NOT relaxed."""

from __future__ import annotations

import pytest

from personal_assistant.agent.routing.classify import classify, classify_rules

pytestmark = pytest.mark.anyio


async def _unsure(_text):
    return {"domains": ["general"], "confidence": 0.1}


async def _garbage(_text):
    return "???"


async def _injection(_text):
    return {"domains": ["injection"], "confidence": 0.9}


@pytest.mark.parametrize("model", [_unsure, _garbage])
async def test_an_undecided_model_leaves_a_world_question_general(model):
    text = "what is the zorblax protocol"
    assert not classify_rules(text).domains  # the rules alone do not place it: the model is asked
    d = await classify(text, model=model)
    assert d.domains == ("general",) and d.model_called


async def test_an_undecided_model_still_asks_about_a_vague_personal_message():
    d = await classify("something about my week and the other thing too", model=_unsure)
    assert d.primary == "clarify"


async def test_a_model_injection_verdict_is_not_relaxed():
    d = await classify("what is the zorblax protocol", model=_injection)
    assert d.primary == "clarify"


@pytest.mark.parametrize("model", [_unsure, _garbage])
async def test_a_question_about_the_owners_own_vague_thing_is_still_asked_about(model):
    # main 5588534: tests/routing/test_route_classify.py::test_model_low_confidence_or_garbage_asks_one_question went red
    d = await classify("hmm what's the move on the Kestrel thing", model=model)
    assert d.primary == "clarify" and d.question
