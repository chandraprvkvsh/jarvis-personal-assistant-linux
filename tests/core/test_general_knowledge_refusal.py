# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""The same general-knowledge question was answered in one run and refused in the next."""

from __future__ import annotations

import pytest
from tests.websearch.helpers import Model, Searx, make_rt, reply, turn

from personal_assistant.agent.loop import topic_refusal

pytestmark = pytest.mark.anyio
ASK = "In one sentence, why do leaves turn yellow in autumn?"
REFUSAL = (
    "I cannot answer questions about general knowledge or outside-world facts. I'm here to help with your tasks, notes, "
    "health logs, and personal planning."
)
ANSWER = "Chlorophyll breaks down and the yellow pigments show."


def _rt(tmp_path, *script):
    model = Model(*script)
    rt = make_rt(tmp_path, model, Searx())
    rt.assistant.route_model_enabled = False
    return rt, model


@pytest.mark.parametrize("stream", [True, False])
async def test_a_refusal_of_general_knowledge_is_not_shown_and_asked_again_once(tmp_path, stream):
    rt, model = _rt(tmp_path, REFUSAL, ANSWER)
    rt.assistant.stream_sentences = stream
    out = reply(await turn(rt, ASK))
    assert ANSWER in out and "cannot answer" not in out and "not checked against a live source" in out
    assert model.calls == 2


async def test_a_second_refusal_is_shown_and_never_loops(tmp_path):
    rt, model = _rt(tmp_path, REFUSAL, REFUSAL, ANSWER)
    out = reply(await turn(rt, ASK))
    assert "general knowledge" in out and model.calls == 2


async def test_a_good_first_answer_is_untouched(tmp_path):
    rt, model = _rt(tmp_path, ANSWER)
    assert reply(await turn(rt, ASK)).startswith(ANSWER) and model.calls == 1


@pytest.mark.parametrize(
    "text",
    [
        "I can't give you a dose. Please ask a doctor or pharmacist.",
        "I can't tell you a dose from general knowledge.",
        "I'm not able to give medical advice from general knowledge.",
        "I cannot help with that.",
        "I can't answer that because it is private.",
        "I can't send email. General knowledge questions are fine.",
        "I can't check live prices.",
        "I " * 3000,
    ],
)
def test_other_refusals_stand(text):
    assert not topic_refusal(text)


@pytest.mark.parametrize(
    "text",
    [
        REFUSAL,
        "I'm sorry, but I can\u2019t help with general knowledge questions.",
        "I'm not able to answer trivia.",
    ],
)
def test_the_refusal_is_recognised(text):
    assert topic_refusal(text)
