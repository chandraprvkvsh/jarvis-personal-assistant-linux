# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""after research picked one power bank, "why that one?" searched again and explained another product as
if it had been the pick, and "which of those costs could I put off?" got "Do you mean your tasks and plans ...?"."""

from __future__ import annotations

import json

import httpx
import pytest

from .helpers import reply, text_sse, turn
from .test_research import Brain, world

pytestmark = pytest.mark.anyio
ASK = "Research the best power bank under 2000 rupees on Amazon.in"


class Talk(Brain):
    """The research brain, and then the answer to the follow-up."""

    def __init__(self, said):
        super().__init__()
        self.said, self.asked = said, []

    def handler(self, request):
        user = json.loads(request.content)["messages"][-1]["content"]
        if "The user asked before:" in user:
            self.asked.append(user)
            return httpx.Response(
                200, content=text_sse(self.said), headers={"content-type": "text/event-stream"}
            )
        return super().handler(request)


@pytest.mark.parametrize(
    "ask",
    ["why that one?", "Which of those could I put off buying until March?", "is the second one cheaper?"],
)
async def test_a_question_about_the_research_is_answered_from_it(tmp_path, ask):
    brain = Talk("The Volt One 20000mAh was named best under 2000 rupees [2].")
    rt = world(tmp_path, brain)
    await turn(rt, ASK)
    said = reply(await turn(rt, ask))
    assert "Volt One" in said and "Do you mean" not in said and "Sources:" in said
    assert len(brain.asked) == 1 and "Volt One" in brain.asked[0]


async def test_another_subject_is_not_answered_from_the_research(tmp_path):
    brain = Talk("The Volt One 20000mAh was named best [1].")
    rt = world(tmp_path, brain)
    await turn(rt, ASK)
    for ask in (
        "what is on my task list?",
        "remind me to order it tomorrow at 9 am",
        "what is the capital of Australia?",
    ):
        await turn(rt, ask)
    assert not brain.asked


async def test_a_refused_answer_leaves_no_earlier_research_to_follow_up(tmp_path):
    from personal_assistant.agent import websearch_auto as auto

    rt = world(tmp_path, Talk("The Volt One 20000mAh was named best [2]."))
    await turn(rt, ASK)
    assert auto._last(rt.assistant)["c"].kept

    async def refused(_text, **_kw):
        return "I can't say that."

    rt.assistant._gate_output = refused
    await turn(rt, "Research the best phone charger under 1000 rupees on Amazon.in")
    last = auto._last(rt.assistant).get("c")
    assert last is None or last.kept is None
