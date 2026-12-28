# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""The thinking model is asked only for an advice answer that needs it (agent/think.py); everything else is "-nothink"."""

from __future__ import annotations

import dataclasses

import pytest

from personal_assistant import config
from personal_assistant.agent import think

from .advice_helpers import Model, make_adv_rt, reply, say

BIG = (
    "Should I raise a small angel round now or wait? We have 7 months of runway, but the pilot closes in January, and my "
    "cofounder wants to hire 2 people, although we have only one paying customer."
)
SMALL = "should I take on the extra client this week given how it has gone"
OK = "Hold off on the client until the deck [c1] is done."


@pytest.mark.parametrize(
    ("text", "want"),
    [
        (BIG, True),
        ("Should I take the job offer? Think it through.", True),
        ("think this through with me: do I hire now", True),
        ("Think carefully before you answer: should I move?", True),
        ("Take your time. Should I quit?", True),
        (SMALL, False),
        ("I think I should call her", False),
        ("I need to think it through before Friday", False),
        ("I can't stop thinking about it", False),
        ("What's due today?", False),
        ("Should I take it or not?", False),
        ("Remind me to think about the offer", False),
        ("What do you think?", False),
        # long, but no choice in it
        ("I had 3 meetings today and 2 calls, but the deck is not done and my cofounder is away, and if I am honest I am tired "
         "because I slept 4 hours and also the train was late", False),
    ],
)  # fmt: skip
def test_when_it_is_wanted(text, want):
    assert think.wanted(text) is want


def test_twin_and_default():
    assert think.twin("local-model-nothink") == "local-model-think"
    assert think.twin("local-model") is None and think.twin("other") is None
    cfg = config.load_llm_config(
        {"LLM_BASE_URL": "http://127.0.0.1:9/v1", "LLM_API_KEY": "k", "LLM_MODEL": ""}
    )
    assert cfg is not None and cfg.model == "local-model-nothink"


def runtime(tmp_path, *script, name="m-nothink"):
    rt, m = make_adv_rt(tmp_path, model=Model(*script))
    rt.assistant.llm.cfg = dataclasses.replace(rt.assistant.llm.cfg, model=name)
    return rt, m


@pytest.mark.anyio
async def test_a_weighty_choice_is_thought_about_with_room_for_it(tmp_path):
    rt, m = runtime(tmp_path, OK, OK)
    assert "Hold off" in reply(await say(rt, BIG))
    asked = [r for r in m.requests if r["model"] == "m-think"]
    assert len(asked) == 1 and asked[0]["max_tokens"] >= 4000 and "reasoning_effort" not in asked[0]


@pytest.mark.anyio
async def test_an_ordinary_question_never_thinks(tmp_path):
    rt, m = runtime(tmp_path, OK, OK)
    await say(rt, SMALL)
    assert m.requests and {r["model"] for r in m.requests} == {"m-nothink"}
    assert all(r["reasoning_effort"] == "none" for r in m.requests)


@pytest.mark.anyio
async def test_a_failed_thinking_call_falls_back(tmp_path):
    rt, m = runtime(tmp_path, 500, OK)
    assert "Hold off" in reply(await say(rt, BIG))
    assert [r["model"] for r in m.requests] == ["m-think", "m-nothink"]


@pytest.mark.anyio
async def test_an_answer_that_failed_its_checks_is_thought_about_once(tmp_path):
    rt, m = runtime(tmp_path, "You have 48 investors waiting [c1].", OK)
    await say(rt, SMALL)
    assert [r["model"] for r in m.requests] == ["m-nothink", "m-think"]


@pytest.mark.anyio
async def test_no_twin_no_change(tmp_path):
    rt, m = runtime(tmp_path, OK, name="m")
    await say(rt, BIG)
    assert {r["model"] for r in m.requests} == {"m"}
