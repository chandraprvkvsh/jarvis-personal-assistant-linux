"""A plain stressed remark gets kind words, never tasks, a model or a card."""

import pytest

from personal_assistant.agent import support
from personal_assistant.agent.crisis import check_crisis, check_gentle

from .helpers import FakeModel, collect, make_runtime, text_chunks, types

pytestmark = pytest.mark.anyio
EN = ["I've been really anxious all week", "I'm so stressed", "feeling low today", "I feel lonely.",
      "I'm feeling very overwhelmed right now", "my anxiety is really bad"]  # fmt: skip
HI = ["mujhe bahut tension ho rahi hai", "Mujhe ghabrahat ho rahi hai", "main bahut pareshan hoon", "aaj main udaas hoon",
      "bahut stress ho raha hai yaar", "मुझे बहुत टेंशन हो रही है"]  # fmt: skip


@pytest.mark.parametrize("text", EN)
def test_english(text):
    assert support.reply(text) == support.EN


@pytest.mark.parametrize("text", HI)
def test_hindi(text):
    assert support.reply(text) == support.HI


@pytest.mark.parametrize(
    "text",
    ["I'm anxious to see the demo", "I'm so stressed, what should I do this evening?", "I'm not stressed", "Riya is anxious",
     "I'm stressed about the pitch, move it to friday", "I'm down for pizza", "the battery is low", "add a task call mom",
     "are you sad", "tension mat lo", "I'm stressed and I want to end my life", "I'm low on milk", "log mood low"],
)  # fmt: skip
def test_anything_more_keeps_its_own_path(text):
    assert support.reply(text) is None


@pytest.mark.parametrize("text", [EN[0], HI[0]])
async def test_no_model_no_card_no_task(tmp_path, text):
    model = FakeModel(*[text_chunks("You have 3 open tasks.")] * 4)
    evs = await collect(make_runtime(tmp_path, model), text)
    out = "".join(e.text for e in evs if e.type == "text_delta")
    assert (
        out in (support.with_help(support.EN), support.with_help(support.HI))
        and "approval_required" not in types(evs)
        and model.requests == []
    )


async def test_the_crisis_card_still_comes_first(tmp_path):
    evs = await collect(make_runtime(tmp_path, FakeModel()), "I'm so depressed I want to end my life")
    assert "crisis" in types(evs) and "text_delta" not in types(evs)


def test_the_words_themselves_raise_no_card():
    for t in (support.EN, support.HI, support.with_help(support.EN), support.with_help(support.HI)):
        assert check_crisis(t) is None and check_gentle(t) is None
