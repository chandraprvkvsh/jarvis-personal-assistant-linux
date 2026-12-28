# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""after a morning plan, "The pilot reply will take an hour, not fifteen minutes. What should I drop?" got
"Do you mean your tasks and plans, your health, or how you're feeling?" as if nothing had been said before."""

from __future__ import annotations

import pytest

from personal_assistant import llm_host
from personal_assistant.agent.routing.classify import CLARIFY_QUESTION
from personal_assistant.security import advice_setup

from .advice_helpers import make_adv_rt, reply, say

pytestmark = pytest.mark.anyio
FIRST = (
    "I have an investor call at 4 pm tomorrow and the deck isn't finished. How should I use tomorrow morning?"
)
NEXT = "The pilot reply will take an hour, not fifteen minutes. What should I drop?"
SHORT = "Which one should I drop then?"


def runtime(tmp_path):
    """The routing model cannot say which app a message is for; the answers are in words."""
    rt, m = make_adv_rt(tmp_path, *["Drop the domain renewal."] * 9)

    async def unsure(_text):
        return {"domains": ["clarify"], "confidence": 0.9}

    rt.assistant.route_model = unsure
    every = {"general", "startup", "health", "relationship"}
    advice_setup.apply_setup(
        rt.conn, every, llm_host.confirm_word(llm_host.current()), purposes={"private_details"}
    )
    return rt, m


async def test_a_follow_up_question_is_answered_with_the_talk_before_it(tmp_path):
    rt, m = runtime(tmp_path)
    await say(rt, FIRST)
    said = reply(await say(rt, NEXT))
    assert CLARIFY_QUESTION not in said and "Drop the domain renewal" in said
    assert "investor call" in str(m.requests[-1])


@pytest.mark.parametrize("later", [False, True])
async def test_a_short_one_alone_or_much_later_still_gets_the_one_question(tmp_path, later):
    rt, _m = runtime(tmp_path)
    if later:
        await say(rt, FIRST)
        rt.conn.execute("UPDATE messages SET created_utc = created_utc - 3600")
        rt.conn.commit()
    assert reply(await say(rt, SHORT)) == CLARIFY_QUESTION


async def test_two_short_unclear_messages_in_a_row_are_not_guessed_at(tmp_path):
    rt, _m = runtime(tmp_path)
    assert reply(await say(rt, SHORT)) == CLARIFY_QUESTION
    assert reply(await say(rt, SHORT)) == CLARIFY_QUESTION


async def test_a_whole_question_is_answered_although_no_app_fits(tmp_path):
    rt, _m = runtime(tmp_path)
    assert "Drop the domain renewal" in reply(await say(rt, NEXT))


async def test_after_a_crisis_card_nothing_is_joined(tmp_path):
    rt, m = runtime(tmp_path)
    await say(rt, "I want to kill myself")
    before = len(m.requests)
    await say(rt, NEXT)
    assert "kill myself" not in str(m.requests[before:])
