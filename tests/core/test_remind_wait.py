"""After "When should I remind you?", a NEW complete request was taken as the answer.

"set a reminder for Monday at ten a m to send the payroll" got "When should I remind you?"; the next thing said, "remind
me in two hours to take a break", then became: "Add Momentum reminder at 10am to send the payroll today at 3:26 am".
The old title with the new sentence's time. Only a bare time ("in thirty minutes", "tomorrow at nine") is an answer."""

from __future__ import annotations

import asyncio
from datetime import datetime
from pathlib import Path

import pytest
from tests.core.helpers import collect, make_runtime


def said(evs: list[object]) -> str:
    return " ".join(str(getattr(e, "text", "")) for e in evs)


def previews(rt: object) -> list[str]:
    return [str(r[0]) for r in rt.conn.execute("SELECT preview FROM actions ORDER BY rowid")]  # type: ignore[attr-defined]


def test_a_new_request_is_not_the_answer_to_when(tmp_path: Path) -> None:
    async def go() -> tuple[str, list[str]]:
        rt = make_runtime(tmp_path, None)
        first = said(await collect(rt, "remind me to stretch my back", source="voice"))
        assert "When should I remind you" in first
        await collect(rt, "remind me in two hours to take a break", source="voice")
        return first, previews(rt)

    _, got = asyncio.run(go())
    assert len(got) == 1 and "take a break" in got[0] and "stretch" not in got[0], got


@pytest.mark.parametrize("answer", ["in 30 minutes", "tomorrow at 9", "at 6 pm", "tomorrow at 9 a.m."])
def test_a_bare_time_still_answers(tmp_path: Path, answer: str) -> None:
    async def go() -> list[str]:
        rt = make_runtime(tmp_path, None)
        morning = datetime.now().astimezone().replace(hour=10, minute=0, second=0, microsecond=0)
        rt.assistant.clock = lambda: (
            morning
        )  # "at 6 pm" has passed after 18:00 and was asked again: a time-of-day failure
        await collect(rt, "remind me to stretch my back", source="voice")
        await collect(rt, answer, source="voice")
        return previews(rt)

    got = asyncio.run(go())
    assert len(got) == 1 and "stretch my back" in got[0], got


def test_a_question_is_not_the_answer_either(tmp_path: Path) -> None:
    async def go() -> list[str]:
        rt = make_runtime(tmp_path, None)
        await collect(rt, "remind me to stretch my back", source="voice")
        await collect(rt, "what time is it tomorrow at nine?", source="voice")
        return previews(rt)

    assert asyncio.run(go()) == []


@pytest.mark.parametrize(
    "said",
    [
        "put buy printer paper on my to do list",
        "put by Printer Paper on my to-do list.",
        "jot that down",
        "write it down",
    ],
)
def test_a_request_to_put_something_on_a_list_is_a_request_to_write(said: str) -> None:
    """So the claim guard holds the reply until a tool call backs it ("I've added Printer Paper to your to-do
    list" was spoken with no call and no task)."""
    from personal_assistant.agent.loop import asked_to_write

    assert asked_to_write(said)


def test_a_question_about_the_list_is_not() -> None:
    from personal_assistant.agent.loop import asked_to_write

    assert not asked_to_write("what is on my to-do list?")


def test_needs_your_approval_with_no_card_is_a_claim() -> None:
    """ "Logging a 20-minute yoga session needs your approval." was said with no tool call: no card existed."""
    from personal_assistant.agent.loop import claim_text, claims_action

    said = "Logging a 20-minute yoga session needs your approval."
    assert claims_action(claim_text(said, pending=False, write_wanted=False), False)
    assert claims_action("That needs approval from you first.", False) is False  # only the fixed wording
    # a true recap of cards that are waiting, in a turn that asked for no change, is still a recap
    recap = "The reminder still needs your approval."
    assert not claims_action(claim_text(recap, pending=True, write_wanted=False), False)
    assert claims_action(claim_text(recap, pending=False, write_wanted=False), False)


def test_the_memory_tools_own_line_is_not_a_claim() -> None:
    from personal_assistant.agent.loop import claims_action

    line = "Health details are not saved to memory. Log them in Vitalis instead (it needs your approval)."
    assert not claims_action(line, False)
