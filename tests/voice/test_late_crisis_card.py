"""The crisis second look answered after a voice turn had ended. The session is told (agent/crisis_late.py
`listen`), shows the late card at once and says it when nobody is talking: the short lead first, then the gentle check."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from personal_assistant.agent import crisis, crisis_late
from personal_assistant.contracts.events import Crisis

from .test_session import FRAME, Script, wait_for
from .test_slow_turn import QUICK, SlowAssistant, kinds, make, said

pytestmark = pytest.mark.anyio
TALK = [FRAME] * 10


async def test_a_late_card_after_a_voice_turn_is_shown_and_said_with_the_lead_first() -> None:
    a = SlowAssistant(delay=0.1)
    s, sink, events = make(a, ["what time is it"])
    ev = Crisis(card=crisis_late.late_card("IN"), late=True, not_reviewed=[1])
    took: list[bool] = []

    async def answered() -> None:
        await wait_for(lambda: QUICK in said(s, sink) and not s.busy)

    async def late() -> None:  # what the background watcher does when the verdict comes in
        took.append(await crisis_late.deliver(a, "c", "voice", ev))

    async def spoken() -> None:
        await wait_for(lambda: any("keep talking" in x for x in said(s, sink)))

    await s.run(Script([s.ptt_down, *TALK, s.ptt_up, answered, late, spoken]), sink, "c")
    assert took[0] is True
    out = said(s, sink)
    after = out[out.index(QUICK) + 1 :]
    assert after[0] == crisis_late.LATE_LEAD  # short and calm, before anything else
    assert any("Are you okay?" in x for x in after) and after[-1].endswith("Do you want me to keep talking?")
    shown = [e for e in events if not isinstance(e, dict) and e.type == "crisis"]
    assert len(shown) == 1 and shown[0].late is True and shown[0].card.title == crisis.GENTLE_TITLE
    assert kinds(events).count("crisis") == 1
    assert crisis_late._state(a)["listeners"] == []  # removed when the session ended


async def test_a_late_card_for_another_conversation_or_a_typed_turn_is_not_taken_by_the_voice_session() -> (
    None
):
    a = SlowAssistant(delay=0.1)
    s, sink, events = make(a, ["what time is it"])
    ev = Crisis(card=crisis_late.late_card("IN"), late=True)
    took: list[Any] = []

    async def answered() -> None:
        await wait_for(lambda: QUICK in said(s, sink) and not s.busy)

    async def late() -> None:
        for fn in list(crisis_late._state(a)["listeners"]):
            took.append(await fn("other", "voice", ev))
            took.append(await fn("c", "text", ev))
        await asyncio.sleep(0.05)

    await s.run(Script([s.ptt_down, *TALK, s.ptt_up, answered, late]), sink, "c")
    assert took == [False, False] and "crisis" not in kinds(events)
