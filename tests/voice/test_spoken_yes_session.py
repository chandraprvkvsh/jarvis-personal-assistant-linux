"""the spoken yes through a real voice session (fakes for speech, a real approval manager, no microphone)."""

from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

import pytest
from tests.core.test_spoken_yes_mode import drop, use_drops
from tests.voice.test_approval_session import FRAME, Script, build

from personal_assistant.contracts.events import ApprovalRequired, TurnDone, TurnStarted
from personal_assistant.contracts.fakes import FakeAudioSink

pytestmark = pytest.mark.anyio
CAPS = {"native": True, "half_duplex": True}


async def talk(s: Any, mgr: Any, turns: int, gap: float = 1.3) -> None:
    """`turns` presses of the talk key; after each, whatever was said is reported as played."""
    sink = FakeAudioSink()
    done = 0

    async def played() -> None:
        nonlocal done
        for _ in range(300):
            if len([c for c in sink.calls if c[0] == "play"]) > done:
                break
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.3)
        plays = [c for c in sink.calls if c[0] == "play"]
        done = len(plays)
        for c in plays:
            mgr.acked(int(str(c[1])), s.approval.key)
        await asyncio.sleep(gap)

    steps: list[Any] = []
    for _ in range(turns):
        steps += [s.ptt_down, *[FRAME] * 10, s.ptt_up, played]
    await s.run(Script(steps), sink, "c1")


async def test_two_yes_for_what_cannot_be_undone(tmp_path):
    h, mgr, rec, assistant, s = build(tmp_path, lambda: "Yes.", CAPS)
    mgr.update_config({"mode": "yes"})
    await talk(s, mgr, 2)
    assert h.mom.done == [] and h.status(rec) == "proposed"
    h, mgr, rec, assistant, s = build(tmp_path / "b", lambda: "Yes, Jarvis.", CAPS)
    mgr.update_config({"mode": "yes"})
    await talk(s, mgr, 3)
    assert h.mom.done == [7] and assistant.calls == ["mark task seven done"]  # the model saw neither yes


async def test_one_yes_for_a_bulk_delete(tmp_path):
    h, mgr, _rec, assistant, s = build(tmp_path, lambda: "yes", CAPS)
    await h.rt.services.approvals.reject(_rec.id)
    use_drops(h)
    assistant.rec = drop(h, 5)
    mgr.update_config({"mode": "yes"})
    await talk(s, mgr, 2)
    assert h.gone == [1, 2, 3, 4, 5] and h.status(assistant.rec) == "succeeded"


async def test_a_late_yes_is_asked_again_and_the_next_one_counts(tmp_path):
    h, mgr, _rec, assistant, s = build(tmp_path, lambda: "yes", CAPS)
    await h.rt.services.approvals.reject(_rec.id)
    use_drops(h)
    card = drop(h, 2, turn=uuid4())  # made some minutes ago, no question open
    mgr.update_config({"mode": "yes"})

    async def run_turn(cid, text, *, source):
        assistant.calls.append(text)
        turn = uuid4()
        yield TurnStarted(turn_id=turn)
        yield ApprovalRequired(action=card)
        yield TurnDone(turn_id=turn, message_id=1)

    assistant.run_turn = run_turn
    s.stt.first = "yes"
    await talk(s, mgr, 1)
    assert h.gone == [] and h.status(card) == "proposed" and mgr.active is not None
    s.stt.n = 1
    await talk(s, mgr, 1)
    assert h.gone == [1, 2] and assistant.calls == ["yes"]
