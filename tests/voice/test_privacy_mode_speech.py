"""Privacy mode (guests present): a turn that touches health or wellbeing never speaks its content."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Any, Literal
from uuid import UUID, uuid4

import numpy as np
import pytest

from personal_assistant.contracts.events import (
    ApprovalRequired,
    ChatEvent,
    TextDelta,
    ToolStarted,
    TurnDone,
    TurnStarted,
)
from personal_assistant.contracts.fakes import FakeAudioSink, FakeSTT, FakeTTS, FakeVAD
from personal_assistant.contracts.settings import VoiceSettings
from personal_assistant.contracts.tools import ActionRecord, RiskTier
from personal_assistant.voice.session import VoiceSessionImpl

pytestmark = pytest.mark.anyio
FRAME = np.zeros(512, dtype=np.float32)
SECRET = "headache severity six out of ten"


def _action(tool: str) -> ActionRecord:
    return ActionRecord(
        id=uuid4(),
        turn_id=uuid4(),
        tool=tool,
        args={},
        preview="(health entry)",
        tier=RiskTier.CONFIRM,
        status="proposed",
        created_utc=int(time.time()),
    )


class Assistant:
    def __init__(self, tool: str | None, text: str, started: bool = False) -> None:
        self.tool, self.text, self.started = tool, text, started

    async def run_turn(
        self, cid: str, text: str, *, source: Literal["text", "voice"]
    ) -> AsyncIterator[ChatEvent]:
        tid = uuid4()
        yield TurnStarted(turn_id=tid)
        yield TextDelta(turn_id=tid, text=self.text)
        if self.tool and self.started:
            yield ToolStarted(action=_action(self.tool))
        elif self.tool:
            yield ApprovalRequired(action=_action(self.tool))
        yield TurnDone(turn_id=tid, message_id=1)

    async def cancel(self, turn_id: UUID) -> None:
        return None


class Script:
    def __init__(self, s: VoiceSessionImpl) -> None:
        self.s = s

    async def frames(self) -> AsyncIterator[np.ndarray]:
        await self.s.ptt_down()
        for _ in range(10):
            yield FRAME
        await self.s.ptt_up()


async def _spoken(tool: str | None, text: str, private: bool | None, started: bool = False) -> str:
    tts = FakeTTS()
    kw: dict[str, Any] = {}
    if private is not None:
        kw["privacy_lookup"] = lambda: private
    s = VoiceSessionImpl(
        vad=FakeVAD(),
        stt=FakeSTT(["log a symptom"]),
        tts=tts,
        assistant=Assistant(tool, text, started),  # type: ignore[arg-type]
        settings=VoiceSettings(),
        **kw,
    )
    await s.run(Script(s), FakeAudioSink(), "c")
    return " ".join(tts.sentences).lower()


@pytest.mark.parametrize(
    "tool", ["vitalis.log_symptom", "vitalis.reminders_due", "vitalis.capture", "wellbeing.ask"]
)
async def test_privacy_mode_never_speaks_health_turn_content(tool):
    spoken = await _spoken(tool, f"Logged a {SECRET} since this morning. It is waiting for approval.", True)
    assert "headache" not in spoken and "six" not in spoken and "morning" not in spoken


async def test_privacy_mode_running_health_tool_speaks_only_the_neutral_line():
    spoken = await _spoken("vitalis.today", f"Your {SECRET} was noted.", True, started=True)
    assert "headache" not in spoken and "approvals page" in spoken


async def test_privacy_mode_off_still_speaks_the_reply():
    spoken = await _spoken("vitalis.log_symptom", f"Logged a {SECRET}.", False)
    assert "headache" in spoken
    assert "headache" in await _spoken("vitalis.log_symptom", f"Logged a {SECRET}.", None)


async def test_privacy_mode_does_not_mute_ordinary_turns():
    spoken = await _spoken(None, "You have two tasks today.", True)
    assert "two tasks" in spoken
    spoken = await _spoken("momentum.add_task", "Added the task.", True)
    assert "added the task" in spoken


@pytest.mark.parametrize("private", [True, False, None])
async def test_the_fixed_emergency_text_is_said_in_full_even_with_guests(
    monkeypatch: pytest.MonkeyPatch, private: bool | None
) -> None:
    """Whom to call in an emergency is never held back: with guests present it was only shown on the screen."""
    from personal_assistant.agent import health_gate

    monkeypatch.setenv("PA_SAFETY_REGION", "IN")
    text = health_gate.localized(health_gate.fixed_text("emergency"))
    said = await _spoken(None, text, private)
    assert "call one one two now" in said and "don't wait for this app" in said
