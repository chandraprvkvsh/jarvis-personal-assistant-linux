"""Item 7: "status of my services" / "is everything running" / "kya sab chal raha hai" are answered from
console.status with one spoken sentence."""

from __future__ import annotations

import asyncio
from typing import Any
from uuid import uuid4

import anyio
import numpy as np
import pytest

from personal_assistant.contracts.events import TextDelta, ToolResultEvent, ToolStarted, TurnStarted
from personal_assistant.contracts.fakes import FakeAssistantService, FakeAudioSink, FakeSTT, FakeTTS, FakeVAD
from personal_assistant.contracts.settings import VoiceSettings
from personal_assistant.contracts.tools import ActionRecord, RiskTier
from personal_assistant.voice.session import VoiceSessionImpl
from personal_assistant.voice.speak.service_status import CANONICAL, canonical_status_request, spoken_status

pytestmark = pytest.mark.anyio


@pytest.mark.parametrize(
    "said",
    [
        "Status of my services?",
        "What's the status of all my services",
        "Is everything running?",
        "are all my services up",
        "Kya sab chal raha hai?",
        "sab theek hai kya",
        "hey, is everything ok",
    ],
)
async def test_spoken_status_requests_are_recognised(said: str) -> None:
    assert canonical_status_request(said) == CANONICAL


@pytest.mark.parametrize(
    "said",
    [
        "is the planner running",
        "start everything",
        "what is the status of my order",
        "don't stop the services",
    ],
)
async def test_other_requests_are_not_rewritten(said: str) -> None:
    assert canonical_status_request(said) is None


async def test_router_answers_the_canonical_phrase_without_the_model() -> None:
    from personal_assistant.agent import router

    m = router.route(CANONICAL)
    assert m is not None and m.tool == "console.status" and m.args == {"service": "all"}


async def test_one_sentence_summaries() -> None:
    assert spoken_status("planner running; vitalis running") == "All 2 services are running."
    assert spoken_status("planner stopped; vitalis stopped") == "None of your 2 services are running."
    assert (
        spoken_status("planner running; vitalis stopped; voicelog stopped; work unhealthy")
        == "1 of 4 services are running; vitalis and voicelog are stopped and the work app is unhealthy."
    )
    assert spoken_status("searxng running") == "Search is running."
    assert spoken_status("Console: no such service") is None


async def test_session_speaks_one_sentence_for_a_status_turn() -> None:
    seen: list[str] = []
    summary = "planner running; vitalis stopped; work running"

    def script(tid: Any, text: str) -> list[Any]:
        seen.append(text)
        rec = ActionRecord(
            id=uuid4(), turn_id=tid, tool="console.status", args={"service": "all"}, preview="x",
            tier=RiskTier.READ, status="succeeded", created_utc=0,
        )  # fmt: skip
        return [
            TurnStarted(turn_id=tid),
            ToolStarted(action=rec),
            ToolResultEvent(action_id=rec.id, ok=True, summary=summary),
            TextDelta(turn_id=tid, text=summary),
        ]

    tts = FakeTTS()
    s = VoiceSessionImpl(
        vad=FakeVAD(),
        stt=FakeSTT(["hey petra, is everything running?"]),
        tts=tts,
        assistant=FakeAssistantService(script),
        settings=VoiceSettings(mode="handsfree", wake_phrase="hey petra"),
    )
    s._sink = FakeAudioSink()
    s._limiter_stt = anyio.CapacityLimiter(1)
    s._limiter_tts = anyio.CapacityLimiter(1)
    await s._turn(np.zeros(16000, dtype=np.float32))
    await asyncio.sleep(0)
    assert seen == [CANONICAL]
    spoken = [x for x in tts.sentences if "service" in x or "running" in x]
    assert spoken == [
        "two of three services are running; vitalis is stopped."
    ]  # digits normalised for speech
