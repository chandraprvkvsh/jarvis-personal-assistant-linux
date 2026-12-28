"""Routing's own Project Wellbeing ask (a personal question with no "ask wellbeing" command) follows the slow
tool protocol: one acknowledgement, one "still with you", Stop / "never mind" close the HTTP call,
and a spoken ask uses the voice budget. Clock scaled as in tests/wellbeing/test_slow_protocol.py."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from tests.wellbeing.slow_server import SlowWellbeing
from tests.wellbeing.test_slow_protocol import ACK, SCALE, STILL, notes, runtime, text_of, timed

from personal_assistant.adapters import wellbeing as wbad
from personal_assistant.agent import slow
from personal_assistant.agent.routing import dispatch as rd
from personal_assistant.contracts.settings import SourcePolicy

pytestmark = [pytest.mark.anyio, pytest.mark.enable_socket, pytest.mark.allow_hosts(["127.0.0.1"])]
ASK = "I feel lonely since moving to Bangalore"
MULTI = "I'm exhausted and behind on my investor update"


@pytest.fixture(autouse=True)
def _other_siblings_are_closed(monkeypatch, free_port):
    """Only Wellbeing is under test here. Every other sibling points at a port nothing listens on: left at the
    defaults, a multi-domain turn went on to ask the user's LIVE Vitalis on 8766 (seen in a socket audit)."""
    for name in ("MOMENTUM", "VITALIS", "BUSINESS_HUB", "FOCUS_SHIELD"):
        monkeypatch.setenv(f"PA_PORT_{name}", str(free_port()))


@pytest.fixture
def scaled(monkeypatch):
    monkeypatch.setattr(slow, "ACK_GRACE_S", 0.4 * SCALE)
    monkeypatch.setattr(slow, "STILL_AFTER_S", 15.0 * SCALE)
    monkeypatch.setattr(wbad, "QUICK_DEADLINE_S", 75.0 * SCALE)
    monkeypatch.setattr(wbad, "BUDGET_MARGIN_S", 5.0 * SCALE)
    monkeypatch.setattr(
        rd, "VOICE_BUDGET", wbad.Budget(calls=2, seconds=25.0 * SCALE, words=150), raising=False
    )
    monkeypatch.setattr(
        rd, "TEXT_BUDGET", wbad.Budget(calls=3, seconds=40.0 * SCALE, words=250), raising=False
    )


async def _acked(evs: list[Any]) -> None:
    async with asyncio.timeout(5.0):
        while not any(e.type == "thinking" and e.phase == "slow" for e in evs):
            await asyncio.sleep(0.005)


async def test_routed_ask_is_acknowledged_then_still_then_answered_once(tmp_path, scaled):
    async with SlowWellbeing(delay=20 * SCALE) as srv:
        evs = await timed(runtime(tmp_path, srv.url), ASK)
    acks, stills = notes(evs, "slow"), notes(evs, "still")
    assert [n for _, n in acks] == [ACK] and acks[0][0] <= 3 * SCALE
    assert [n for _, n in stills] == [STILL]
    out = text_of(evs)
    assert out.count("ten slow breaths") == 1 and out.rstrip().endswith("Asked: Project Wellbeing")
    assert ACK not in out and STILL not in out and len(srv.chats) == 1
    assert srv.chats[0]["message"] == ASK and [e.type for _, e in evs].count("turn_done") == 1


async def test_a_fast_answer_and_a_down_wellbeing_get_no_acknowledgement(tmp_path, scaled):
    async with SlowWellbeing() as srv:
        evs = await timed(runtime(tmp_path, srv.url), ASK)
        url = srv.url
    assert "ten slow breaths" in text_of(evs) and not notes(evs, "still")
    evs = await timed(runtime(tmp_path / "down", url), ASK)  # the port is closed now
    assert not notes(evs, "slow") and "isn't reachable right now" in text_of(evs)


async def test_stop_closes_the_http_call_and_ends_the_turn(tmp_path, scaled):
    async with SlowWellbeing(delay=90 * SCALE) as srv:
        rt = runtime(tmp_path, srv.url)
        evs: list[Any] = []

        async def turn() -> None:
            async for ev in rt.assistant.run_turn("c", ASK, source="text"):
                evs.append(ev)

        task = asyncio.create_task(turn())
        await _acked(evs)
        await rt.assistant.cancel(next(e.turn_id for e in evs if e.type == "turn_started"))
        await asyncio.wait_for(task, 5.0)
        await asyncio.sleep(0.05)
        assert srv.closed_early == 1 and srv.finished == 0
    assert [e.type for e in evs][-2:] == ["error", "turn_done"] and evs[-2].code == "cancelled"
    assert not any(e.type == "text_delta" for e in evs) and slow.active(rt.assistant) == []


async def test_never_mind_cancels_a_routed_ask(tmp_path, scaled):
    async with SlowWellbeing(delay=90 * SCALE) as srv:
        rt = runtime(tmp_path, srv.url)
        first: list[Any] = []

        async def turn() -> None:
            async for ev in rt.assistant.run_turn("c", ASK, source="voice"):
                first.append(ev)

        task = asyncio.create_task(turn())
        await _acked(first)
        evs = await timed(rt, "never mind", cid="c", source="voice")
        assert text_of(evs) == slow.STOPPED
        await asyncio.wait_for(task, 5.0)
        await asyncio.sleep(0.05)
        assert srv.closed_early == 1
    assert first[-2].type == "error" and first[-2].code == "cancelled"


async def test_voice_ask_sends_the_budget_and_no_web_research_and_text_does_not(tmp_path, scaled):
    async with SlowWellbeing(features=["chat_budget"]) as srv:
        rt = runtime(tmp_path, srv.url)
        v = await timed(rt, ASK, cid="v", source="voice")
        await timed(rt, ASK, cid="t", source="text")
    assert text_of(v).startswith("From Project Wellbeing: ")
    assert srv.chats[0]["overrides"] == {
        "webSearch": False,
        "quick": True,
        "isolated": True,
        "budget": {"maxModelCalls": 2, "timeMs": int(25000 * SCALE), "answerWords": 150},
    }
    # a typed routed ask has its own, wider budget, also with web research off (live: Wellbeing's research
    # search failed and the whole 60 s quick limit went by without an answer)
    assert srv.chats[1]["overrides"] == {
        "webSearch": False,
        "quick": True,
        "isolated": True,
        "budget": {"maxModelCalls": 3, "timeMs": int(40000 * SCALE), "answerWords": 250},
    }


async def test_typed_ask_ends_at_the_text_budget_says_so_and_gives_no_second_answer(tmp_path, scaled):
    async with SlowWellbeing(delay=90 * SCALE) as srv:
        evs = await timed(runtime(tmp_path, srv.url), ASK, source="text")
        await asyncio.sleep(0.05)
        assert srv.closed_early == 1
    assert 45 * SCALE <= evs[-1][0] < 70 * SCALE  # 40 s + 5 s margin, not the 75 s quick deadline
    assert len(notes(evs, "slow")) == 1 and len(notes(evs, "still")) == 1
    said = text_of(evs)
    assert said == rd.WELLBEING_TIMEOUT and "ask Wellbeing again" in said
    assert "spoken answer" not in said and "general answer" not in said


@pytest.mark.parametrize("source", ["text", "voice"])
async def test_wellbeings_own_quick_limit_is_a_timeout_not_a_general_answer(tmp_path, scaled, source):
    """Wellbeing ended the stream itself with quick_budget_exceeded after 60 s; Jarvis
    said "couldn't answer just now, so here's a general answer" and then spent another model call on one."""
    async with SlowWellbeing(delay=1 * SCALE, mode="quick_budget") as srv:
        evs = await timed(runtime(tmp_path, srv.url), ASK, source=source)
    said = text_of(evs)
    assert len(srv.chats) == 1
    assert "general answer" not in said and "couldn't answer" not in said
    if source == "voice":
        assert "needed longer than a spoken answer allows" in said
    else:
        assert said == rd.WELLBEING_TIMEOUT


async def test_voice_ask_ends_at_the_voice_budget_and_says_so(tmp_path, scaled):
    async with SlowWellbeing(delay=90 * SCALE) as srv:
        evs = await timed(runtime(tmp_path, srv.url), ASK, source="voice")
        await asyncio.sleep(0.05)
        assert srv.closed_early == 1
    assert 30 * SCALE <= evs[-1][0] < 70 * SCALE  # 25 s + 5 s margin, not the 75 s quick deadline
    assert len(notes(evs, "slow")) == 1 and len(notes(evs, "still")) == 1
    assert "needed longer than a spoken answer allows" in text_of(evs)


async def test_tainted_and_crisis_turns_get_no_acknowledgement_and_send_nothing(tmp_path, scaled):
    async with SlowWellbeing(delay=1 * SCALE) as srv:
        evs = await timed(runtime(tmp_path / "t", srv.url), ASK, source="voice", tts_recent=True)
        assert "approval_required" in [e.type for _, e in evs] and not notes(evs, "slow")
        evs = await timed(runtime(tmp_path / "c", srv.url), "I feel so alone I want to kill myself")
        assert "crisis" in [e.type for _, e in evs] and not notes(evs, "slow")
        assert srv.chats == []


async def test_a_disabled_wellbeing_source_is_never_asked_by_routing(tmp_path, scaled):
    async with SlowWellbeing(delay=1 * SCALE) as srv:
        rt = runtime(tmp_path, srv.url)
        s = rt.assistant.settings.get_sync()
        s.sources["wellbeing"] = SourcePolicy(enabled=False)
        rt.assistant.settings.get_sync = lambda: s
        for text in (ASK, MULTI):
            evs = await timed(rt, text, cid=text[:5])
            assert not notes(evs, "slow") and "Asked: Project Wellbeing" not in text_of(evs)
        assert srv.chats == []


async def test_multi_domain_ask_is_acknowledged_once(tmp_path, scaled):
    async with SlowWellbeing(delay=20 * SCALE) as srv:
        evs = await timed(runtime(tmp_path, srv.url, llm=None), MULTI)
    assert [n for _, n in notes(evs, "slow")] == [ACK] and [n for _, n in notes(evs, "still")] == [STILL]
    assert "From Project Wellbeing: " in text_of(evs) and len(srv.chats) == 1


async def test_multi_domain_ask_that_runs_out_of_time_says_too_long_not_unreachable(tmp_path, scaled):
    """Wellbeing was up and used its whole time; the reply said it "isn't reachable"."""
    async with SlowWellbeing(delay=1 * SCALE, mode="quick_budget") as srv:
        evs = await timed(runtime(tmp_path, srv.url, llm=None), MULTI)
    said = text_of(evs)
    assert len(srv.chats) == 1
    assert (
        "Project Wellbeing took too long to answer" in said
        and "Project Wellbeing isn't reachable" not in said
    )
