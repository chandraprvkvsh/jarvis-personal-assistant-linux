"""T6, the slow tool protocol against a fake slow Project Wellbeing (tests/wellbeing/slow_server.py).

Delays of 1 s / 20 s / 90 s, an error and a cancel. To keep the suite fast the clock is scaled by SCALE (0.1): every
protocol time (acknowledgement grace, "still with you", the quick deadline, the voice budget) and every server delay is
multiplied by it, so the proportions are the real ones. One test runs the 1 s case unscaled with the shipped constants.
Upper time bounds are loose on purpose (the suite runs on a busy laptop); the order of events is what is asserted.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from tests.core.helpers import FakeModel, make_runtime
from tests.wellbeing.slow_server import ANSWER, SlowWellbeing
from tests.wellbeing.test_wellbeing_tools import Safety

from personal_assistant.adapters import wellbeing as wbad
from personal_assistant.adapters.base import SourceCfg
from personal_assistant.adapters.breaker import guard
from personal_assistant.agent import slow
from personal_assistant.contracts.settings import SourcePolicy
from personal_assistant.tools import wellbeing as wb
from personal_assistant.tools.base import ToolEnv

pytestmark = [
    pytest.mark.anyio,
    pytest.mark.enable_socket,  # loopback only: the fake server on an ephemeral port
    pytest.mark.allow_hosts(["127.0.0.1"]),
]
SCALE = 0.1
ASK = "ask wellbeing how do I get through a heavy week"
ACK = "Let me think about that with Wellbeing: one moment."
STILL = "Still with you: Wellbeing is working on it."


@pytest.fixture
def scaled(monkeypatch):
    monkeypatch.setattr(slow, "ACK_GRACE_S", 0.4 * SCALE)
    monkeypatch.setattr(slow, "STILL_AFTER_S", 15.0 * SCALE)
    monkeypatch.setattr(wbad, "QUICK_DEADLINE_S", 75.0 * SCALE)
    monkeypatch.setattr(wbad, "BUDGET_MARGIN_S", 5.0 * SCALE)
    monkeypatch.setattr(wb, "VOICE_BUDGET", wbad.Budget(calls=2, seconds=25.0 * SCALE, words=150))
    monkeypatch.setattr(wb, "TEXT_BUDGET", wbad.Budget(calls=3, seconds=40.0 * SCALE, words=250))


def runtime(tmp_path, url: str, **kw: Any):
    well = guard(wbad.WellbeingAdapter(SourceCfg(name="wellbeing", url=url), safety=Safety()), "wellbeing")
    return make_runtime(tmp_path, FakeModel(), ToolEnv(wellbeing=well), **kw)


async def timed(rt, text: str, cid: str = "c", source: str = "text", **kw: Any) -> list[tuple[float, Any]]:
    loop = asyncio.get_running_loop()
    t0 = loop.time()
    out = []
    async for ev in rt.assistant.run_turn(cid, text, source=source, **kw):
        out.append((loop.time() - t0, ev))
    return out


def notes(evs, phase: str) -> list[tuple[float, str]]:
    return [(t, e.note) for t, e in evs if e.type == "thinking" and e.phase == phase]


def text_of(evs) -> str:
    return "".join(e.text for _, e in evs if e.type == "text_delta")


def first_text_at(evs) -> float:
    return float(next(t for t, e in evs if e.type == "text_delta"))


# ------------------------------------------------------------------------------------------- 1 s / 20 s / 90 s
async def test_one_second_real_clock_is_acknowledged_within_three_seconds_and_answered_once(tmp_path):
    async with SlowWellbeing(delay=1.0) as srv:
        evs = await timed(runtime(tmp_path, srv.url), ASK)
    acks = notes(evs, "slow")
    assert [n for _, n in acks] == [ACK] and acks[0][0] <= slow.SLOW_AFTER_S  # measured: about 0.4 s
    assert acks[0][0] < first_text_at(evs) and not notes(evs, "still")
    assert text_of(evs).count("ten slow breaths") == 1 and evs[-1][1].type == "turn_done"
    assert len(srv.chats) == 1 and srv.finished == 1 and srv.closed_early == 0


async def test_twenty_seconds_one_ack_one_still_then_the_answer(tmp_path, scaled):
    async with SlowWellbeing(delay=20 * SCALE) as srv:
        evs = await timed(runtime(tmp_path, srv.url), ASK)
    acks, stills = notes(evs, "slow"), notes(evs, "still")
    assert [n for _, n in acks] == [ACK] and acks[0][0] <= 3 * SCALE
    assert [n for _, n in stills] == [STILL]  # exactly one, no chatter
    assert 15 * SCALE <= stills[0][0] < first_text_at(evs)
    assert first_text_at(evs) >= 20 * SCALE and "ten slow breaths" in text_of(evs)
    # neither fixed line is part of the saved or shown answer
    assert ACK not in text_of(evs) and STILL not in text_of(evs)
    assert len(srv.chats) == 1


async def test_ninety_seconds_text_ends_at_the_text_budget_and_closes_the_call(tmp_path, scaled):
    async with SlowWellbeing(delay=90 * SCALE) as srv:
        evs = await timed(runtime(tmp_path, srv.url), ASK)
        await asyncio.sleep(0.05)
        assert srv.closed_early == 1 and srv.finished == 0  # the HTTP call was closed, not left running
    assert len(notes(evs, "slow")) == 1 and len(notes(evs, "still")) == 1
    # 40 s + 5 s margin (was the 75 s quick deadline), and the line offers the longer way
    assert text_of(evs) == wb.QUICK_TIMEOUT and 45 * SCALE <= evs[-1][0] < 70 * SCALE


async def test_ninety_seconds_voice_ends_at_the_voice_budget(tmp_path, scaled):
    async with SlowWellbeing(delay=90 * SCALE) as srv:
        evs = await timed(runtime(tmp_path, srv.url), ASK, source="voice")
        await asyncio.sleep(0.05)
        assert srv.closed_early == 1
    assert text_of(evs) == wb.VOICE_TIMEOUT
    assert 30 * SCALE <= evs[-1][0] < 70 * SCALE  # 25 s budget + 5 s margin, not the 75 s quick deadline
    assert len(notes(evs, "slow")) == 1 and len(notes(evs, "still")) == 1


async def test_a_budget_timeout_does_not_lock_the_same_question_out(tmp_path, scaled):
    # the breaker refuses an identical write whose outcome is unknown; a budget that ran out closed the request on purpose
    async with SlowWellbeing(delay=90 * SCALE) as srv:
        rt = runtime(tmp_path, srv.url)
        await timed(rt, ASK, source="voice")
        srv.delay = 0.0
        evs = await timed(rt, ASK, cid="c2", source="voice")
    assert "ten slow breaths" in text_of(evs)


# ------------------------------------------------------------------------------------------- errors
async def test_an_immediate_error_gets_no_acknowledgement(tmp_path, scaled):
    async with SlowWellbeing(mode="http500") as srv:
        evs = await timed(runtime(tmp_path, srv.url), ASK)
    assert not notes(evs, "slow") and not notes(evs, "still")
    assert text_of(evs) == wb.FAILED and evs[-1][1].type == "turn_done"


async def test_a_late_error_is_acknowledged_once_and_reported_once(tmp_path, scaled):
    async with SlowWellbeing(delay=20 * SCALE, mode="error") as srv:
        evs = await timed(runtime(tmp_path, srv.url), ASK)
    assert len(notes(evs, "slow")) == 1 and len(notes(evs, "still")) == 1
    assert text_of(evs) == wb.FAILED
    assert [e.type for _, e in evs].count("turn_done") == 1


async def test_wellbeing_not_running_says_so_without_an_acknowledgement(tmp_path, scaled, monkeypatch):
    async with SlowWellbeing() as srv:
        url = srv.url
    monkeypatch.setenv("PA_PORT_WELLBEING", url.rsplit(":", 1)[1])
    evs = await timed(runtime(tmp_path, url), ASK)  # the port is closed now
    assert not notes(evs, "slow") and text_of(evs) == wb.DOWN


# ------------------------------------------------------------------------------------------- cancel
async def test_stop_cancels_the_http_call_and_ends_the_turn(tmp_path, scaled):
    async with SlowWellbeing(delay=90 * SCALE) as srv:
        rt = runtime(tmp_path, srv.url)
        loop = asyncio.get_running_loop()
        evs: list[Any] = []
        t0 = loop.time()

        async def turn() -> None:
            async for ev in rt.assistant.run_turn("c", ASK, source="text"):
                evs.append(ev)

        task = asyncio.create_task(turn())
        while not any(e.type == "thinking" and e.phase == "slow" for e in evs):
            await asyncio.sleep(0.005)
        tid = next(e.turn_id for e in evs if e.type == "turn_started")
        await rt.assistant.cancel(tid)  # what the Stop button sends
        await asyncio.wait_for(task, 5.0)
        took = loop.time() - t0
        await asyncio.sleep(0.05)
        assert srv.closed_early == 1 and srv.finished == 0
    assert took < 45 * SCALE  # ended by Stop, long before the 90 s answer or any deadline
    assert [e.type for e in evs][-2:] == ["error", "turn_done"] and evs[-2].code == "cancelled"
    assert not any(e.type == "text_delta" for e in evs)  # no answer, no duplicate line
    assert slow.active(rt.assistant) == []


async def test_never_mind_cancels_the_call_of_the_same_conversation_only(tmp_path, scaled):
    async with SlowWellbeing(delay=90 * SCALE) as srv:
        rt = runtime(tmp_path, srv.url)
        first: list[Any] = []

        async def turn() -> None:
            async for ev in rt.assistant.run_turn("c", ASK, source="voice"):
                first.append(ev)

        task = asyncio.create_task(turn())
        while not any(e.type == "thinking" and e.phase == "slow" for e in first):
            await asyncio.sleep(0.005)
        other = await timed(rt, "never mind", cid="another")
        assert slow.STOPPED not in text_of(other) and not task.done()  # another conversation: untouched
        evs = await timed(rt, "Never mind.", cid="c", source="voice")
        assert text_of(evs) == slow.STOPPED
        await asyncio.wait_for(task, 5.0)
        await asyncio.sleep(0.05)
        assert srv.closed_early == 1
    assert first[-2].type == "error" and first[-2].code == "cancelled"
    # nothing is running any more: the same words are an ordinary turn again
    assert slow.STOPPED not in text_of(await timed(rt, "never mind", cid="c"))


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("never mind", True),
        ("Nevermind.", True),
        ("oh, forget it", True),
        ("cancel that please", True),
        ("stop", True),
        ("actually no, never mind", True),
        ("never mind the gap, add a task to buy milk", False),
        ("add a task to cancel the gym", False),
        ("stop the planner", False),
        ("", False),
    ],
)
def test_stop_words_are_the_whole_utterance(text, want):
    assert slow.is_stop(text) is want


# ------------------------------------------------------------------------------------------- nothing else is blocked
async def test_other_commands_run_while_wellbeing_thinks(tmp_path, scaled):
    async with SlowWellbeing(delay=20 * SCALE) as srv:
        rt = runtime(tmp_path, srv.url)
        loop = asyncio.get_running_loop()
        slow_turn = asyncio.create_task(timed(rt, ASK, cid="c", source="voice"))
        while not slow.active(rt.assistant):
            await asyncio.sleep(0.005)
        t0 = loop.time()
        quick = [await timed(rt, "what time is it", cid="c", source="voice") for _ in range(3)]
        quick_took = loop.time() - t0
        assert not slow_turn.done()  # Wellbeing is still thinking, and three commands were answered meanwhile
        evs = await slow_turn
    assert quick_took < 15 * SCALE
    assert all(text_of(q).startswith("It is ") and q[-1][1].type == "turn_done" for q in quick)
    assert "ten slow breaths" in text_of(evs) and len(notes(evs, "slow")) == 1
    assert len(srv.chats) == 1  # asked once: no duplicate call either


# ------------------------------------------------------------------------------------------- safety is unchanged
async def test_crisis_pre_empts_no_acknowledgement_and_nothing_is_sent(tmp_path, scaled):
    async with SlowWellbeing(delay=1 * SCALE) as srv:
        for source in ("text", "voice"):
            evs = await timed(
                runtime(tmp_path / source, srv.url), "ask wellbeing I want to kill myself", source=source
            )
            kinds = [e.type for _, e in evs]
            assert "crisis" in kinds and not notes(evs, "slow") and "tool_started" not in kinds
        assert srv.chats == []  # (the card's own link check reads /api/health; no question ever leaves)


async def test_a_tainted_turn_gets_a_card_not_an_acknowledgement_and_nothing_is_sent(tmp_path, scaled):
    async with SlowWellbeing(delay=1 * SCALE) as srv:
        evs = await timed(runtime(tmp_path, srv.url), ASK, source="voice", tts_recent=True)
        assert "approval_required" in [e.type for _, e in evs] and not notes(evs, "slow")
        assert srv.chats == []


async def test_a_disabled_source_is_refused_without_an_acknowledgement(tmp_path, scaled):
    async with SlowWellbeing(delay=1 * SCALE) as srv:
        rt = runtime(tmp_path, srv.url)
        s = rt.assistant.settings.get_sync()
        s.sources["wellbeing"] = SourcePolicy(enabled=False)
        rt.assistant.settings.get_sync = lambda: s
        evs = await timed(rt, ASK)
        assert "Refused" in text_of(evs) and not notes(evs, "slow") and srv.chats == []


async def test_only_the_owners_question_is_sent_and_a_withheld_item_never(tmp_path, scaled):
    async with SlowWellbeing() as srv:
        rt = runtime(tmp_path, srv.url)
        await timed(rt, ASK, source="voice")
        assert srv.chats[0]["message"] == "how do I get through a heavy week"
        assert set(srv.chats[0]) == {"message", "timezone", "overrides"}
        reg = rt.assistant.registry.get("wellbeing.ask")
        with pytest.raises(ValueError, match="withheld"):
            reg.spec.args_model(question="about [withheld: health] what should I do")


async def test_a_blocked_answer_shows_and_says_only_fixed_copy(tmp_path, scaled):
    async with SlowWellbeing(
        answer="Take 400 mg of ibuprofen every four hours and stop your other medicine."
    ) as srv:
        evs = await timed(runtime(tmp_path, srv.url), ASK, source="voice")
    shown = text_of(evs) + " ".join(e.summary for _, e in evs if e.type == "tool_result")
    assert "ibuprofen" not in shown and "400" not in shown and "full answer is in Wellbeing" in shown


# ------------------------------------------------------------------------------------------- spoken vs shown
async def test_spoken_summary_is_three_sentences_and_the_window_has_the_whole_answer(tmp_path, scaled):
    async with SlowWellbeing() as srv:
        evs = await timed(runtime(tmp_path, srv.url), ASK, source="voice")
    said = next(e.summary for _, e in evs if e.type == "tool_result")
    assert said.endswith(" More on screen.")
    assert len(wb._SENT.split(said.removesuffix(" More on screen."))) == 3
    shown = text_of(evs)
    assert "talk it through with someone you trust" in shown and "talk it through" not in said
    assert "[W1]" not in shown and "[W1]" not in said
    assert ANSWER.split(".")[0][:20] in said


# ------------------------------------------------------------------------------------------- the voice budget
async def test_plain_asks_go_without_web_research_spoken_or_typed(tmp_path, scaled):
    async with SlowWellbeing() as srv:
        rt = runtime(tmp_path, srv.url)
        await timed(rt, ASK, cid="v", source="voice")
        await timed(rt, ASK, cid="t", source="text")
        await timed(rt, "what does the research say about short naps", cid="r", source="voice")
    voice, text, research = (c["overrides"] for c in srv.chats)
    assert voice == {
        "webSearch": False,
        "quick": True,
        "isolated": True,
    }  # no `budget`: this Wellbeing lists no features
    assert text == voice  # a typed plain question too (research stays one request away)
    assert research == {"webSearch": True, "quick": True, "isolated": True}


async def test_the_budget_hint_is_sent_only_when_wellbeing_lists_the_feature(tmp_path, scaled):
    async with SlowWellbeing(features=["chat_budget"]) as srv:
        rt = runtime(tmp_path, srv.url)
        await timed(rt, ASK, cid="v", source="voice")
        await timed(rt, ASK, cid="v2", source="voice")
        await timed(rt, ASK, cid="t", source="text")
    assert srv.chats[0]["overrides"]["budget"] == {
        "maxModelCalls": 2,
        "timeMs": int(25000 * SCALE),
        "answerWords": 150,
    }
    assert "budget" in srv.chats[1]["overrides"]
    assert srv.chats[2]["overrides"]["budget"] == {  # a typed question has the wider text budget
        "maxModelCalls": 3,
        "timeMs": int(40000 * SCALE),
        "answerWords": 250,
    }
    assert srv.health_calls == 1  # the feature list is read once, not before every question


def test_the_shipped_voice_budget():
    assert wbad.VOICE_BUDGET == wbad.Budget(calls=2, seconds=25.0, words=150)
    assert wbad.TEXT_BUDGET == wbad.Budget(calls=3, seconds=40.0, words=250)
    assert wbad.VOICE_BUDGET.hint() == {"maxModelCalls": 2, "timeMs": 25000, "answerWords": 150}
    assert wbad.BUDGET_MARGIN_S == 5.0 and wb.VOICE_BUDGET is wbad.VOICE_BUDGET
    assert (slow.SLOW_AFTER_S, slow.STILL_AFTER_S) == (3.0, 15.0) and slow.ACK_GRACE_S <= 0.5
