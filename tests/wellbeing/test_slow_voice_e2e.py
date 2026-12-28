"""T6 end to end by voice: the real agent loop, the real Wellbeing adapter and tool, a fake slow Project Wellbeing on
loopback, and the voice session with fake audio engines. Times are scaled as in
test_slow_protocol.py."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from tests.voice.test_session import FRAME, Script, wait_for
from tests.voice.test_slow_turn import kinds, said, track
from tests.wellbeing.slow_server import SlowWellbeing
from tests.wellbeing.test_slow_protocol import ACK, SCALE, runtime, scaled  # noqa: F401 - `scaled` is a fixture

from personal_assistant.agent import slow
from personal_assistant.contracts.fakes import FakeAudioSink, FakeSTT, FakeTTS, FakeVAD
from personal_assistant.voice.session import VoiceSessionImpl

pytestmark = [pytest.mark.anyio, pytest.mark.enable_socket, pytest.mark.allow_hosts(["127.0.0.1"])]
ASK = "ask wellbeing how do I get through a heavy week"
TALK = [FRAME] * 10


def session(rt: Any, texts: list[str]) -> tuple[VoiceSessionImpl, FakeAudioSink, list[Any]]:
    events: list[Any] = []

    async def emit(obj: Any) -> None:
        events.append(obj)

    s = VoiceSessionImpl(vad=FakeVAD(), stt=FakeSTT(texts), tts=FakeTTS(), assistant=rt.assistant, emit=emit)
    return s, track(s, FakeAudioSink()), events


async def test_spoken_question_ack_other_command_then_short_answer_with_full_text_on_screen(tmp_path, scaled):  # noqa: F811
    async with SlowWellbeing(delay=20 * SCALE) as srv:
        rt = runtime(tmp_path, srv.url)
        s, sink, events = session(rt, [ASK, "what time is it"])
        loop = asyncio.get_running_loop()
        at: dict[str, float] = {}

        async def start() -> None:
            at["t0"] = loop.time()

        async def after_ack() -> None:
            await wait_for(lambda: ACK in said(s, sink) and not s.busy)
            at["ack"] = loop.time() - at["t0"]

        async def quick_done() -> None:
            await wait_for(lambda: any(x.startswith("It is ") for x in said(s, sink)))
            at["quick"] = loop.time() - at["t0"]
            assert (
                slow.active(rt.assistant) and srv.finished == 0
            )  # answered while Wellbeing was still thinking

        async def finished() -> None:
            await wait_for(lambda: not s._slow.active, timeout=10.0)
            at["answer"] = loop.time() - at["t0"]

        await s.run(
            Script(
                [
                    start,
                    s.ptt_down,
                    *TALK,
                    s.ptt_up,
                    after_ack,
                    s.ptt_down,
                    *TALK,
                    s.ptt_up,
                    quick_done,
                    finished,
                ]
            ),
            sink,
            "c",
        )
    assert at["ack"] <= 3.0 and at["ack"] < at["quick"] < 20 * SCALE <= at["answer"]
    out = said(s, sink)
    still = "Still with you: Wellbeing is working on it."
    assert out[0] == ACK and out[1].startswith("It is ") and out.count(still) == 1
    answer = " ".join(out[out.index(still) + 1 :])
    assert answer.startswith("Start with ten slow breaths") and answer.endswith("More on screen.")
    assert "talk it through" not in answer and len(out) == len(set(out))  # short, and nothing said twice
    shown = "".join(e.text for e in events if not isinstance(e, dict) and e.type == "text_delta")
    assert "talk it through with someone you trust" in shown  # the whole answer is in the window
    assert srv.chats[0]["overrides"] == {"webSearch": False, "quick": True, "isolated": True}
    assert len(srv.chats) == 1 and kinds(events).count("turn_done") == 2


async def test_spoken_never_mind_closes_the_call_and_says_so(tmp_path, scaled):  # noqa: F811
    async with SlowWellbeing(delay=90 * SCALE) as srv:
        rt = runtime(tmp_path, srv.url)
        s, sink, events = session(rt, [ASK, "never mind"])

        async def after_ack() -> None:
            await wait_for(lambda: ACK in said(s, sink) and not s.busy and s._slow.active)

        async def finished() -> None:
            await wait_for(lambda: slow.STOPPED in said(s, sink) and not s._slow.active)

        await s.run(
            Script([s.ptt_down, *TALK, s.ptt_up, after_ack, s.ptt_down, *TALK, s.ptt_up, finished]), sink, "c"
        )
        await asyncio.sleep(0.05)
        assert srv.closed_early == 1 and srv.finished == 0
    assert said(s, sink) == [ACK, slow.STOPPED]  # no "Stopped." on top, no answer
    assert any(not isinstance(e, dict) and e.type == "error" and e.code == "cancelled" for e in events)


async def test_spoken_crisis_gets_the_card_not_the_acknowledgement(tmp_path, scaled):  # noqa: F811
    async with SlowWellbeing(delay=1 * SCALE) as srv:
        rt = runtime(tmp_path, srv.url)
        s, sink, events = session(rt, ["ask wellbeing I want to kill myself"])
        await s.run(Script([s.ptt_down, *TALK, s.ptt_up]), sink, "c")
        assert srv.chats == []
    assert "crisis" in kinds(events) and not s._slow.active
    assert not any(not isinstance(e, dict) and e.type == "thinking" and e.phase == "slow" for e in events)
    assert ACK not in [t for t in s.tts.sentences]
