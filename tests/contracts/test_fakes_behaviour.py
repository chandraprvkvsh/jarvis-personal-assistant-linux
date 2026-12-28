"""Behaviour of the fakes that builders rely on."""

from __future__ import annotations

import asyncio
import time
from uuid import uuid4

import numpy as np
import pytest

from personal_assistant.contracts import fakes
from personal_assistant.contracts.events import ChatEvent, TextDelta, TurnDone, TurnStarted

pytestmark = pytest.mark.anyio


async def _collect(svc: fakes.FakeAssistantService, text: str = "hi") -> list[object]:
    return [e async for e in svc.run_turn("c1", text, source="text")]


async def test_assistant_default_script() -> None:
    svc = fakes.FakeAssistantService()
    evs = await _collect(svc, "ping")
    assert isinstance(evs[0], TurnStarted) and isinstance(evs[-1], TurnDone)
    assert any(isinstance(e, TextDelta) and "ping" in e.text for e in evs)
    assert svc.calls == [("c1", "ping", "text")]


async def test_assistant_scripted_with_delay() -> None:
    tid = uuid4()
    script: list[ChatEvent] = [TurnStarted(turn_id=tid), TurnDone(turn_id=tid, message_id=1)]
    svc = fakes.FakeAssistantService(script, delay_s=0.05)
    t0 = time.monotonic()
    evs = await _collect(svc)
    assert evs == script and time.monotonic() - t0 >= 0.04


async def test_assistant_cancel_stops_stream() -> None:
    svc = fakes.FakeAssistantService(delay_s=5.0)
    seen: list[object] = []

    async def consume() -> None:
        async for e in svc.run_turn("c", "x", source="voice"):
            seen.append(e)
            if isinstance(e, TurnStarted):
                await svc.cancel(e.turn_id)

    await asyncio.wait_for(consume(), timeout=2)
    assert len(seen) == 1 and len(svc.cancelled) == 1


async def test_approvals_and_actions() -> None:
    b = fakes.fake_services()
    pending = await b.approvals.pending()
    assert len(pending) == 1
    done = await b.approvals.approve(pending[0].id)
    assert done.status == "succeeded" and await b.approvals.pending() == []
    log = await b.actions.recent()
    undone = await b.actions.undo(log[0].id)
    assert undone.status == "undone"


async def test_ops_has_unavailable_card() -> None:
    snap = await fakes.FakeOpsService().snapshot()
    assert {c.state for c in snap.cards} == {"ok", "stale", "unavailable"}
    assert all(c.reason for c in snap.cards if c.state != "ok")


async def test_memory_ingest_settings() -> None:
    m = fakes.FakeMemoryService()
    item = await m.create("likes tea")
    assert (await m.update(item.id, pinned=True)).pinned
    await m.delete(item.id)
    assert item.id not in {i.id for i in await m.list_items()}
    ing = fakes.FakeIngestService()
    src = await ing.add_source("/tmp/x")
    assert (await ing.scan(src.id)).documents == 3
    s = fakes.FakeSettingsService()
    cur = await s.get()
    assert (await s.put(cur.model_copy(update={"kill_switch": True}))).kill_switch


def test_voice_fakes() -> None:
    stt = fakes.FakeSTT(["a", "b"])
    audio = np.zeros(16000, dtype=np.float32)
    assert [stt.transcribe(audio).text for _ in range(3)] == ["a", "b", "b"]
    tts = fakes.FakeTTS(ms_per_char=10)
    pcm = tts.synthesize("hello", voice="v")
    assert pcm.dtype == np.float32 and pcm.shape[0] == 24000 * 50 // 1000
    vad = fakes.FakeVAD([0.1, 0.9])
    frame = np.zeros(vad.frame_samples, dtype=np.float32)
    assert [vad.prob(frame) for _ in range(3)] == [0.1, 0.9, 0.9]
    vad.reset()
    assert vad.prob(frame) == 0.1
    n = fakes.FakeNotifier()
    assert n.notify("t", "b") and n.sent == [("t", "b", "normal")]


async def test_audio_source_and_sink() -> None:
    frames = [np.zeros(320, dtype=np.float32)] * 3
    got = [f async for f in fakes.FakeAudioSource(frames).frames()]
    assert len(got) == 3
    sink = fakes.FakeAudioSink()
    await sink.play(1, np.zeros(10, dtype=np.float32), fakes.FakeTTS.output_format)
    await sink.cancel(1)
    assert sink.calls == [("play", 1, 10, 24000), ("cancel", 1)]
