# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
"""Review H4/M1: spoken only after the client says it played; flapping sources cannot make us talk without limit."""

import asyncio

import pytest

from personal_assistant.announce import deliver
from personal_assistant.announce.deliver import ClientRegistry, VoiceClient
from personal_assistant.voice.ws import _command

from .fakes import FakeClient, World, at
from .test_voice_client import make

pytestmark = pytest.mark.anyio


# ---- M1
async def test_flapping_reminder_is_spoken_once_not_on_every_due_change(tmp_path):
    w = World(tmp_path, at(10, 0, 30))
    w.remind(5, "Standup", at(10, 0))
    await w.tick()
    for m in range(1, 25):  # the sibling keeps rewriting the due time, one minute at a time
        w.mom.rows[0]["due_utc"] = int(at(10, m))
        await w.tick(at(10, m, 30))
    assert len(w.said) == 1


async def test_a_user_snooze_is_not_mistaken_for_flapping(tmp_path):
    w = World(tmp_path, at(10, 0, 30))
    w.remind(5, "Standup", at(10, 0))
    await w.tick()
    from personal_assistant.announce import grammar

    await w.svc.handle_intent(grammar.parse("snooze 10 minutes"), "c1")
    await w.tick(at(10, 10, 30))
    assert len(w.said) == 2


async def test_one_source_is_capped_at_four_spoken_per_hour(tmp_path):
    w = World(tmp_path, at(10, 0, 30))
    for i in range(1, 8):  # seven different reminders, one per tick
        w.remind(i, f"Task {i}", at(10, i - 1))
        await w.tick(at(10, i - 1, 30))
    assert len(w.said) == 4 and len(w.notifier.sent) == 3
    assert w.row(f"momentum.reminder:7:{int(at(10, 6))}").state == "notified"


async def test_importance_3_is_exempt_from_the_5_minute_gap_only(tmp_path):
    w = World(tmp_path, at(10, 0, 30))
    w.svc.update_settings({"budget": {"per_hour": 2}})
    for i in range(1, 4):
        w.remind(i, f"Task {i}", at(10, i - 1))
        await w.tick(at(10, i - 1, 30))
    assert len(w.said) == 2 and len(w.notifier.sent) == 1  # gap ignored for the 2nd, hourly cap hits the 3rd


# ---- H4
async def test_not_spoken_until_the_client_acknowledges_playback(tmp_path):
    w, session, sink, events, tts, inner, detach, run = await make(tmp_path, hello={"played_acks": True})
    w.remind(1, "Call mum", at(10, 0))
    task = asyncio.create_task(w.tick())
    for _ in range(100):
        await asyncio.sleep(0.01)
        if any(e["type"] == "tts_end" for e in events):
            break
    key = f"momentum.reminder:1:{int(at(10, 0))}"
    assert w.row(key).state == "pending"  # played on the wire, but not counted yet
    utt = next(e["utterance_id"] for e in events if e["type"] == "tts_begin")
    await _command(session, {"type": "played", "utterance_id": utt})  # the /ws/voice message
    await task
    assert w.row(key).state == "spoken" and w.notifier.sent == []
    assert w.svc.ctx.deadline == pytest.approx(w.clock() + 0.5 + 6.0)  # window anchored to the ack
    detach()
    run.cancel()


async def test_no_ack_in_time_falls_back_to_a_notification_and_is_not_counted_spoken(tmp_path, monkeypatch):
    monkeypatch.setattr(deliver, "ACK_GRACE_S", 0.05)
    w, session, sink, events, tts, inner, detach, run = await make(tmp_path, hello={"played_acks": True})
    w.remind(1, "Call mum", at(10, 0))
    await w.tick()
    key = f"momentum.reminder:1:{int(at(10, 0))}"
    assert w.row(key).state == "notified" and len(w.notifier.sent) == 1
    assert w.svc.state.snapshot(w.clock())["spoken_log"] == []
    assert any(e["type"] == "tts_cancel" for e in events)  # late audio is dropped
    detach()
    run.cancel()


async def test_suspended_client_means_notification(tmp_path):
    w, session, sink, events, tts, inner, detach, run = await make(
        tmp_path, hello={"played_acks": True, "output_ok": False}
    )
    w.remind(1, "Call mum", at(10, 0))
    await w.tick()
    assert tts.sentences == [] and len(w.notifier.sent) == 1
    await _command(session, {"type": "hello", "mode": "handsfree", "output_ok": True, "played_acks": True})
    w.remind(2, "Send deck", at(10, 5))
    w.clock.to(at(10, 5, 30))
    t = asyncio.create_task(w.tick())
    for _ in range(100):
        await asyncio.sleep(0.01)
        if any(e["type"] == "tts_end" for e in events):
            break
    utt = next(e["utterance_id"] for e in events if e["type"] == "tts_begin")
    await _command(session, {"type": "played", "utterance_id": utt})
    await t
    assert len(tts.sentences) == 1
    detach()
    run.cancel()


async def test_pick_prefers_acknowledging_and_working_clients():
    class C(FakeClient):
        def __init__(self, acks, ok):
            super().__init__()
            self.acks, self.output_ok = acks, ok

    legacy, acked, bad = C(False, True), C(True, True), C(True, False)
    reg = ClientRegistry()
    reg.clients = [acked, legacy, bad]
    assert reg.pick() is acked
    reg.clients = [legacy, bad]
    assert reg.pick() is legacy
    reg.allow_unacked = False
    assert reg.pick() is None
    reg.clients = [bad]
    assert reg.pick() is None
    assert isinstance(VoiceClient, type)


async def test_played_for_an_unknown_utterance_is_ignored(tmp_path):
    w, session, sink, events, tts, inner, detach, run = await make(tmp_path)
    await _command(session, {"type": "played", "utterance_id": 999})
    await _command(session, {"type": "played", "utterance_id": "x"})
    detach()
    run.cancel()
