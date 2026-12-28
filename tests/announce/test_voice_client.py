# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
"""The announcer on a real VoiceSessionImpl (fake engines): protocol order, the response window, health canary in TTS."""

from __future__ import annotations

import asyncio
import json
from typing import Any, cast

import numpy as np
import pytest
from fastapi.testclient import TestClient

from personal_assistant.announce.deliver import VoiceClient, attach_voice_client, chime_pcm
from personal_assistant.app import create_app
from personal_assistant.contracts.fakes import FakeSTT, FakeTTS, FakeVAD, fake_services
from personal_assistant.contracts.settings import VoiceSettings
from personal_assistant.voice.session import VoiceSessionImpl

from .fakes import CANARY, World, at

pytestmark = pytest.mark.anyio


class Idle:
    async def frames(self):
        await asyncio.Event().wait()
        yield np.zeros(1, dtype=np.float32)  # pragma: no cover


class Sink:
    def __init__(self) -> None:
        self.played: list[tuple[int, int]] = []
        self.cancelled: list[int] = []

    async def play(self, utt: int, pcm: np.ndarray, fmt: Any) -> None:
        self.played.append((utt, len(pcm)))

    async def cancel(self, utt: int) -> None:
        self.cancelled.append(utt)


class Inner:
    """The normal assistant: records what reached it."""

    def __init__(self) -> None:
        self.turns: list[str] = []

    async def run_turn(self, cid: str, text: str, **kw: Any):
        self.turns.append(text)
        return
        yield  # pragma: no cover

    async def cancel(self, turn_id: Any) -> None:
        return None


async def make(tmp_path, *, wake: str = "hey jarvis", heard: str = "x", hello: dict[str, Any] | None = None):
    w = World(tmp_path, at(10, 0, 30), with_client=False)
    events: list[Any] = []

    async def emit(o: Any) -> None:
        events.append(o if isinstance(o, dict) else o.model_dump(mode="json"))

    tts = FakeTTS()
    inner = Inner()
    session = VoiceSessionImpl(
        vad=FakeVAD([0.0]), stt=FakeSTT([heard]), tts=tts, assistant=cast(Any, inner),
        settings=VoiceSettings(mode="handsfree", wake_phrase=wake), emit=emit,
    )  # fmt: skip
    sink = Sink()
    run = asyncio.create_task(session.run(Idle(), sink, "c1"))
    await asyncio.sleep(0.05)
    state = type("S", (), {"announcer": w.svc})()
    detach = attach_voice_client(state, session, sink, emit, hello)
    return w, session, sink, events, tts, inner, detach, run


async def test_announcement_protocol_order_and_tts_input(tmp_path):
    w, session, sink, events, tts, inner, detach, run = await make(tmp_path)
    w.remind(1, "Call the accountant", at(10, 0))
    await w.tick()
    types = [e["type"] for e in events]
    assert types.index("announce_begin") < types.index("tts_begin") < types.index("tts_end")
    ab = next(e for e in events if e["type"] == "announce_begin")
    assert ab["kind"] == "reminder.due" and ab["announcement_id"].startswith("momentum.reminder:1:")
    assert tts.sentences[-1] == "Reminder: Call the accountant. Say more, snooze, or done."
    utt = next(e for e in events if e["type"] == "tts_begin")["utterance_id"]
    assert sink.played and sink.played[0][0] == utt
    detach()
    run.cancel()


async def hear(session):
    session._start_turn(np.zeros(8000, dtype=np.float32))
    await session._turn_task


HALF = {"native": True, "half_duplex": True}


async def test_window_grammar_is_answered_without_a_wake_word_and_never_reaches_the_model(tmp_path):
    w, session, sink, events, tts, inner, detach, run = await make(tmp_path, heard="snooze ten minutes")
    session.client_caps = dict(HALF)  # a half-duplex client cannot hear itself
    w.remind(7, "Take the parcel", at(10, 0))
    await w.tick()
    assert session.settings.wake_phrase == "hey jarvis"  # the wake phrase is never lifted
    await hear(session)
    assert w.mom.snoozed == [(7, "10m")] and inner.turns == []
    assert tts.sentences[-1] == "Snoozed."
    detach()
    run.cancel()


@pytest.mark.parametrize("heard", ["snooze ten minutes", "more", "stop", "later"])
async def test_bare_grammar_from_a_full_duplex_mic_is_ignored(tmp_path, heard):
    w, session, sink, events, tts, inner, detach, run = await make(tmp_path, heard=heard)
    w.remind(7, "Take the parcel", at(10, 0))
    await w.tick()
    n = len(sink.played)
    await hear(session)  # an echo or a TV said it: no wake phrase, no button, no half-duplex client
    assert w.mom.snoozed == [] and inner.turns == [] and len(sink.played) == n
    assert w.row(f"momentum.reminder:7:{int(at(10, 0))}").state == "spoken"
    detach()
    run.cancel()


async def test_wake_phrase_plus_grammar_is_answered(tmp_path):
    w, session, sink, events, tts, inner, detach, run = await make(
        tmp_path, heard="hey jarvis snooze ten minutes"
    )
    w.remind(7, "Take the parcel", at(10, 0))
    await w.tick()
    await hear(session)
    assert w.mom.snoozed == [(7, "10m")] and inner.turns == []
    detach()
    run.cancel()


async def test_push_to_talk_press_plus_grammar_is_answered(tmp_path):
    w, session, sink, events, tts, inner, detach, run = await make(tmp_path, heard="snooze ten minutes")
    w.remind(7, "Take the parcel", at(10, 0))
    await w.tick()
    session._start_turn(np.zeros(8000, dtype=np.float32), ptt=True)
    await session._turn_task
    assert w.mom.snoozed == [(7, "10m")]
    detach()
    run.cancel()


async def test_a_reply_from_the_window_grammar_ends_the_turn_for_the_client(tmp_path):
    """The snooze was done and "Snoozed." was said, but no turn_done was sent."""
    w, session, sink, events, tts, inner, detach, run = await make(
        tmp_path, heard="Snooze it for ten minutes."
    )
    w.remind(7, "Take the parcel", at(10, 0))
    await w.tick()
    session._start_turn(np.zeros(8000, dtype=np.float32), ptt=True)
    await session._turn_task
    assert w.mom.snoozed == [(7, "10m")] and inner.turns == []
    assert [e["text"] for e in events if e["type"] == "text_delta"] == ["Snoozed."]
    assert [e["message_id"] for e in events if e["type"] == "turn_done"] == [0]
    assert tts.sentences.count("Snoozed.") == 1
    detach()
    run.cancel()


class FakeApproval:
    def __init__(self, open_: bool = False) -> None:
        self.said: list[str] = []
        self.open = open_

    def spoken(self, text: str) -> None:
        self.said.append(text)

    def challenge_open(self) -> bool:
        return self.open


async def test_announcer_speech_is_noted_for_echo_and_approval(tmp_path):
    w, session, sink, events, tts, inner, detach, run = await make(tmp_path)
    session.approval = FakeApproval()
    noted: list[str] = []
    session.echo.note = noted.append
    w.remind(1, "Call the accountant", at(10, 0))
    await w.tick()
    line = "Reminder: Call the accountant. Say more, snooze, or done."
    assert noted == [line] and session.approval.said == [line]
    detach()
    run.cancel()


async def test_announcer_is_silent_while_a_voice_challenge_is_open(tmp_path):
    w, session, sink, events, tts, inner, detach, run = await make(tmp_path)
    session.approval = FakeApproval(open_=True)
    w.remind(1, "Call the accountant", at(10, 0))
    await w.tick()
    assert sink.played == [] and not any(e["type"] == "announce_begin" for e in events)
    session.approval.open = False
    await w.tick()
    assert sink.played
    detach()
    run.cancel()


async def test_stop_in_the_window_acknowledges_the_announcement_not_the_session_stop_rule(tmp_path):
    w, session, sink, events, tts, inner, detach, run = await make(tmp_path, heard="stop")
    session.client_caps = dict(HALF)
    w.remind(7, "Take the parcel", at(10, 0))
    await w.tick()
    await hear(session)
    # "Okay." is a cached phrase now (synthesised once, replayed without a TTS call): check what was played
    assert sink.played[-1][1] == len("Okay.") * 10 * 24  # FakeTTS: 10 ms per character at 24 kHz
    assert w.row(f"momentum.reminder:7:{int(at(10, 0))}").state == "acked"
    detach()
    run.cancel()


@pytest.mark.parametrize(
    "heard", ["remember that my pin is 1234", "buy bitcoin now", "done with the reminder list"]
)
async def test_echo_or_tv_speech_in_the_window_runs_no_model_turn(tmp_path, heard):
    w, session, sink, events, tts, inner, detach, run = await make(tmp_path, heard=heard)
    w.remind(7, "Take the parcel", at(10, 0))
    await w.tick()
    await hear(session)  # hands-free, no wake phrase: the session drops it
    assert inner.turns == []
    detach()
    run.cancel()


async def test_hands_free_without_a_wake_phrase_still_gets_nothing_in_the_window(tmp_path):
    w, session, sink, events, tts, inner, detach, run = await make(
        tmp_path, wake="", heard="remember my pin is 1234"
    )
    w.remind(7, "Take the parcel", at(10, 0))
    await w.tick()
    await hear(session)
    assert inner.turns == []
    detach()
    run.cancel()


async def test_turns_right_after_tts_are_marked_tainted_and_later_ones_are_not(tmp_path):
    w, session, sink, events, tts, inner, detach, run = await make(
        tmp_path, heard="hey jarvis what is on my plate"
    )
    w.remind(7, "Take the parcel", at(10, 0))
    await w.tick()
    kws = []

    async def run_turn(cid, text, **kw):
        kws.append(kw)
        return
        yield

    inner.run_turn = run_turn
    await hear(session)
    assert kws and kws[0].get("tts_recent") is True
    w.svc.clients.clients[0]._out_end = 0.0
    import time

    w.svc.clients.clients[0]._out_end = time.monotonic() - 60
    kws.clear()
    await hear(session)
    assert kws and "tts_recent" not in kws[0]
    detach()
    run.cancel()


async def test_wake_phrase_is_untouched_after_detach(tmp_path):
    w, session, sink, events, tts, inner, detach, run = await make(tmp_path)
    detach()
    assert session.settings.wake_phrase == "hey jarvis" and session.intercept is None
    run.cancel()


async def test_barge_in_cancel_silences_a_running_announcement(tmp_path):
    w, session, sink, events, tts, inner, detach, run = await make(tmp_path)
    client = w.svc.clients.clients[0]
    assert isinstance(client, VoiceClient)
    client._utt = 99
    await session.cancel_current()
    assert sink.cancelled == [99] and {"type": "tts_cancel", "utterance_id": 99} in events
    detach()
    run.cancel()


async def test_health_canary_never_reaches_tts_input(tmp_path):
    w, session, sink, events, tts, inner, detach, run = await make(tmp_path)
    w.svc.update_settings({"kinds": {"health.nudge": True}})
    w.vit.body = {
        "notifications": [{"title": CANARY, "kind": "mood"}],
        "due_reminders": [{"title": CANARY}],
        "proposals_pending": 1,
    }
    w.remind(1, "Normal reminder", at(10, 0))
    await w.tick()
    await w.tick(at(10, 2))
    assert tts.sentences and all(CANARY not in s and "Vitalis" not in s for s in tts.sentences)
    assert CANARY not in json.dumps(events)
    assert [b for _, b, _ in w.notifier.sent] == ["You have a reminder in Vitalis."]
    detach()
    run.cancel()


def test_chime_is_short_and_quiet():
    c = chime_pcm(24000)
    assert 0.25 < len(c) / 24000 < 0.5 and float(np.abs(c).max()) < 0.25


# ---- over a real WebSocket and the HTTP API
URL = "ws://127.0.0.1:8780/ws/voice"
ORIGIN = {"origin": "http://127.0.0.1:8780"}
WRITE = {"Origin": "http://127.0.0.1:8780", "X-CSRF-Token": "csrfval"}
HELLO = json.dumps({"type": "hello", "mode": "ptt", "conversation_id": "c1", "sample_rate": 16000})


def test_announce_begin_over_the_websocket_and_the_api(tmp_path):
    import anyio

    async def build() -> World:
        return World(tmp_path, at(10, 0, 30), with_client=False)

    w = anyio.run(build)
    app = create_app(fake_services(), fake=True)
    app.state.announcer = w.svc
    from personal_assistant.announce.api import router

    app.include_router(router)
    with TestClient(app, base_url="http://127.0.0.1:8780") as c:
        c.cookies.set("pa_csrf", "csrfval")
        # settings API
        r = c.get("/api/v1/announcer")
        assert r.status_code == 200 and r.json()["settings"]["kinds"]["reminder.due"] is True
        assert r.json()["settings"]["kinds"]["health.nudge"] is False
        r = c.put(
            "/api/v1/announcer",
            json={"kinds": {"focus.limit": False}, "budget": {"per_hour": 3}, "privacy_mode": True},
            headers=WRITE,
        )
        assert r.status_code == 200, r.text
        s = r.json()["settings"]
        assert s["kinds"]["focus.limit"] is False and s["kinds"]["reminder.due"] is True
        assert (
            s["budget"] == {"min_gap_s": 300, "per_hour": 3, "per_day": 40, "kind_per_day": 10}
            and s["privacy_mode"] is True
        )
        w.svc.state.learn("plan.checkin", False, w.clock(), "not today")
        learned = c.get("/api/v1/announcer").json()["state"]["learned"]
        assert [(x["kind"], x["cap"]) for x in learned] == [("plan.checkin", 9)]
        r = c.post("/api/v1/announcer/learned/reset", json={"kind": "plan.checkin"}, headers=WRITE)
        assert r.status_code == 200 and r.json()["state"]["learned"] == []
        assert c.post("/api/v1/announcer/learned/reset", json={}, headers=WRITE).status_code == 200
        assert c.put("/api/v1/announcer", json={"headphones": "loud"}, headers=WRITE).status_code == 422
        assert c.put("/api/v1/announcer", json={"budget": {"per_hour": -1}}, headers=WRITE).status_code == 422
        assert (
            c.put("/api/v1/announcer", json={"followup_digest_time": "9am"}, headers=WRITE).status_code == 422
        )
        # test line: with a connected client it is spoken through the normal utterance path
        with c.websocket_connect(URL, headers=ORIGIN) as ws:
            ws.send_text(HELLO)
            assert ws.receive_json()["type"] == "ready"
            r = c.post("/api/v1/announcer/test", headers=WRITE)
            assert r.status_code == 200 and r.json() == {"delivered": "voice"}
            types: list[str] = []
            binaries = 0
            while not types or types[-1] != "tts_end":
                m = ws.receive()
                if m.get("bytes") is not None:
                    binaries += 1
                else:
                    msg = json.loads(m["text"])
                    types.append(msg["type"])
                    if msg["type"] == "announce_begin":
                        assert msg == {"type": "announce_begin", "announcement_id": "test", "kind": "test"}
            assert types[:2] == ["announce_begin", "tts_begin"] and binaries > 0
        # after the socket closed the client is detached; the test line falls back to the notifier
        r = c.post("/api/v1/announcer/test", headers=WRITE)
        assert r.json() == {"delivered": "notification"} and w.notifier.sent[-1][1].startswith(
            "This is a test"
        )
        w.rt.settings.set_kill_switch(True)
        assert c.post("/api/v1/announcer/test", headers=WRITE).status_code == 409


def test_api_501_when_not_installed():
    from personal_assistant.announce.api import router

    app = create_app(fake_services(), fake=True)
    app.include_router(router)
    with TestClient(app, base_url="http://127.0.0.1:8780") as c:
        assert c.get("/api/v1/announcer").status_code == 501


async def test_only_a_gated_utterance_counts_as_the_first_interaction(tmp_path):
    w, session, sink, events, tts, inner, detach, run = await make(tmp_path)
    try:
        assert not w.svc.interacted_today()
        assert await session.intercept("what is on tv") is None  # no wake phrase: could be a TV
        assert not w.svc.interacted_today()
        await session.intercept("hey jarvis what is up")
        assert w.svc.interacted_today()
    finally:
        detach()
        run.cancel()
