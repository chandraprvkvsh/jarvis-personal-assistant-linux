from __future__ import annotations

import asyncio
import struct
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from personal_assistant.voice.native.daemon import PTT_IDLE_TIMEOUT_S, VoiceDaemon
from personal_assistant.voice.native.frames import WINDOW
from personal_assistant.voice.native.gate import LocalGate
from personal_assistant.voice.native.sink import NativeSink
from personal_assistant.voice.native.source import FakeSource
from personal_assistant.voice.native.wake import WakeBudget

from .fakes import FakeSD


class ScriptVAD:
    def reset(self) -> None: ...

    def prob(self, frame: np.ndarray) -> float:
        return 1.0 if frame[0] > 0.5 else 0.0


def win(speech: bool) -> np.ndarray:
    w = np.zeros(WINDOW, dtype=np.float32)
    if speech:
        w[0] = 0.9
    return w


class FakeWS:
    def __init__(self, **kw: Any) -> None:
        self.kw = kw
        self.connected = True
        self.json: list[dict[str, Any]] = []
        self.audio: list[bytes] = []

    async def send_json(self, o: dict[str, Any]) -> bool:
        self.json.append(o)
        return True

    async def send_audio(self, b: bytes) -> bool:
        self.audio.append(b)
        return True

    async def run(self) -> None:
        await asyncio.sleep(3600)

    async def stop(self) -> None: ...


class Notifier:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    def notify(self, title: str, body: str, *, urgency: str = "normal") -> bool:
        self.calls.append((title, body))
        return True


class Clock:
    t = 1000.0

    def __call__(self) -> float:
        return self.t


def make(
    tmp_path: Path, mode: str = "handsfree", headphones: str = "no", **kw: Any
) -> tuple[VoiceDaemon, FakeWS, Clock, list[str]]:
    clock = Clock()
    said: list[str] = []
    sink = NativeSink(sd=FakeSD())
    sink.buffer._clock = clock
    d = VoiceDaemon(
        mode="handsfree" if mode == "handsfree" else "ptt",
        gate=LocalGate(ScriptVAD(), max_segment_s=8.0 if mode == "handsfree" else None),
        sink=sink,
        source_factory=lambda dev: FakeSource(),
        ws_factory=lambda **k: FakeWS(**k),
        notifier=Notifier(),
        headphones=headphones,
        speak=said.append,
        control_path=tmp_path / "pa" / "v.sock",
        budget=WakeBudget(clock=clock),
        clock=clock,
        **kw,
    )
    return d, d.ws, clock, said


async def speak_segment(d: VoiceDaemon, voiced: int = 20) -> None:
    for _ in range(3):
        await d.on_window(win(False))
    for _ in range(voiced):
        await d.on_window(win(True))
    for _ in range(30):
        await d.on_window(win(False))


def test_idle_silence_sends_nothing(tmp_path: Path) -> None:
    async def go() -> int:
        d, ws, _, _ = make(tmp_path)
        for _ in range(2000):
            await d.on_window(win(False))
        return len(ws.audio)

    assert asyncio.run(go()) == 0


def test_handsfree_sends_only_the_segment(tmp_path: Path) -> None:
    async def go() -> int:
        d, ws, _, _ = make(tmp_path)
        await speak_segment(d)
        return len(ws.audio)

    n = asyncio.run(go())
    assert 20 + 22 <= n <= 20 + 22 + 10  # speech + trailing + pre-roll
    assert all(True for _ in range(1))


def test_frames_are_server_sized(tmp_path: Path) -> None:
    async def go() -> list[bytes]:
        d, ws, _, _ = make(tmp_path)
        await speak_segment(d)
        return ws.audio

    for f in asyncio.run(go()):
        assert len(f) == WINDOW * 2 <= 4096


def test_speakers_half_duplex_window(tmp_path: Path) -> None:
    async def go() -> tuple[int, int, int]:
        d, ws, clock, _ = make(tmp_path, headphones="no")
        await d._on_event({"type": "tts_begin", "utterance_id": 1, "sample_rate": 24000})
        await speak_segment(d)  # speaking: dropped
        during = len(ws.audio)
        d.sink.play_frame(1, np.zeros(2400, dtype="<i2").tobytes())
        d.sink.buffer.read(2400)  # played out; last frame at clock.t
        await d._on_event({"type": "tts_end", "utterance_id": 1})
        await speak_segment(d)  # within 400 ms of the last frame: still dropped
        clock.t += 0.2
        within = len(ws.audio)
        clock.t += 0.3  # 500 ms after the last frame
        await speak_segment(d)
        return during, within, len(ws.audio)

    during, within, after = asyncio.run(go())
    assert during == 0 and within == 0 and after > 20


def test_headphones_full_duplex(tmp_path: Path) -> None:
    async def go() -> int:
        d, ws, _, _ = make(tmp_path, headphones="yes")
        await d._on_event({"type": "tts_begin", "utterance_id": 1, "sample_rate": 24000})
        await speak_segment(d)
        return len(ws.audio)

    assert asyncio.run(go()) > 20


def test_auto_headphones_unknown_counts_as_speakers(tmp_path: Path) -> None:
    d, *_ = make(tmp_path, headphones="auto")
    assert d.headphones is False
    d._hp_detected = True
    assert d.headphones is True


def test_tts_cancel_drops_buffered_and_later_audio(tmp_path: Path) -> None:
    async def go() -> int:
        d, *_ = make(tmp_path)
        await d._on_event({"type": "tts_begin", "utterance_id": 7, "sample_rate": 24000})
        d._on_audio(struct.pack("<II", 7, 0) + np.ones(480, dtype="<i2").tobytes())
        assert d.sink.buffer.pending() == 480
        await d._on_event({"type": "tts_cancel", "utterance_id": 7})
        d._on_audio(struct.pack("<II", 7, 1) + np.ones(480, dtype="<i2").tobytes())
        return d.sink.buffer.pending()

    assert asyncio.run(go()) == 0


def test_ptt_toggle_sends_audio_and_stops_itself_after_speech(tmp_path: Path) -> None:
    async def go() -> tuple[list[dict[str, Any]], int]:
        d, ws, _, _ = make(tmp_path, mode="ptt")
        await on_idle(d, ws)
        assert (await d.ptt("toggle"))["ptt"] is True
        assert ws.json[-1] == {"type": "ptt_down"}
        for _ in range(10):
            await d.on_window(win(True))
        for _ in range(32):  # about a second of silence ends it
            await d.on_window(win(False))
        assert d.ptt_active is False
        return ws.json, len(ws.audio)

    async def on_idle(d: VoiceDaemon, ws: FakeWS) -> None:
        for _ in range(50):
            await d.on_window(win(False))
        assert ws.audio == []  # PTT idle: nothing is sent

    js, n = asyncio.run(go())
    assert [j["type"] for j in js] == ["ptt_down", "ptt_up"] and n >= 10


def test_a_short_noise_does_not_use_up_the_push_to_talk_press(tmp_path: Path) -> None:
    """Real laptop, a knock before the question ended the press, and the question was never heard."""

    async def go() -> tuple[bool, bool]:
        d, _, _, _ = make(tmp_path, mode="ptt")
        await d.ptt("toggle")
        await speak_segment(d, voiced=4)
        after_noise = d.ptt_active
        await speak_segment(d, voiced=30)
        await d.on_window(win(False))
        return after_noise, d.ptt_active

    assert asyncio.run(go()) == (True, False)


def test_a_pause_inside_the_question_does_not_end_a_toggled_press(tmp_path: Path) -> None:
    async def go() -> bool:
        d, _, _, _ = make(tmp_path, mode="ptt")
        await d.ptt("toggle")
        for voiced, n in ((True, 20), (False, 26), (True, 20)):  # 0.83 s of quiet in the middle
            for _ in range(n):
                await d.on_window(win(voiced))
        return d.ptt_active

    assert asyncio.run(go()) is True


def test_a_long_question_that_ends_just_after_the_cut_still_ends_the_press(tmp_path: Path) -> None:
    """The gate cuts a segment at 8 s and counts from zero: the last word after it looked too short to be a question."""

    async def go() -> bool:
        d, _, _, _ = make(tmp_path)  # hands-free: the gate that cuts
        await d.ptt("toggle")
        for _ in range(253):  # 8.1 s: the cut falls 3 windows before the end
            await d.on_window(win(True))
        for _ in range(40):
            await d.on_window(win(False))
        return d.ptt_active

    assert asyncio.run(go()) is False


def test_a_held_key_records_through_pauses_until_it_is_let_go(tmp_path: Path) -> None:
    async def go() -> tuple[bool, list[str], bool]:
        d, ws, clock, _ = make(tmp_path, mode="ptt")
        await d.ptt("down")
        await speak_segment(d)
        await speak_segment(d)
        held = d.ptt_active
        await d.ptt("up")
        types = [j["type"] for j in ws.json]
        await d.ptt("down")  # a key release that never arrives
        await speak_segment(d)
        clock.t += PTT_IDLE_TIMEOUT_S + 0.1
        await d.on_window(win(False))
        return held, types, d.ptt_active

    assert asyncio.run(go()) == (True, ["ptt_down", "ptt_up"], False)


def test_ptt_up_when_idle_is_a_noop_and_needs_connection(tmp_path: Path) -> None:
    async def go() -> tuple[Any, Any]:
        d, ws, _, _ = make(tmp_path, mode="ptt")
        a = await d.ptt("up")
        ws.connected = False
        return a, await d.ptt("down")

    a, b = asyncio.run(go())
    assert a["ptt"] is False and b["ok"] is False


def test_noisy_room_pauses_wake_then_speaks_and_resumes(tmp_path: Path) -> None:
    async def go() -> tuple[list[str], list[dict[str, Any]], bool, bool]:
        d, ws, clock, said = make(tmp_path)
        for _ in range(13):  # plain conversation no longer trips the budget (it counts wake candidates only)
            await speak_segment(d)
            clock.t += 1
        assert d.status()["state"] != "wake_paused"
        # the server's candidate budget tripped (the room kept saying the name): the daemon pauses too
        await d._on_event({"type": "error", "code": "wake_paused", "message": "x"})
        paused = d.status()["state"] == "wake_paused"
        sent_before = len(ws.audio)
        await speak_segment(d)  # ignored while paused
        assert len(ws.audio) == sent_before
        clock.t += 301
        await d.on_window(win(False))
        return said, ws.json, paused, d.budget.paused()

    said, js, paused, still = asyncio.run(go())
    assert paused and not still
    assert said and said[0].startswith("Noisy room; wake word paused")
    assert [j.get("mode") for j in js if j["type"] == "hello"] == ["ptt", "handsfree"]


def test_handsfree_ptt_is_temporary_ptt_mode(tmp_path: Path) -> None:
    async def go() -> list[dict[str, Any]]:
        d, ws, _, _ = make(tmp_path)
        await d.ptt("down")
        await d.ptt("up")
        await d._on_event({"type": "turn_done"})
        return ws.json

    js = asyncio.run(go())
    assert [(j["type"], j.get("mode")) for j in js] == [
        ("hello", "ptt"),
        ("ptt_down", None),
        ("ptt_up", None),
        ("hello", "handsfree"),
    ]


def test_control_commands_and_status(tmp_path: Path) -> None:
    async def go() -> list[dict[str, Any]]:
        d, ws, _, _ = make(tmp_path, mode="ptt")
        d._source_ok = True
        out = [await d._control("status", None)]
        out.append(await d._control("mute", "on"))
        out.append(await d._control("mute", "maybe"))
        out.append(await d._control("stop", None))
        out.append(await d._control("devices", None))
        assert {"type": "stop"} in ws.json
        # no unknown message is ever sent to the server
        assert all(
            j["type"] in {"stop", "hello", "ptt_down", "ptt_up"} for j in ws.json
        )  # nothing unknown is sent
        return out

    st, mute, badmute, stop, devs = asyncio.run(go())
    assert st["state"] == "idle" and st["listening"] is False and st["mode"] == "ptt"
    assert mute["muted"] is True and badmute["ok"] is False
    assert stop["ok"] and devs["ok"]


def test_listening_indicator(tmp_path: Path) -> None:
    async def go() -> list[str]:
        d, ws, _, _ = make(tmp_path, mode="ptt")
        d._source_ok = True
        s = [d.status()["state"]]
        await d.ptt("down")
        s.append(d.status()["state"])
        await d._control("mute", "on")
        s.append(d.status()["state"])
        ws.connected = False
        s.append(d.status()["state"])
        return s

    assert asyncio.run(go()) == ["idle", "listening", "muted", "disconnected"]


def test_muted_sends_nothing(tmp_path: Path) -> None:
    async def go() -> int:
        d, ws, _, _ = make(tmp_path)
        await d._control("mute", "on")
        await speak_segment(d)
        return len(ws.audio)

    assert asyncio.run(go()) == 0


def test_mic_supervisor_reenumerates_with_backoff_and_notifies(tmp_path: Path) -> None:
    async def go() -> tuple[int, list[tuple[str, str]], int]:
        clock = Clock()
        sleeps: list[float] = []

        async def sleep(s: float) -> None:
            sleeps.append(s)
            clock.t += s
            await asyncio.sleep(0)

        attempts = {"n": 0}

        class Broken(FakeSource):
            def start(self) -> None:
                attempts["n"] += 1
                if attempts["n"] < 6:
                    raise OSError("device unplugged")

        sources: list[Broken] = []

        def factory(dev: Any) -> Broken:
            s = Broken()
            sources.append(s)
            return s

        d, ws, _, _ = make(tmp_path)
        d._source_factory = factory
        d._sleep = sleep
        d._clock = clock
        task = asyncio.create_task(d._mic_supervisor())
        for _ in range(200):
            await asyncio.sleep(0)
            if attempts["n"] >= 6:
                break
        ok = d._source_ok
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return (
            attempts["n"],
            d.notifier.calls,
            int(ok) + len(sleeps) * 0 + int(sleeps[:4] == [1.0, 2.0, 4.0, 8.0]),
        )

    n, calls, flags = asyncio.run(go())
    assert n == 6 and len(calls) == 1 and "microphone" in calls[0][1]
    assert flags == 2  # recovered and the backoff was 1, 2, 4, 8


def test_hello_declares_capabilities(tmp_path: Path) -> None:
    d, *_ = make(tmp_path, headphones="no")
    assert d._hello() == {
        "mode": "handsfree",
        "capabilities": {
            "native": True,
            "half_duplex": True,
            "headphones": False,
            "output_ok": False,
            "dictating": False,
        },
    }
    d.sink.start()
    d._hp_setting = "yes"
    caps = d._hello()["capabilities"]
    assert caps == {
        "native": True,
        "half_duplex": False,
        "headphones": True,
        "output_ok": True,
        "dictating": False,
    }


def test_output_ok_false_when_speaker_fails_to_open(tmp_path: Path) -> None:
    class BadSD(FakeSD):
        def OutputStream(self, **kw: Any) -> Any:  # noqa: N802
            raise OSError("no such device")

    async def go() -> tuple[bool, list[dict[str, Any]]]:
        d, ws, *_ = make(tmp_path)
        d.sink = NativeSink(sd=BadSD())
        d.sink_start()
        await d._redetect()
        return d.capabilities()["output_ok"], ws.json

    ok, js = asyncio.run(go())
    assert ok is False and js[-1]["capabilities"]["output_ok"] is False


def test_link_down_mid_speech_does_not_leave_daemon_deaf(tmp_path: Path) -> None:
    async def go() -> tuple[bool, int]:
        d, *_ = make(tmp_path, headphones="no")
        await d._on_event({"type": "tts_begin", "utterance_id": 1, "sample_rate": 24000})
        d._on_audio(struct.pack("<II", 1, 0) + np.ones(4800, dtype="<i2").tobytes())
        assert d.mic_blocked()
        d._on_link(False, "ConnectionClosed")  # server restarted before tts_end
        return d.mic_blocked(), d.sink.buffer.pending()

    assert asyncio.run(go()) == (False, 0)


def test_played_sent_after_the_sink_drains(tmp_path: Path) -> None:
    async def go() -> list[dict[str, Any]]:
        d, ws, *_ = make(tmp_path)
        d._on_audio(struct.pack("<II", 4, 0) + np.ones(4800, dtype="<i2").tobytes())
        await d._on_event({"type": "tts_end", "utterance_id": 4})
        task = asyncio.create_task(d._played_watch())
        await asyncio.sleep(0.15)
        assert [j for j in ws.json if j["type"] == "played"] == []  # still buffered
        d.sink.buffer.read(4800)
        await asyncio.sleep(0.15)
        task.cancel()
        return [j for j in ws.json if j["type"] == "played"]

    assert asyncio.run(go()) == [{"type": "played", "utterance_id": 4}]


def test_cancelled_utterance_is_never_reported_played(tmp_path: Path) -> None:
    async def go() -> list[dict[str, Any]]:
        d, ws, *_ = make(tmp_path)
        d._on_audio(struct.pack("<II", 5, 0) + np.ones(480, dtype="<i2").tobytes())
        await d._on_event({"type": "tts_end", "utterance_id": 5})
        await d._on_event({"type": "tts_cancel", "utterance_id": 5})
        task = asyncio.create_task(d._played_watch())
        await asyncio.sleep(0.15)
        task.cancel()
        return ws.json

    assert asyncio.run(go()) == []


def test_hotplug_event_redetects_and_updates_capabilities(tmp_path: Path) -> None:
    async def go() -> list[dict[str, Any]]:
        answers = [True]
        fired = asyncio.Event()

        async def events() -> Any:
            await fired.wait()
            yield "Event 'change' on sink #3"
            await asyncio.sleep(3600)

        d, ws, *_ = make(
            tmp_path, headphones="auto", hotplug_events=events, detect_headphones=lambda: answers.pop(0)
        )
        d._hp_detected = False
        d._hello()  # connection hello records the caps
        task = asyncio.create_task(d._headphone_watch())
        fired.set()
        for _ in range(40):
            await asyncio.sleep(0.05)
            if ws.json:
                break
        task.cancel()
        return ws.json

    js = asyncio.run(go())
    assert (
        js and js[0]["capabilities"]["headphones"] is True and js[0]["capabilities"]["half_duplex"] is False
    )


async def answer_approval(d: VoiceDaemon, ws: FakeWS, **reply: Any) -> None:
    """Fake server: reply to the next `approve` message with an `approval` event."""
    for _ in range(100):
        await asyncio.sleep(0.01)
        if any(j["type"] == "approve" for j in ws.json):
            await d._on_event({"type": "approval", **reply})
            return


def test_approve_forwards_and_returns_the_server_answer(tmp_path: Path) -> None:
    async def run_one(reply: dict[str, Any], arg: str | None) -> tuple[dict[str, Any], dict[str, Any]]:
        d, ws, *_ = make(tmp_path)
        t = asyncio.create_task(answer_approval(d, ws, **reply))
        out = await d._control("approve", arg)
        await t
        return out, [j for j in ws.json if j["type"] == "approve"][0]

    ok, sent = asyncio.run(run_one({"state": "approved", "reason": ""}, None))
    assert sent == {"type": "approve"} and ok["ok"] is True and ok["state"] == "approved"
    rej, sent = asyncio.run(run_one({"state": "rejected", "reason": ""}, "reject"))
    assert sent == {"type": "approve", "reject": True} and rej["ok"] is True and rej["state"] == "rejected"
    for reason, text in (
        ("nothing_pending", "no open challenge"),
        ("locked", "refused: locked"),
        ("meeting", "refused: meeting"),
        ("not_available", "unavailable"),
    ):
        r, _ = asyncio.run(run_one({"state": "refused", "reason": reason}, None))
        assert r["ok"] is False and r["error"] == text and r["state"] == "refused"


def test_approve_unavailable_without_a_server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("personal_assistant.voice.native.daemon.APPROVAL_REPLY_TIMEOUT_S", 0.05)

    async def go() -> tuple[dict[str, Any], dict[str, Any]]:
        d, ws, *_ = make(tmp_path)
        ws.connected = False
        offline = await d._control("approve", None)
        ws.connected = True
        silent = await d._control("approve", None)
        return offline, silent

    offline, silent = asyncio.run(go())
    assert (
        offline["ok"] is False and "state" not in offline
    )  # no server answer: the CLI may fall back to HTTP
    assert silent["ok"] is False and silent["error"].startswith("unavailable")


def test_pa_approve_does_not_retry_over_http_after_a_server_refusal(monkeypatch: Any) -> None:
    from personal_assistant.notify import approve_cli
    from personal_assistant.voice.native import control

    monkeypatch.setattr(
        control, "request", lambda *a, **k: {"ok": False, "state": "refused", "error": "refused: locked"}
    )
    monkeypatch.setattr(
        approve_cli, "_http", lambda reject: (_ for _ in ()).throw(AssertionError("http used"))
    )
    assert approve_cli.run()["error"] == "refused: locked"
    monkeypatch.setattr(control, "request", lambda *a, **k: {"ok": False, "error": "not running"})
    monkeypatch.setattr(approve_cli, "_http", lambda reject: {"ok": True, "status": "approved"})
    assert approve_cli.run()["ok"] is True


def test_only_audio_after_the_played_ack_reaches_the_server(tmp_path: Path) -> None:
    """Speakers: the read-back plays, then `played` goes out, then 400 ms of deaf time; anything spoken before
    that (the assistant's own voice, a TV, early talking) never leaves the machine. The answer segment comes
    after the ack."""

    class LogWS(FakeWS):
        def __init__(self, **kw: Any) -> None:
            super().__init__(**kw)
            self.log: list[str] = []

        async def send_json(self, o: dict[str, Any]) -> bool:
            self.log.append(o["type"])
            return await super().send_json(o)

        async def send_audio(self, b: bytes) -> bool:
            self.log.append("audio")
            return await super().send_audio(b)

    async def go() -> list[str]:
        d, _, clock, _ = make(tmp_path, headphones="no")
        ws = LogWS()
        d.ws = ws
        await d._on_event({"type": "tts_begin", "utterance_id": 9, "sample_rate": 24000})
        d._on_audio(struct.pack("<II", 9, 0) + np.ones(4800, dtype="<i2").tobytes())
        await speak_segment(d)  # the room talks while the read-back plays
        await d._on_event({"type": "tts_end", "utterance_id": 9})
        watch = asyncio.create_task(d._played_watch())
        await speak_segment(d)  # still buffered: dropped
        d.sink.buffer.read(4800)  # playback finished
        for _ in range(10):
            await asyncio.sleep(0.02)
        assert "played" in ws.log
        await speak_segment(d)  # inside the 400 ms hold: dropped
        clock.t += 0.5
        await speak_segment(d)  # the spoken answer: sent
        watch.cancel()
        return ws.log

    log = asyncio.run(go())
    assert log.count("played") == 1 and log.index("played") < log.index("audio")
    assert "audio" not in log[: log.index("played")]
    assert log.count("audio") > 20  # the answer segment did go out


def test_capabilities_are_true_to_the_audio_path(tmp_path: Path) -> None:
    for setting, half, hp in (("no", True, False), ("yes", False, True)):
        d, *_ = make(tmp_path, headphones=setting)
        c = d._hello()["capabilities"]
        assert c["native"] is True and c["half_duplex"] is half and c["headphones"] is hp
        assert c["half_duplex"] or c["headphones"]  # the server needs one of them for voice answers


def test_a_slow_send_ends_with_the_daemon(tmp_path: Path) -> None:
    async def go() -> bool:
        d, *_ = make(tmp_path)
        sending: asyncio.Task[None] = asyncio.create_task(asyncio.sleep(3600))
        d._telling.add(sending)
        d.request_stop()
        await asyncio.wait_for(d.run(), 5)
        return sending.cancelled()

    assert asyncio.run(go())
