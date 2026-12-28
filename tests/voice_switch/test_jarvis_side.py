# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Turning Freefall on puts Jarvis in its off state (the pause), and turning Jarvis on stops Freefall. `_want` and a lock
held by the test stand in for Freefall: Jarvis knows nothing else about it."""

from __future__ import annotations

import asyncio
import threading
import time

import pytest
from tests.appshell.conftest import home  # noqa: F401
from tests.appshell.test_launcher import make
from tests.appshell.test_voice_mode import FakeDaemon, conn_factory
from tests.voice.native.test_pause_releases_mic import Mic, _run, _until
from tests.voice.test_ws import HELLO, ORIGIN, URL, client

from personal_assistant import voice_switch as vs
from personal_assistant.appshell import voicemode
from personal_assistant.voice import ws as vws


class Freefall:
    """Turned on; stops (lets its lock go) once Jarvis is turned on, like the real one."""

    def __init__(self) -> None:
        assert vs.turn_on("freefall", 5)
        self.hold = vs.Hold("freefall")
        assert self.hold.take()
        self.stopped = False
        self.thread = threading.Thread(target=self._watch, daemon=True)
        self.thread.start()

    def _watch(self) -> None:
        while vs.wanted() == "freefall":
            time.sleep(0.02)
        self.stopped = True
        self.hold.release()


def test_the_running_voice_service_closes_and_reopens_its_microphone(tmp_path):
    async def body(d, ws, clock, said, opened):
        d._reload = lambda: {"enabled": True}
        watch = asyncio.create_task(d._switch_watch())
        assert await _until(lambda: Mic.live == 1)
        assert vs.running("jarvis")
        ff = await asyncio.to_thread(Freefall)  # returns only when Jarvis has let go
        assert Mic.live == 0 and d.muted and d.phase()[0] == "muted"
        r = await d._control("mute", "off")
        assert r["ok"] is False and Mic.live == 0, "only turning Jarvis on ends this"
        await d._control("reload", None)
        assert d.muted and Mic.live == 0
        assert await asyncio.to_thread(vs.turn_on, "jarvis", 5)
        assert ff.stopped
        assert await _until(lambda: Mic.live == 1) and not d.muted
        watch.cancel()

    _run(tmp_path, body)


def test_the_service_started_while_freefall_is_on_never_opens_the_microphone(tmp_path):
    vs._want("freefall")

    async def body(d, ws, clock, said, opened):
        await asyncio.sleep(0.4)
        assert opened == [] and not vs.running("jarvis")

    _run(tmp_path, body)


def test_an_own_pause_stays_when_freefall_ends(tmp_path):
    async def body(d, ws, clock, said, opened):
        d._reload = lambda: {"enabled": False}
        d.muted = True
        watch = asyncio.create_task(d._switch_watch())
        vs._want("freefall")
        await asyncio.sleep(0.4)
        vs._want("jarvis")
        await asyncio.sleep(0.4)
        assert d.muted and opened == []
        watch.cancel()

    _run(tmp_path, body)


def test_resume_stops_freefall_and_says_so(home):  # noqa: F811
    ff, d = Freefall(), FakeDaemon()
    st = voicemode.read(d, conn_factory)
    assert st["paused"] is True and st["freefall_on"] is True
    assert voicemode.is_paused(conn_factory)
    st = voicemode.set_paused(False, d, conn_factory)
    assert ff.stopped and vs.wanted() == "jarvis"
    assert st["paused"] is False and st["freefall_on"] is False


def test_choosing_a_mode_turns_jarvis_on_too(home):  # noqa: F811
    ff = Freefall()
    voicemode.set_mode("ptt", FakeDaemon(), conn_factory)
    assert ff.stopped


def test_pausing_does_not_start_or_stop_freefall(home):  # noqa: F811
    ff = Freefall()
    voicemode.set_paused(True, FakeDaemon(), conn_factory)
    assert not ff.stopped and vs.wanted() == "freefall"
    vs._want("jarvis")


def test_reminders_stay_silent_notifications(home):  # noqa: F811
    from personal_assistant.announce.service import AnnouncerService

    svc = AnnouncerService.__new__(AnnouncerService)
    svc.conn = conn_factory()
    assert svc._voice_paused() is False
    vs._want("freefall")
    assert svc._voice_paused() is True


def test_a_browser_tab_loses_its_microphone(monkeypatch):
    monkeypatch.setattr(vws, "PAUSE_POLL_S", 0.05)
    c = client()
    with c.websocket_connect(URL, headers=ORIGIN) as w:
        w.send_text(HELLO)
        assert w.receive_json()["type"] == "ready"
        assert vs.running("jarvis")
        ff = Freefall()  # returns only when the tab's session has ended
        got = w.receive_json()
        assert got["code"] == "voice_paused"
    with c.websocket_connect(URL, headers=ORIGIN) as w:
        w.send_text(HELLO)
        assert w.receive_json()["code"] == "voice_paused"
    assert vs.turn_on("jarvis", 5) and ff.stopped


def _end_a_session(held):
    """The server ends the session itself; the tab stays, since a leaving test client cancels the handler."""
    with client().websocket_connect(URL, headers=ORIGIN) as w:
        w.send_text(HELLO)
        assert w.receive_json()["type"] == "ready"
        w.send_text("[]")
        end = time.monotonic() + 5
        while (not held or vs.running("jarvis")) and time.monotonic() < end:
            time.sleep(0.02)


def test_the_switch_is_let_go_only_when_the_tabs_session_has_stopped(monkeypatch):
    """It was let go first, so Freefall could start while this tab's turn was still winding down."""
    from personal_assistant.voice.session import VoiceSessionImpl

    held, stop = [], VoiceSessionImpl.stop

    async def slow_stop(self):
        await stop(self)
        held.append(vs.running("jarvis"))

    monkeypatch.setattr(VoiceSessionImpl, "stop", slow_stop)
    _end_a_session(held)
    assert held == [True] and not vs.running("jarvis")


def test_a_session_that_hangs_does_not_keep_the_switch(monkeypatch):
    """Freefall ends a holder by force after 10 seconds: a stuck recognition must not get Jarvis killed."""
    from personal_assistant.voice.session import VoiceSessionImpl

    held, stop = [], VoiceSessionImpl.stop

    async def stuck_stop(self):
        await asyncio.sleep(0.3)
        held.append(vs.running("jarvis"))
        await stop(self)

    monkeypatch.setattr(VoiceSessionImpl, "stop", stuck_stop)
    monkeypatch.setattr(vws, "RELEASE_LATEST_S", 0.05)
    _end_a_session(held)
    assert held == [False]


def test_opening_jarvis_from_its_icon_turns_it_on(home):  # noqa: F811
    ff = Freefall()
    assert make(home)[0].open() == 0
    assert ff.stopped and vs.wanted() == "jarvis"


def test_the_login_start_turns_jarvis_on_unless_freefall_is_running(home):  # noqa: F811
    ff = Freefall()
    assert make(home)[0].open(background=True) == 0
    assert not ff.stopped and vs.wanted() == "freefall"
    ff.hold.release()  # it crashed, or the user logged out
    assert make(home)[0].open(background=True) == 0
    assert vs.wanted() == "jarvis"


@pytest.mark.parametrize("args", [["mute", "off"], ["enable"]])
def test_the_voice_commands_turn_jarvis_on_too(home, args, monkeypatch):  # noqa: F811
    from personal_assistant.cli import build_parser

    ff = Freefall()
    ns = build_parser().parse_args(["voice", *args])
    ns.func(ns)
    assert ff.stopped


def test_a_fault_does_not_end_the_watch_on_the_switch(tmp_path):
    async def body(d, ws, clock, said, opened):
        faults = []

        def reset(real=d.gate.reset):
            if len(faults) < 2:
                faults.append(1)
                raise RuntimeError("x")
            real()

        assert await _until(lambda: Mic.live == 1)
        d.gate.reset = reset
        watch = asyncio.create_task(d._switch_watch())
        vs._want("freefall")
        assert await _until(lambda: len(faults) == 2 and d.muted and Mic.live == 0)
        vs._want("jarvis")
        assert await _until(lambda: Mic.live == 1 and not d.muted)
        assert not watch.done()
        watch.cancel()

    _run(tmp_path, body)


@pytest.mark.parametrize("on", ["freefall", "jarvis"])
def test_the_microphone_check_asks_the_switch(monkeypatch, capsys, on):
    import sys
    from types import SimpleNamespace

    import numpy as np

    from personal_assistant.voice import bench

    held = []

    def rec(n, **_):
        held.append(vs.running("jarvis"))
        return np.zeros((n, 1), dtype="float32")

    monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(rec=rec, wait=lambda: None))
    stt = SimpleNamespace(transcribe=lambda pcm: SimpleNamespace(text=""))
    monkeypatch.setattr(bench.sel, "load_stt", lambda *a: (stt, None, []))
    vs._want(on)
    rc = bench._mic_check(SimpleNamespace(stt=None), {}, None)
    assert (rc, held) == ((1, []) if on == "freefall" else (0, [True]))
    assert ("Freefall is on" in capsys.readouterr().out) is (on == "freefall")
    assert not vs.running("jarvis")
