# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Pause and resume on a busy or hot computer: progress is said, and a slow voice service is not "not running"."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from personal_assistant.appshell import voicemode
from personal_assistant.voice.native import control, daemon

from .test_voice_mode import FakeDaemon, conn_factory


def test_a_slow_voice_service_is_busy_not_stopped(monkeypatch):
    seen = []

    def slow(cmd, arg=None, *, timeout):
        seen.append(timeout)
        raise TimeoutError

    monkeypatch.setattr(control, "request", slow)
    assert voicemode._request("status")["busy"] is True
    assert voicemode._request("mute", "on")["busy"] is True
    assert seen == [1.5, 5.0]


def test_a_pause_still_reaches_a_busy_voice_service(home):
    class Busy(FakeDaemon):
        def __call__(self, cmd, arg=None):
            if cmd == "status":
                return {"ok": False, "busy": True}
            return super().__call__(cmd, arg)

    d = Busy()
    st = voicemode.set_paused(True, d, conn_factory)
    assert d.muted and [n["code"] for n in st["notes"]] == ["busy"]


def test_a_busy_voice_service_that_does_not_mute_is_reported(home):
    def busy(cmd, arg=None):
        return {"ok": False, "busy": True}

    with pytest.raises(voicemode.ModeError, match="not confirmed: the microphone may still be open"):
        voicemode.set_paused(True, busy, conn_factory)
    assert voicemode.is_paused(conn_factory)
    with pytest.raises(voicemode.ModeError, match="not confirmed: the microphone may open shortly"):
        voicemode.set_paused(False, busy, conn_factory)


class BusyStatus(FakeDaemon):
    """Too slow for a status read, but it carries out what it is told."""

    def __call__(self, cmd, arg=None):
        r = super().__call__(cmd, arg)
        return {"ok": False, "busy": True, "error": "busy"} if cmd == "status" else r


def test_the_muted_mode_reaches_a_busy_voice_service(home):
    d = BusyStatus()
    assert voicemode.set_mode("muted", d, conn_factory)["message"] == "Muted."
    assert d.muted and voicemode.is_paused(conn_factory)


def test_a_mode_change_reaches_a_busy_voice_service(home):
    d = BusyStatus(muted=True)
    st = voicemode.set_mode("ptt", d, conn_factory)
    assert not d.muted and "when the voice service starts" not in st["message"]


def test_a_mute_that_times_out_is_saved_and_not_called_a_failure(home):
    with pytest.raises(
        voicemode.ModeError, match="Saved, but not confirmed: the microphone may still be open"
    ):
        voicemode.set_mode("muted", lambda cmd, arg=None: {"ok": False, "busy": True}, conn_factory)
    assert voicemode.is_paused(conn_factory)


def test_a_resume_with_a_busy_status_does_not_say_not_running(home):
    d = BusyStatus(muted=True)
    st = voicemode.set_paused(False, d, conn_factory)
    assert not d.muted and "is busy" in st["message"] and "not running" not in st["message"]


def test_a_failed_status_read_does_not_stop_a_pause(home):
    class Odd(FakeDaemon):
        def __call__(self, cmd, arg=None):
            r = super().__call__(cmd, arg)
            return {"ok": False, "error": "KeyError"} if cmd == "status" else r

    d = Odd()
    voicemode.set_paused(True, d, conn_factory)
    assert d.muted


def test_an_unusable_database_does_not_stop_a_mute(home):
    def broken():
        raise OSError("locked")

    for mute in (voicemode.set_paused, voicemode.set_mode):
        d = FakeDaemon()
        with pytest.raises(voicemode.ModeError, match="microphone is off now"):
            mute(True if mute is voicemode.set_paused else "muted", d, broken)
        assert d.muted


def test_the_hotkey_still_reaches_muted_when_the_service_is_busy(home):
    d = BusyStatus()
    voicemode.set_mode("ptt", d, conn_factory)
    assert voicemode.next_mode(voicemode.cycle_from(voicemode.read(d, conn_factory))) == "muted"


def test_resume_says_that_hands_free_waits_for_the_computer_to_cool(home):
    class Hot(FakeDaemon):
        def __call__(self, cmd, arg=None):
            r = super().__call__(cmd, arg)
            return {**r, "mode": "handsfree", "heat_paused": True} if cmd == "status" else r

    st = voicemode.set_paused(False, Hot(), conn_factory)
    assert "cooled" in st["message"]


def test_progress_is_said_while_freefall_stops(home, monkeypatch):
    monkeypatch.setattr(voicemode, "_freefall_running", lambda: True)
    lines: list[str] = []
    voicemode.set_paused(False, FakeDaemon(), conn_factory, progress=lines.append)
    assert lines == ["Stopping Freefall...", "Saved. Telling the voice service..."]


async def _slow_server():
    await asyncio.sleep(60)


def test_a_slow_server_does_not_hold_up_a_pause(monkeypatch):
    monkeypatch.setattr(daemon, "TOLD_WAIT_S", 0.01)

    async def go():
        stub = SimpleNamespace(_telling=set(), _tell_server=_slow_server)
        await asyncio.wait_for(daemon.VoiceDaemon._told_paused(stub), 1.0)
        (task,) = stub._telling
        assert not task.done()  # still sending: never cancelled half way
        task.cancel()

    asyncio.run(go())
