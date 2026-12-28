# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""redos-3, 4, 6, 7, 8, 9: the linear rewrites keep their answers on ordinary input and stay fast on hostile input."""

from __future__ import annotations

import time

import pytest

from personal_assistant.agent import briefing, crisis
from personal_assistant.announce import text as announce_text
from personal_assistant.coexist import hotkey
from personal_assistant.security import logredact
from personal_assistant.voice.native import devices

N = 50_000


def _fast(fn, *args, limit=0.5):
    t = time.perf_counter()
    fn(*args)
    return time.perf_counter() - t < limit


def test_redos3_days_in():
    assert briefing._days_in("only 12 days left") == 12
    assert briefing._days_in("no number here") == 9999
    assert _fast(briefing._days_in, "1" * N + "x")


def test_redos4_ambiguous_medical_window():
    assert crisis._ambiguous_medical("and she fainted")
    assert crisis._ambiguous_medical("my mom fainted at home")
    assert not crisis._ambiguous_medical("the server fainted")  # a tech subject
    assert _fast(crisis._ambiguous_medical, " " * N + "fainted")


def test_redos6_email():
    assert announce_text._EMAIL.search("write to a.b+c@mail.example.co.uk today")
    assert not announce_text._EMAIL.search("not an address @ all")
    assert _fast(announce_text._EMAIL.search, "a" * N + "@" + "b" * N)
    assert _fast(announce_text._EMAIL.search, ("a@b." * (N // 4)) + "!")


def test_redos7_hotkey_token():
    assert hotkey.normalise("<Super><Alt>space") == hotkey.normalise("<Alt><Super>Space") == "alt+super+space"
    assert _fast(hotkey.normalise, "<" * N)


@pytest.mark.parametrize(
    "line,secret",
    [("GET /auth?t=SECRET1 HTTP/1.1", "SECRET1"), ("GET /x?a=1&k=SECRET2 HTTP/1.1", "SECRET2"),
     ("GET /" + "p" * 2000 + "/auth?t=SECRET3", "SECRET3")],
)  # fmt: skip
def test_redos8_logredact_still_redacts(line, secret):
    assert secret not in logredact.redact(line)


def test_redos8_logredact_is_fast():
    assert _fast(logredact.redact, "a" * N + " ?")
    assert _fast(logredact.redact, ("ab" * N) + "?" + "c" * 10)


def test_redos9_active_port():
    sinks = "Sink #1\n\tName: alsa_output.analog\n\tActive Port: analog-output-headphones\n"
    assert devices.parse_sink_is_headphones(sinks, "alsa_output.analog")
    assert not devices.parse_sink_is_headphones(sinks.replace("headphones", "speaker"), "alsa_output.analog")
    hostile = "Sink #1\n\tName: x\n" + " " * N + "\n" * N
    assert _fast(devices.parse_sink_is_headphones, hostile, "x")
