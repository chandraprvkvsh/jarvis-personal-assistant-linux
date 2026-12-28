from __future__ import annotations

import builtins
import sys
from typing import Any

import pytest

from personal_assistant.voice.native import devices as dv
from personal_assistant.voice.native.wake import WakeBudget, fuzzy_wake_filter, levenshtein

INFO = (
    "Server String: /run/user/1000/pulse/native\nDefault Sink: alsa_output.pci-0000_05_00.6.analog-stereo\n"
)
SINKS = """Sink #52
\tName: alsa_output.pci-0000_05_00.6.analog-stereo
\tActive Port: analog-output-speaker
\tProperties:
\t\tdevice.form_factor = "internal"
Sink #60
\tName: alsa_output.usb-headset
\tActive Port: analog-output-headphones
"""


def test_pick_device_by_substring_with_default_fallback() -> None:
    devs = [
        {"index": 0, "name": "HDA Intel PCH: ALC (hw:0,0)", "inputs": 2, "outputs": 2},
        {"index": 4, "name": "Blue Yeti Microphone", "inputs": 2, "outputs": 0},
    ]
    assert dv.pick_device(devs, "yeti", kind="inputs") == 4
    assert dv.pick_device(devs, "yeti", kind="outputs") is None  # not an output: default
    assert dv.pick_device(devs, "nothing", kind="inputs") is None
    assert dv.pick_device(devs, None, kind="inputs") is None


def runner(sinks: str, info: str = INFO) -> Any:
    def run(argv: Any) -> str:
        return info if list(argv)[1] == "info" else sinks

    return run


def test_headphones_speaker_is_false() -> None:
    assert dv.detect_headphones(runner(SINKS), which=lambda _: "/bin/pactl") is False


def test_headphones_port_is_true() -> None:
    info = INFO.replace("alsa_output.pci-0000_05_00.6.analog-stereo", "alsa_output.usb-headset")
    assert dv.detect_headphones(runner(SINKS, info), which=lambda _: "/bin/pactl") is True


def test_bluetooth_speaker_is_not_headphones() -> None:
    """The Bluetooth soundbar reports a 'headset' profile/port too; it must stay half-duplex."""
    info = "Default Sink: bluez_output.AA_BB.1\n"
    sinks = (
        "Sink #9\n\tName: bluez_output.AA_BB.1\n\tActive Port: headset-output\n"
        '\tProperties:\n\t\tdevice.bus = "bluetooth"\n\t\tdevice.form_factor = "speaker"\n'
    )
    assert dv.detect_headphones(runner(sinks, info), which=lambda _: "/bin/pactl") is False
    no_ff = "Sink #9\n\tName: bluez_output.AA_BB.1\n\tActive Port: headset-output\n"
    assert (
        dv.detect_headphones(runner(no_ff, info), which=lambda _: "/bin/pactl") is False
    )  # unknown => speakers


def test_a_bluetooth_soundbar_that_says_headset_is_not_headphones() -> None:
    info = "Default Sink: bluez_output.AA_BB.1\n"
    for name, want in (("pT Soundbar", False), ("JBL Speaker", False), ("WH-1000XM4", True)):
        sinks = (
            f"Sink #9\n\tName: bluez_output.AA_BB.1\n\tDescription: {name}\n"
            '\tProperties:\n\t\tdevice.bus = "bluetooth"\n\t\tdevice.form_factor = "headset"\n'
        )
        assert dv.detect_headphones(runner(sinks, info), which=lambda _: "/bin/pactl") is want


def test_bluetooth_headset_form_factor_is_headphones() -> None:
    info = "Default Sink: bluez_output.CC_DD.1\n"
    for ff in ("headset", "headphone"):
        sinks = f'Sink #9\n\tName: bluez_output.CC_DD.1\n\tProperties:\n\t\tdevice.form_factor = "{ff}"\n'
        assert dv.detect_headphones(runner(sinks, info), which=lambda _: "/bin/pactl") is True


def test_pactl_events_without_pactl_ends_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    monkeypatch.setattr("personal_assistant.voice.native.devices.shutil.which", lambda _: None)

    async def go() -> list[str]:
        return [x async for x in dv.pactl_events()]

    assert asyncio.run(go()) == []


def test_headphones_unknown_without_pactl_or_on_error() -> None:
    assert dv.detect_headphones(which=lambda _: None) is None

    def boom(argv: Any) -> str:
        raise OSError("x")

    assert dv.detect_headphones(boom, which=lambda _: "/bin/pactl") is None


def test_missing_sounddevice_gives_exact_hint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "sounddevice", raising=False)
    real = builtins.__import__

    def fake_import(name: str, *a: Any, **k: Any) -> Any:
        if name == "sounddevice":
            raise ImportError("no module")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(dv.AudioDepError, match=r"native-audio"):
        dv.import_sounddevice()

    def portaudio(name: str, *a: Any, **k: Any) -> Any:
        if name == "sounddevice":
            raise OSError("PortAudio library not found")
        return real(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", portaudio)
    monkeypatch.setattr(sys, "platform", "linux")
    with pytest.raises(dv.AudioDepError, match=r"sudo apt install libportaudio2"):
        dv.import_sounddevice()


def test_fuzzy_wake() -> None:
    assert fuzzy_wake_filter("Hey Nova, what time is it", "hey nova") == "what time is it"
    assert fuzzy_wake_filter("hey novo what time is it", "hey nova") == "what time is it"
    assert fuzzy_wake_filter("hay nova what's up", "hey nova") == "what's up"
    assert fuzzy_wake_filter("did you see the news", "hey nova") is None
    assert fuzzy_wake_filter("hey", "hey nova") is None
    assert levenshtein("kitten", "sitting") == 3


def test_wake_budget_pauses_after_12_per_minute_then_resumes() -> None:
    t = [0.0]
    b = WakeBudget(clock=lambda: t[0])
    tripped = []
    for _ in range(12):
        tripped.append(b.record())
        t[0] += 1
    assert not any(tripped) and not b.paused()
    assert b.record() is True and b.paused()
    t[0] += 299
    assert b.paused()
    t[0] += 2
    assert not b.paused() and b.resumed() and not b.resumed()


def test_wake_budget_slow_rate_never_trips() -> None:
    t = [0.0]
    b = WakeBudget(clock=lambda: t[0])
    for _ in range(100):
        assert b.record() is False
        t[0] += 6  # 10 per minute
