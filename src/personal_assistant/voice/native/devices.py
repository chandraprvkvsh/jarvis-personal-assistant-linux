"""Device enumeration and selection, headphone detection (pactl text output), PortAudio detection."""

from __future__ import annotations

import asyncio
import re
import shutil
import subprocess
import sys
from collections.abc import AsyncIterator, Callable, Sequence
from typing import Any

APT_HINT = "sudo apt install libportaudio2"
BREW_HINT = "pip install sounddevice  (macOS wheels bundle PortAudio)"
EXTRA_HINT = "pip install 'personal-assistant[native-audio]'"
# PortAudio loads but cannot reach PipeWire/PulseAudio (no session yet, a service started before the sound
# server, a shell without XDG_RUNTIME_DIR). sounddevice raises its own PortAudioError at import, not OSError.
SOUND_SERVER_HINT = "start a desktop session, or check PipeWire/PulseAudio with: systemctl --user status pipewire pipewire-pulse"


def sound_server_down(exc: BaseException) -> bool:
    """True for sounddevice.PortAudioError (matched by name: the module itself failed to import)."""
    return type(exc).__name__ == "PortAudioError"


class AudioDepError(RuntimeError):
    """sounddevice or PortAudio missing; the message holds the exact fix."""


def import_sounddevice() -> Any:
    try:
        import sounddevice as sd  # type: ignore[import-not-found,import-untyped,unused-ignore]
    except ImportError as e:
        raise AudioDepError(f"sounddevice is not installed. Fix: {EXTRA_HINT}") from e
    except OSError as e:  # "PortAudio library not found"
        hint = APT_HINT if sys.platform.startswith("linux") else BREW_HINT
        raise AudioDepError(f"PortAudio system library is missing ({e}). Fix: {hint}") from e
    except Exception as e:
        if not sound_server_down(e):
            raise
        raise AudioDepError(
            f"the sound server is not reachable, so no microphone or speaker can be opened. Fix: {SOUND_SERVER_HINT}"
        ) from e
    return sd


def list_devices(sd: Any) -> list[dict[str, Any]]:
    out = []
    for i, d in enumerate(sd.query_devices()):
        out.append(
            {
                "index": i,
                "name": str(d["name"]),
                "inputs": int(d["max_input_channels"]),
                "outputs": int(d["max_output_channels"]),
            }
        )
    return out


def pick_device(devices: Sequence[dict[str, Any]], substring: str | None, *, kind: str) -> int | None:
    """Index of the first device whose name contains `substring` (case-insensitive) with channels of `kind`
    ('inputs' or 'outputs'); None means the system default."""
    if not substring:
        return None
    s = substring.lower()
    for d in devices:
        if d[kind] > 0 and s in d["name"].lower():
            return int(d["index"])
    return None


# ---- headphone detection (pactl text output; the JSON format is not relied on) -------------------
Runner = Callable[[Sequence[str]], str]


def _pactl(argv: Sequence[str]) -> str:
    return subprocess.run(  # noqa: S603
        list(argv), capture_output=True, text=True, timeout=5, check=True
    ).stdout


_FORM_HEAD = {"headphone", "headphones", "headset", "hands-free", "handsfree"}
_FORM = re.compile(r"device\.form[_-]factor\s*=\s*\"([^\"]*)\"", re.I)
# a name that says loudspeaker beats the form factor: the "pT Soundbar" says "headset"
_LOUD_NAME = re.compile(
    r"^[ \t]*Description:.*\b(?:sound ?bar|loud ?speakers?|speakers?|boombox|home ?theat(?:er|re))\b",
    re.I | re.M,
)
_BUS_BT = re.compile(r"device\.bus\s*=\s*\"bluetooth\"", re.I)


def parse_default_sink(info: str) -> str | None:
    m = re.search(r"^Default Sink:\s*(\S+)", info, re.M)
    return m.group(1) if m else None


def parse_sink_is_headphones(sinks: str, name: str) -> bool:
    """`pactl list sinks` text: find the block for `name`. Headphones only when its form factor says headphone or
    headset, or (non-Bluetooth) its active port is a headphone jack. A Bluetooth sink without such a form factor
    is a speaker or soundbar (it reports a 'headset' profile too), so it counts as speakers. Unknown => False."""
    blocks = re.split(r"^Sink #\d+\s*$", sinks, flags=re.M)
    for b in blocks:
        if not re.search(rf"^\s*Name:\s*{re.escape(name)}\s*$", b, re.M):
            continue
        if (name.startswith("bluez") or _BUS_BT.search(b)) and _LOUD_NAME.search(b):
            return False
        ff = _FORM.search(b)
        if ff and ff.group(1).lower() in _FORM_HEAD:
            return True
        if name.startswith("bluez") or _BUS_BT.search(b):
            return False
        ap = re.search(
            r"^[ \t]*+Active Port:[ \t]*(.+)$", b, re.M
        )  # linear (redos-9): no newline-crossing \s*
        return bool(ap and "headphone" in ap.group(1).lower())
    return False


async def pactl_events() -> AsyncIterator[str]:
    """Lines of `pactl subscribe` (device/server changes), for event-driven hot-plug detection. Ends when pactl
    is missing or exits; the caller then falls back to gentle polling."""
    if shutil.which("pactl") is None:
        return
    try:
        proc = await asyncio.create_subprocess_exec(
            "pactl", "subscribe", stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL
        )
    except OSError:
        return
    try:
        assert proc.stdout is not None
        async for raw in proc.stdout:
            line = raw.decode("utf-8", "replace").strip()
            if re.search(r"on (sink|card|server|source)\b", line):
                yield line
    finally:
        if proc.returncode is None:
            proc.terminate()


def detect_headphones(run: Runner = _pactl, which: Callable[[str], str | None] = shutil.which) -> bool | None:
    """True/False, or None when it cannot be determined (no pactl, or it failed): the caller treats None as
    speakers, the safe choice (mic gated while speaking)."""
    if which("pactl") is None:
        return None
    try:
        sink = parse_default_sink(run(["pactl", "info"]))
        if not sink:
            return None
        return parse_sink_is_headphones(run(["pactl", "list", "sinks"]), sink)
    except Exception:
        return None
