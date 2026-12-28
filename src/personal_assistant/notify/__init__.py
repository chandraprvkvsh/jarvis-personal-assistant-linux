"""Notifier implementations: notify-send (Linux) and osascript (macOS), fixed argv, no shell.

`notify` returns True (shown), False (not shown) or None (cannot tell: the command timed out, so the notification may be
on screen already). None is falsy; a caller that sends again must not do so on None.

Text never reaches a shell or AppleScript source: the macOS script reads title and body from `argv`.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from typing import Any, Literal

from personal_assistant.contracts.voice import Notifier

Runner = Callable[..., Any]
_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
MAX_TITLE = 100
MAX_BODY = 400
OSASCRIPT = ("on run argv", "display notification (item 2 of argv) with title (item 1 of argv)", "end run")


def clean(text: str, limit: int) -> str:
    return _CONTROL.sub(" ", text)[:limit]


def app_name() -> str:
    """The name desktop notifications are filed under: the assistant's name (Jarvis unless configured otherwise)."""
    from personal_assistant.config import assistant_name

    return assistant_name()


def notify_send_argv(title: str, body: str, urgency: Literal["low", "normal"]) -> list[str]:
    return ["notify-send", f"--app-name={app_name()}", f"--urgency={urgency}", "--",
            clean(title, MAX_TITLE), clean(body, MAX_BODY)]  # fmt: skip


def osascript_argv(title: str, body: str) -> list[str]:
    argv = ["osascript"]
    for line in OSASCRIPT:
        argv += ["-e", line]
    return [*argv, "--", clean(title, MAX_TITLE), clean(body, MAX_BODY)]


class NotifySend:
    def __init__(self, run: Runner = subprocess.run) -> None:
        self._run = run

    def notify(self, title: str, body: str, *, urgency: Literal["low", "normal"] = "normal") -> bool | None:
        if urgency not in ("low", "normal"):
            urgency = "normal"
        return _run_ok(self._run, notify_send_argv(title, body, urgency))


class OsaScriptNotifier:
    def __init__(self, run: Runner = subprocess.run) -> None:
        self._run = run

    def notify(self, title: str, body: str, *, urgency: Literal["low", "normal"] = "normal") -> bool | None:
        return _run_ok(self._run, osascript_argv(title, body))


def _run_ok(run: Runner, argv: Sequence[str]) -> bool | None:
    try:
        return int(run(list(argv), capture_output=True, timeout=10, check=False).returncode) == 0
    except subprocess.TimeoutExpired:
        return None
    except Exception:
        return False


class NullNotifier:
    def notify(self, title: str, body: str, *, urgency: Literal["low", "normal"] = "normal") -> bool:
        return False


def make_notifier(platform: str | None = None) -> Notifier:
    plat = platform or sys.platform
    if plat == "darwin" and shutil.which("osascript"):
        return OsaScriptNotifier()
    if plat.startswith("linux") and shutil.which("notify-send"):
        return NotifySend()
    return NullNotifier()
