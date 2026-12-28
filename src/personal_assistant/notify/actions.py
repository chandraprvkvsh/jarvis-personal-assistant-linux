"""Physical approval prompts: a notification with Approve / Reject buttons (Linux) or a dialog (macOS).

Linux: `notify-send -A approve=Approve -A reject=Reject` waits and prints the chosen action name. Actions need
libnotify 0.8 or newer, so `supports_actions()` looks for `--action` in `notify-send --help` instead of trusting a
version number. macOS: `osascript display dialog` with two buttons and `giving up after 30`; the text is passed as
`argv`, never spliced into the script. Neither runs a shell. The caller refuses the answer while the session is
locked (`ApprovalManager._physical_gate`).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from collections.abc import Callable
from typing import Any, Literal

from personal_assistant.notify import app_name, clean

Runner = Callable[..., Any]
WAIT_S = 30
DIALOG = (
    "on run argv",
    'set r to display dialog (item 2 of argv) with title (item 1 of argv) buttons {"Reject", "Approve"} '
    f'default button "Reject" giving up after {WAIT_S}',
    'if gave up of r then return "timeout"',
    "return button returned of r",
    "end run",
)


def supports_actions(run: Runner = subprocess.run) -> bool:
    try:
        p = run(["notify-send", "--help"], capture_output=True, text=True, timeout=5, check=False)
    except Exception:
        return False
    return "--action" in f"{p.stdout}{p.stderr}"


def notify_send_argv(title: str, body: str) -> list[str]:
    return [
        "notify-send", f"--app-name={app_name()}", "--urgency=normal", f"--expire-time={WAIT_S * 1000}",
        "-A", "approve=Approve", "-A", "reject=Reject", "--", clean(title, 100), clean(body, 400),
    ]  # fmt: skip


def osascript_argv(title: str, body: str) -> list[str]:
    argv = ["osascript"]
    for line in DIALOG:
        argv += ["-e", line]
    return [*argv, "--", clean(title, 100), clean(body, 400)]


Choice = Literal["approve", "reject"]


class ApprovalPrompt:
    def __init__(self, platform: str | None = None, run: Runner = subprocess.run) -> None:
        self.platform = platform or sys.platform
        self._run = run

    def ask(self, title: str, body: str) -> Choice | None:
        """Blocks up to about 35 s; returns the chosen button or None (timeout, dismissed, error)."""
        argv = osascript_argv(title, body) if self.platform == "darwin" else notify_send_argv(title, body)
        try:
            p = self._run(argv, capture_output=True, text=True, timeout=WAIT_S + 5, check=False)
        except Exception:
            return None
        out = str(p.stdout).strip().lower()
        if p.returncode != 0:
            return None
        return "approve" if out == "approve" else "reject" if out == "reject" else None


class NullPrompt:
    def ask(self, title: str, body: str) -> Choice | None:
        return None


def make_prompt(platform: str | None = None) -> ApprovalPrompt | NullPrompt:
    plat = platform or sys.platform
    if plat == "darwin" and shutil.which("osascript"):
        return ApprovalPrompt("darwin")
    if plat.startswith("linux") and shutil.which("notify-send") and supports_actions():
        return ApprovalPrompt("linux")
    return NullPrompt()
