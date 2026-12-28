"""jarvis-computer-use-agent adapter (Linux): open an app or site, switch window, status. It clicks and types on the user's screen.

Fixed argument lists only (never a shell string), stdin closed, output bounded, `--offline` (the deterministic router, no
model call) and `--no-screen` (no screen reading, so no click-by-label). Every caller must pass the approval gate; this
module also refuses while the kill switch is on. A missing binary is reported as `not_installed` with a hint.
The older `adapters/jarvis.py` (JarvisAdapter) is untouched.

UNVERIFIED: what jarvis does with a router phrase it does not know, and its confirmation prompt on EOF. Any non-zero exit
is reported as failed, never retried.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from personal_assistant.adapters._subproc import child_env, resolve_binary, run_bounded, scrub

BIN_ENV = "PA_JARVIS_BIN"
HINT = "jarvis is not installed. Install jarvis-computer-use-agent (see its README) or set PA_JARVIS_BIN to the jarvis program."
MAX_SHOWN = 400
_APP = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 ._+-]{0,59}$")
_SITE = re.compile(r"^(?:https?://)?(?:[a-z0-9-]{1,63}\.)+[a-z]{2,24}(?:/[A-Za-z0-9._~%/-]{0,100})?$", re.I)
_CHAIN = re.compile(r"\b(and|then|plus|also|click|press|tap|type|run|sudo|rm|kill)\b", re.I)


class DeskRefused(Exception):
    """The request was refused before jarvis ran; the message is user-facing."""


def valid_target(name: str, *, site_ok: bool) -> str:
    if not isinstance(name, str):
        raise DeskRefused("give a name")
    t = name.strip()
    if not t or len(t) > 120 or any(ord(c) < 32 or ord(c) == 127 for c in t):
        raise DeskRefused("that name is not valid")
    if t.startswith("-") or ".." in t or "\\" in t:
        raise DeskRefused("that name is not valid")
    if _CHAIN.search(t):
        raise DeskRefused("only one plain app, window or site name at a time")
    if _APP.match(t) or (site_ok and _SITE.match(t)):
        return t
    raise DeskRefused("use a plain app name, window name or site address")


class DeskAdapter:
    def __init__(
        self,
        binary: str | None = None,
        *,
        kill_switch: Callable[[], bool] | None = None,
        timeout: float = 20.0,
    ) -> None:
        self.binary = resolve_binary(binary, BIN_ENV, ("jarvis",))
        self.kill_switch = kill_switch
        self.timeout = timeout

    def available(self) -> bool:
        return self.binary is not None

    def _killed(self) -> bool:
        if self.kill_switch is None:
            return True  # fail closed: no way to read the kill switch means no desktop action
        try:
            return bool(self.kill_switch())
        except Exception:
            return True

    async def _jarvis(self, args: list[str], *, act: bool) -> dict[str, Any]:
        if self.binary is None:
            return {"status": "not_installed", "reason": HINT}
        if act and self._killed():
            return {"status": "refused", "reason": "kill switch is on (or unreadable): no desktop actions"}
        run = await run_bounded(
            [self.binary, *args], env=child_env(), timeout=self.timeout, max_out=8192, max_err=2048
        )
        if run.timed_out:
            return {"status": "failed", "reason": "jarvis did not answer in time"}
        shown = " ".join(scrub(run.out + "\n" + run.err).split())[:MAX_SHOWN]
        if run.truncated:
            return {
                "status": "failed",
                "reason": "jarvis produced too much output and was stopped",
                "output": shown,
            }
        if run.code != 0:
            return {
                "status": "failed",
                "reason": f"jarvis exited with {run.code}",
                "output": shown,
                "code": run.code,
            }
        return {"status": "ok", "output": shown}

    async def open(self, target: str) -> dict[str, Any]:
        t = valid_target(target, site_ok=True)
        return await self._jarvis(["--offline", "--no-screen", "--quiet", "--", f"open {t}"], act=True)

    async def switch_window(self, name: str) -> dict[str, Any]:
        t = valid_target(name, site_ok=False)
        return await self._jarvis(["--offline", "--no-screen", "--quiet", "--", f"switch to {t}"], act=True)

    async def status(self) -> dict[str, Any]:
        """`jarvis doctor` (read-only checks). Reports installed or not; the digest is the lines that flag a problem."""
        res = await self._jarvis(["doctor"], act=False)
        if res["status"] in {"not_installed"}:
            return res
        return {**res, "installed": True}
