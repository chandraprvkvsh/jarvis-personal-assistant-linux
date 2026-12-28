"""systemctl --user behind one narrow door.

`Systemctl` is what the rest of the package talks to; tests pass a fake. `Guarded` is the only way a changing verb
(disable, enable, start, stop, daemon-reload) is ever sent: it refuses any unit that is on the never-touch list or not
on the allow-list (RETIRE_UNITS + jarvis.service), before the inner object is called.
"""

from __future__ import annotations

import subprocess
from typing import Protocol

from personal_assistant.switchover.model import JARVIS_UNIT, RETIRE_UNITS, Refused, is_never

ALLOWED_UNITS = frozenset(RETIRE_UNITS) | {JARVIS_UNIT}


_ENABLED_WORDS = frozenset({
    "enabled", "enabled-runtime", "linked", "linked-runtime", "alias", "masked", "masked-runtime", "static",
    "indirect", "disabled", "generated", "transient", "bad", "not-found", "unknown",
})  # fmt: skip


class Systemctl(Protocol):
    def query(self, verb: str, unit: str) -> str:
        """`is-enabled` / `is-active`: the first word systemctl prints, or "unknown"."""

    def change(self, args: list[str]) -> tuple[int, str]:
        """A changing command, e.g. ["disable", "--now", unit]: (exit code, short output)."""


class RealSystemctl:
    def __init__(self, exe: str = "systemctl") -> None:
        self.exe = exe

    def _run(self, args: list[str], timeout: float) -> tuple[int, str]:
        try:
            r = subprocess.run([self.exe, "--user", *args], capture_output=True, text=True, timeout=timeout)  # noqa: S603
        except (OSError, subprocess.TimeoutExpired) as e:
            return 127, type(e).__name__
        return r.returncode, (r.stdout + r.stderr).strip()

    def query(self, verb: str, unit: str) -> str:
        if verb not in ("is-enabled", "is-active"):
            raise Refused(f"{verb}: not a read-only systemctl verb")
        rc, out = self._run([verb, unit], 10)
        if rc == 127:
            return "unknown"
        word = (out.splitlines() or ["unknown"])[0].split()[0] if out else "unknown"
        if verb == "is-enabled" and word not in _ENABLED_WORDS:
            return "not-found"  # older systemd prints "Failed to get unit file state ..." for a missing unit
        return word

    def change(self, args: list[str]) -> tuple[int, str]:
        return self._run(args, 120)


class NoSystemctl:
    """`--root` without `--systemctl`: a sandbox home must never drive the real session's units."""

    def query(self, verb: str, unit: str) -> str:
        return "unknown"

    def change(self, args: list[str]) -> tuple[int, str]:
        raise Refused("no systemctl for this root (pass --systemctl with --root)")


class Guarded:
    def __init__(self, inner: Systemctl, allowed: frozenset[str] = ALLOWED_UNITS) -> None:
        self.inner = inner
        self.allowed = frozenset(allowed) & ALLOWED_UNITS  # a caller can shrink the list, never grow it

    def check(self, unit: str) -> None:
        if is_never(unit):
            raise Refused(f"{unit}: on the never-touch list (ydotool, Vocalinux)")
        if unit not in self.allowed:
            raise Refused(f"{unit}: not on the switch-over allow-list")

    def _do(self, args: list[str]) -> None:
        rc, out = self.inner.change(args)
        if rc != 0:
            raise Refused(f"systemctl --user {' '.join(args)} failed ({rc}): {' '.join(out.split())[:200]}")

    def disable_now(self, unit: str) -> None:
        self.check(unit)
        self._do(["disable", "--now", unit])

    def stop(self, unit: str) -> None:
        self.check(unit)
        self._do(["stop", unit])

    def enable(self, unit: str, *, now: bool = False) -> None:
        self.check(unit)
        self._do(["enable", unit])
        if now:  # --no-block: jarvis.service is Type=notify and may take minutes to report ready
            self._do(["start", "--no-block", unit])

    def start(self, unit: str) -> None:
        self.check(unit)
        self._do(["start", unit])

    def disable(self, unit: str) -> None:
        self.check(unit)
        self._do(["disable", unit])

    def daemon_reload(self) -> None:
        self._do(["daemon-reload"])
