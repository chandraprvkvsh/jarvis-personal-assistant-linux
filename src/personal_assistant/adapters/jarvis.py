"""jarvis-computer-use-agent wrapper: one tool, fixed argument list, no terminal input (stdin closed), bounded output.

UNVERIFIED: what Jarvis does when its confirmation prompt gets EOF. We treat any non-zero exit as refused.
"""

from __future__ import annotations

import asyncio
import shutil

MAX_OUT = 8192


def find_binary() -> str | None:
    """The jarvis-computer-use-agent command, or None. `pa switchover` installs the app launcher under the same name: that one opens the
    window and is never given desktop commands."""
    path = shutil.which("jarvis")
    if path is None:
        return None
    try:
        with open(path, "rb") as f:
            ours = b"managed-by: pa switchover" in f.read(512)
    except OSError:
        return None  # cannot tell which one it is: do not offer it
    return None if ours else path


class JarvisAdapter:
    def __init__(self, binary: str | None = None) -> None:
        self.binary = binary or find_binary()

    def available(self) -> bool:
        return self.binary is not None

    async def _exec(self, args: list[str], timeout: float) -> tuple[int, str]:
        if not self.binary:
            raise RuntimeError("jarvis is not installed")
        proc = await asyncio.create_subprocess_exec(
            self.binary,
            *args,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), timeout)
        except TimeoutError:
            proc.kill()
            await proc.wait()
            return 124, "timed out"
        return proc.returncode or 0, out[:MAX_OUT].decode("utf-8", errors="replace")

    async def preview(self, text: str) -> str:
        code, out = await self._exec(["--offline", "--dry-run", "--", text], 20.0)
        return out.strip() if code == 0 and out.strip() else "planner-dependent; Jarvis will decide"

    async def run(self, text: str) -> dict[str, object]:
        code, out = await self._exec(["--no-screen", "--quiet", "--", text], 120.0)
        if code != 0:
            raise RuntimeError(f"jarvis exited with {code}")
        return {"output": out.strip()}
