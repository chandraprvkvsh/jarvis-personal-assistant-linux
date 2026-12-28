"""Bounded subprocess helper for the devtools adapters (model-harness, tracefence, jarvis-computer-use-agent).

Fixed argument lists only (never a shell), stdin closed, output capped while it is read (a noisy program is killed, not
buffered), a hard timeout that kills the whole process group, and a scrubber that removes secret-looking environment values
from anything we hand back. Nothing here logs.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import re
import signal
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

REDACTED = "[redacted]"
_SECRET_NAME = re.compile(r"(KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH)", re.I)
_EXTRA_SECRET_NAMES = frozenset({"LLM_API_KEY", "LOCAL_LLM_API_KEY"})
_MIN_SECRET_LEN = 6
_CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u202a-\u202e\u2066-\u2069]")


def secret_values(environ: Mapping[str, str] | None = None) -> list[str]:
    """Values of secret-looking environment variables, longest first (so a prefix cannot leave a tail behind)."""
    env = os.environ if environ is None else environ
    vals = {
        v
        for k, v in env.items()
        if (k in _EXTRA_SECRET_NAMES or _SECRET_NAME.search(k)) and len(v) >= _MIN_SECRET_LEN
    }
    return sorted(vals, key=len, reverse=True)


def scrub(text: str, environ: Mapping[str, str] | None = None) -> str:
    """Remove secret environment values (and control characters) from text that is about to be returned."""
    for v in secret_values(environ):
        text = text.replace(v, REDACTED)
    return _CTRL.sub("", text.replace("\r", "\n"))


def child_env(extra: Mapping[str, str] | None = None, *, keep: Sequence[str] = ()) -> dict[str, str]:
    """A copy of the environment for a child. Secret-looking variables are dropped unless named in `keep` (mh needs the
    LLM_* values it reads itself; they stay in its process and never come back to us)."""
    out = {
        k: v
        for k, v in os.environ.items()
        if k in keep or not (k in _EXTRA_SECRET_NAMES or _SECRET_NAME.search(k))
    }
    out.update(extra or {})
    return out


@dataclass(frozen=True)
class Run:
    code: int
    out: str
    err: str
    timed_out: bool = False
    truncated: bool = False


def resolve_binary(
    explicit: str | None, env_name: str, names: Sequence[str], extra: Sequence[Path] = ()
) -> str | None:
    """An explicit path, else `$env_name`, else PATH, else the extra candidates. Must be an executable regular file."""
    import shutil

    cands: list[str] = []
    for c in (explicit, os.environ.get(env_name, "").strip() or None):
        if c:
            cands.append(c)
    for n in names:
        found = shutil.which(n)
        if found:
            cands.append(found)
    cands.extend(str(p) for p in extra)
    for c in cands:
        p = Path(c).expanduser()
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return None


async def _drain(stream: asyncio.StreamReader | None, cap: int, sink: bytearray, hit: asyncio.Event) -> None:
    if stream is None:
        return
    while True:
        chunk = await stream.read(4096)
        if not chunk:
            return
        room = cap - len(sink)
        if room > 0:
            sink.extend(chunk[:room])
        if len(chunk) > room:
            hit.set()  # keep reading (and discarding) so the pipe closes when the child is killed


def _kill(proc: asyncio.subprocess.Process) -> None:
    with contextlib.suppress(ProcessLookupError, PermissionError):
        os.killpg(proc.pid, signal.SIGKILL)
    with contextlib.suppress(ProcessLookupError):
        proc.kill()


async def run_bounded(
    argv: Sequence[str],
    *,
    env: Mapping[str, str],
    timeout: float,
    max_out: int = 8192,
    max_err: int = 2048,
    cwd: str | None = None,
) -> Run:
    """Run a fixed argument list. stdin is /dev/null, output is capped as it arrives, the group is killed on timeout."""
    proc = await asyncio.create_subprocess_exec(
        *argv,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=dict(env),
        cwd=cwd,
        start_new_session=True,
    )
    out, err = bytearray(), bytearray()
    hit = asyncio.Event()
    readers = [
        asyncio.create_task(_drain(proc.stdout, max_out, out, hit)),
        asyncio.create_task(_drain(proc.stderr, max_err, err, hit)),
    ]
    timed_out = False

    async def _finish() -> None:
        waiter = asyncio.create_task(proc.wait())
        flood = asyncio.create_task(hit.wait())
        try:
            await asyncio.wait({waiter, flood}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            flood.cancel()
            if not waiter.done():
                _kill(proc)
            await waiter

    try:
        await asyncio.wait_for(_finish(), timeout)
    except TimeoutError:
        timed_out = True
        _kill(proc)
        with contextlib.suppress(Exception):
            await asyncio.wait_for(proc.wait(), 2.0)
    finally:
        for t in readers:
            if not t.done():
                try:
                    await asyncio.wait_for(asyncio.shield(t), 0.5)
                except (TimeoutError, asyncio.CancelledError):
                    t.cancel()
        _kill(proc) if proc.returncode is None else None
    code = proc.returncode if proc.returncode is not None else 124
    return Run(
        code=124 if timed_out else code,
        out=bytes(out).decode("utf-8", errors="replace"),
        err=bytes(err).decode("utf-8", errors="replace"),
        timed_out=timed_out,
        truncated=hit.is_set(),
    )
