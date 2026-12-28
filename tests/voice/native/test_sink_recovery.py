"""A dead speaker stream is reopened by the daemon (it used to stay silent until the service restarted)."""

from __future__ import annotations

import asyncio
from pathlib import Path

from .test_daemon import make
from .test_recovery import _spin


def test_dead_output_stream_is_reopened(tmp_path: Path) -> None:
    async def go() -> tuple[bool, bool]:
        d, ws, clock, _ = make(tmp_path)
        d.sink_start()
        d.sink.error = "output stream stopped"  # device removed
        was = d.sink.ok

        async def sleep(s: float) -> None:
            clock.t += s
            await asyncio.sleep(0)

        d._sleep = sleep
        task = asyncio.create_task(d._sink_watch())
        await _spin(lambda: d.sink.ok)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return was, d.sink.ok

    was, now = asyncio.run(go())
    assert not was and now
