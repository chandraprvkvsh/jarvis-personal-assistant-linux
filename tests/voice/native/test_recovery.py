"""Crash and unplug recovery for the voice daemon: web restart, USB mic unplug/replug, long link outage."""

from __future__ import annotations

import asyncio
import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import uvicorn

from personal_assistant.app import create_app
from personal_assistant.contracts.fakes import fake_services
from personal_assistant.security.auth import create_login_token
from personal_assistant.voice.native.source import FakeSource
from personal_assistant.voice.native.wsclient import WsClient

from .fakes import FakeSD
from .test_daemon import Clock, make

USB = {"index": 5, "name": "USB PnP Sound Device: Audio (hw:2,0)", "inputs": 1, "outputs": 0}
BUILTIN = {"index": 1, "name": "HD-Audio Generic: ALC256 Analog", "inputs": 2, "outputs": 2}


class ReplugSD(FakeSD):
    """PortAudio's device list is a snapshot: it only changes after _terminate()/_initialize()."""

    def __init__(self) -> None:
        super().__init__()
        self.visible = [BUILTIN, USB]
        self.live = [BUILTIN, USB]
        self.reinits = 0

    def unplug(self) -> None:
        self.live = [BUILTIN]

    def replug(self) -> None:
        self.live = [BUILTIN, USB]

    def query_devices(self) -> list[dict[str, Any]]:
        return [
            {"name": d["name"], "max_input_channels": d["inputs"], "max_output_channels": d["outputs"]}
            for d in self.visible
        ]

    def _terminate(self) -> None: ...

    def _initialize(self) -> None:
        self.reinits += 1
        self.visible = list(self.live)


def _pad(sd: ReplugSD) -> None:
    # query_devices is indexed by position: keep USB at index 5 by padding
    sd.visible = [
        BUILTIN,
        *[{"index": i, "name": f"pad{i}", "inputs": 0, "outputs": 0} for i in range(2, 5)],
        USB,
    ]
    sd.live = list(sd.visible)


async def _spin(cond: Any, n: int = 400) -> bool:
    for _ in range(n):
        if cond():
            return True
        await asyncio.sleep(0)
    return False


def test_named_mic_missing_never_falls_back_to_the_default_mic(tmp_path: Path) -> None:
    """Unplug the USB PnP mic: do not silently listen on another device; wait for it and use it on replug."""

    async def go() -> tuple[list[Any], bool, str | None]:
        sd = ReplugSD()
        _pad(sd)
        opened: list[Any] = []
        d, ws, clock, _ = make(tmp_path)
        d._sd = sd
        d.input_name = "usb pnp"
        sd.visible = [BUILTIN]  # unplugged before start (PortAudio snapshot already stale)
        sd.live = [BUILTIN]

        def factory(dev: Any) -> FakeSource:
            opened.append(dev)
            return FakeSource()

        d._source_factory = factory

        async def sleep(s: float) -> None:
            clock.t += s
            await asyncio.sleep(0)

        d._sleep = sleep
        task = asyncio.create_task(d._mic_supervisor())
        await _spin(lambda: clock.t > 1005)  # several retry rounds with the mic absent
        none_while_absent = list(opened)
        err = d.last_error
        sd.live = [
            BUILTIN,
            *[{"index": i, "name": f"pad{i}", "inputs": 0, "outputs": 0} for i in range(2, 5)],
            USB,
        ]
        await _spin(lambda: 4 in opened)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert none_while_absent == [], none_while_absent  # never opened the built-in mic
        return opened, d._source_ok, err

    opened, ok, err = asyncio.run(go())
    assert opened == [4] and ok
    assert err is not None  # surfaced while absent


def test_supervisor_refreshes_portaudio_so_a_replugged_device_is_visible(tmp_path: Path) -> None:
    async def go() -> int:
        sd = ReplugSD()
        d, ws, clock, _ = make(tmp_path)
        d._sd = sd
        d.input_name = "usb pnp"
        sd.visible, sd.live = [BUILTIN], [BUILTIN]
        d._source_factory = lambda dev: FakeSource()

        async def sleep(s: float) -> None:
            clock.t += s
            await asyncio.sleep(0)

        d._sleep = sleep
        task = asyncio.create_task(d._mic_supervisor())
        await _spin(lambda: sd.reinits >= 1)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return sd.reinits

    assert asyncio.run(go()) >= 1


def test_long_link_outage_is_announced_once_and_recovery_too(tmp_path: Path) -> None:
    async def go() -> list[str]:
        d, ws, clock, _ = make(tmp_path)

        async def sleep(s: float) -> None:
            clock.t += s
            await asyncio.sleep(0)

        d._sleep = sleep
        ws.connected = False
        task = asyncio.create_task(d._link_watch())
        await _spin(lambda: clock.t > 1000 + 60)
        ws.connected = True
        await _spin(lambda: len(d.notifier.calls) >= 2)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return [b for _, b in d.notifier.calls]

    msgs = asyncio.run(go())
    assert len(msgs) == 2, msgs
    assert "reconnect" in msgs[0].lower() and "back" in msgs[1].lower()


def test_short_restart_is_silent(tmp_path: Path) -> None:
    async def go() -> int:
        d, ws, clock, _ = make(tmp_path)

        async def sleep(s: float) -> None:
            clock.t += s
            if clock.t > 1006:
                ws.connected = True
            await asyncio.sleep(0)

        d._sleep = sleep
        ws.connected = False
        task = asyncio.create_task(d._link_watch())
        await _spin(lambda: clock.t > 1030)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return len(d.notifier.calls)

    assert asyncio.run(go()) == 0


# ---------------------------------------------------------------- web restart (real sockets)
pytestmark_socket = pytest.mark.enable_socket


class Web:
    def __init__(self, port: int) -> None:
        self.port = port
        self.srv: uvicorn.Server | None = None
        self.t: threading.Thread | None = None

    def start(self) -> None:
        cfg = uvicorn.Config(
            create_app(fake_services(), fake=True, auth=True),
            host="127.0.0.1",
            port=self.port,
            log_level="error",
        )
        self.srv = uvicorn.Server(cfg)
        self.t = threading.Thread(target=self.srv.run, daemon=True)
        self.t.start()
        for _ in range(100):
            if self.srv.started:
                return
            time.sleep(0.05)
        raise RuntimeError("web did not start")

    def stop(self) -> None:
        assert self.srv is not None and self.t is not None
        self.srv.should_exit = True
        self.t.join(10)


@pytest.fixture
def web() -> Iterator[Web]:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    w = Web(port)
    w.start()
    yield w
    if w.srv is not None and w.t is not None and w.t.is_alive():
        w.stop()


@pytest.mark.enable_socket
def test_daemon_reconnects_after_the_web_service_restarts(
    web: Web, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The web service restarts: its in-memory sessions are gone. The daemon must log in again and come back by
    itself (no restart of the daemon), and `pa ptt` must work afterwards."""
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    base = f"http://127.0.0.1:{web.port}"

    async def go() -> tuple[bool, bool, bool]:
        d, _, _, _ = make(tmp_path)
        d.ws = WsClient(
            base_url=base,
            token_provider=lambda: create_login_token(kind="voice"),
            hello=d._hello,
            on_event=d._on_event,
            on_audio=d._on_audio,
            on_state=d._on_link,
            sleep=lambda s: asyncio.sleep(min(s, 0.05)),
        )
        d._source_factory = lambda dev: FakeSource()
        run = asyncio.create_task(d.run())
        first = await _spin_t(lambda: d.ws.connected)
        await asyncio.to_thread(web.stop)
        dropped = await _spin_t(lambda: not d.ws.connected)
        await asyncio.to_thread(web.start)
        back = await _spin_t(lambda: d.ws.connected, 15)
        r = await d.ptt("down") if back else {"ok": False}
        d.request_stop()
        await asyncio.wait_for(run, 5)
        return first and dropped, back, bool(r.get("ok"))

    a, b, c = asyncio.run(go())
    assert a, "never connected or never noticed the outage"
    assert b, "daemon did not reconnect after the web service restarted"
    assert c


async def _spin_t(cond: Any, timeout: float = 10.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        await asyncio.sleep(0.05)
    return False


def _unused(_: Clock) -> None: ...
