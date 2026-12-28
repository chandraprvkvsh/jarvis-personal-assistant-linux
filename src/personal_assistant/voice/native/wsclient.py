"""WsClient: login with the one-time token, then /ws/voice with reconnect backoff 1, 2, 4 ... 30 s."""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any

import httpx

from personal_assistant import ports

log = logging.getLogger("pa.voice")

COOKIE = "pa_session"
BACKOFF_MAX = 30.0


def conversation_id(now: datetime.datetime | None = None) -> str:
    """One conversation per local day for the daemon (not a single ever-growing one)."""
    return "voice-" + (now or datetime.datetime.now()).strftime("%Y-%m-%d")


def backoff_delays(first: float = 1.0, cap: float = BACKOFF_MAX) -> Callable[[], float]:
    d = first / 2

    def nxt() -> float:
        nonlocal d
        d = min(d * 2, cap)
        return d

    return nxt


async def login(
    base_url: str, token: str, *, client: httpx.AsyncClient | None = None, kind: str = "voice"
) -> str | None:
    """GET /auth?t= -> pa_session cookie value. None when the server has no auth (404, fake mode)."""
    own = client is None
    c = client or httpx.AsyncClient(timeout=10.0)
    try:
        r = await c.get(
            f"{base_url}/auth",
            params={"t": token, "k": kind},
            headers={"Origin": ports.assistant_url()},
            follow_redirects=False,
        )
        if r.status_code == 404:
            return None
        cookie = r.cookies.get(COOKIE)
        if r.status_code not in (200, 303) or not cookie:
            raise PermissionError(f"login refused (HTTP {r.status_code})")
        return str(cookie)
    finally:
        if own:
            await c.aclose()


class WsClient:
    def __init__(
        self,
        *,
        base_url: str,
        token_provider: Callable[[], str],
        hello: Callable[[], dict[str, Any]],
        on_event: Callable[[dict[str, Any]], Awaitable[None]],
        on_audio: Callable[[bytes], None],
        on_state: Callable[[bool, str | None], None] = lambda connected, err: None,
        connect: Callable[..., Any] | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._token = token_provider
        self._hello = hello
        self._on_event = on_event
        self._on_audio = on_audio
        self._on_state = on_state
        self._connect = connect
        self._sleep = sleep
        self._ws: Any = None
        self.ready = False
        self._stop = False
        self.last_error: str | None = None
        self._cookie: str | None = (
            None  # the 12 h session is reused across reconnects; no new token per retry
        )

    @property
    def connected(self) -> bool:
        return self._ws is not None and self.ready

    async def send_json(self, obj: dict[str, Any]) -> bool:
        ws = self._ws
        if ws is None:
            return False
        try:
            await ws.send(json.dumps(obj))
            return True
        except Exception:
            return False

    async def send_audio(self, data: bytes) -> bool:
        ws = self._ws
        if ws is None or not self.ready:
            return False
        try:
            await ws.send(data)
            return True
        except Exception:
            return False

    async def stop(self) -> None:
        self._stop = True
        ws = self._ws
        if ws is not None:
            with contextlib.suppress(Exception):
                await ws.close()

    async def run(self) -> None:
        nxt = backoff_delays()
        while not self._stop:
            try:
                await self._session()
                nxt = backoff_delays()  # a session that got ready resets the backoff
            except asyncio.CancelledError:
                raise
            except Exception as e:  # network, auth, protocol: report and retry
                if type(e).__name__ in ("InvalidStatus", "InvalidHandshake") or "1008" in str(e):
                    self._cookie = None  # refused: the session expired or the server restarted, log in again
                self.last_error = f"{type(e).__name__}: {str(e)[:120]}"
                log.warning("voice link down: %s", self.last_error)
            finally:
                self._ws = None
                self.ready = False
                self._on_state(False, self.last_error)
            if self._stop:
                break
            await self._sleep(nxt())

    async def _session(self) -> None:
        cookie = self._cookie
        if cookie is None:
            cookie = self._cookie = await login(self.base_url, self._token())
        headers = {"Origin": ports.assistant_url()}
        if cookie:
            headers["Cookie"] = f"{COOKIE}={cookie}"
        connect = self._connect
        if connect is None:
            import websockets

            connect = websockets.connect
        url = self.base_url.replace("http://", "ws://", 1).replace("https://", "wss://", 1) + "/ws/voice"
        async with connect(url, additional_headers=headers, max_size=1 << 20, ping_interval=20) as ws:
            self._ws = ws
            await ws.send(
                json.dumps(
                    {
                        "type": "hello",
                        "sample_rate": 16000,
                        "conversation_id": conversation_id(),
                        **self._hello(),
                    }
                )
            )
            async for msg in ws:
                if isinstance(msg, bytes):
                    try:
                        self._on_audio(msg)
                    except Exception as e:
                        log.warning("bad audio frame ignored: %s", type(e).__name__)
                    continue
                try:
                    ev = json.loads(msg)
                except (ValueError, RecursionError):
                    continue
                if isinstance(ev, dict):
                    if ev.get("type") == "ready":
                        self.ready = True
                        self.last_error = None
                        self._on_state(True, None)
                    try:
                        await self._on_event(ev)
                    except Exception as e:  # one bad event must not cost the link (and the running turn)
                        log.warning("voice event %.40r failed: %s", ev.get("type"), type(e).__name__)
        self.ready = False
