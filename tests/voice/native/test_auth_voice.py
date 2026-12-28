"""The voice daemon has its own login token and its own failure counter (it must never burn `pa open`)."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import pytest

from personal_assistant.security import auth
from personal_assistant.voice.native.wsclient import WsClient


@pytest.fixture(autouse=True)
def _state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))


def test_voice_token_does_not_overwrite_the_browser_token() -> None:
    browser = auth.create_login_token()
    voice = auth.create_login_token(kind="voice")
    assert auth.token_path() != auth.token_path("voice") and browser != voice
    s = auth.SessionStore()
    assert s.consume_login_token(voice, kind="voice") is not None
    assert s.consume_login_token(browser) is not None  # still valid


def test_tokens_are_not_interchangeable() -> None:
    browser = auth.create_login_token()
    voice = auth.create_login_token(kind="voice")
    s = auth.SessionStore()
    assert s.consume_login_token(browser, kind="voice") is None
    assert s.consume_login_token(voice) is None
    assert s.consume_login_token(voice, kind="../x") is None


def test_voice_failures_do_not_lock_out_the_browser() -> None:
    s = auth.SessionStore()
    t0 = time.time()
    voice = auth.create_login_token(kind="voice")
    for _ in range(auth.MAX_LOGIN_FAILURES):
        s.consume_login_token("bad", now=t0, kind="voice")
    browser = auth.create_login_token()
    assert s.consume_login_token(browser, now=t0 + 1) is not None  # browser unaffected
    assert s.consume_login_token(voice, now=t0 + 1, kind="voice") is None  # voice locked
    assert s.consume_login_token(voice, now=t0 + auth.LOCKOUT_S + 1, kind="voice") is not None


def test_reconnect_reuses_the_session_instead_of_minting_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    minted: list[int] = []

    async def fake_login(base_url: str, token: str, **kw: Any) -> str:
        return "cookie"

    monkeypatch.setattr("personal_assistant.voice.native.wsclient.login", fake_login)

    class Conn:
        def __init__(self, fail: bool) -> None:
            self.fail = fail

        async def __aenter__(self) -> Any:
            if self.fail:
                raise OSError("down")
            return self

        async def __aexit__(self, *a: Any) -> None: ...

        async def send(self, m: Any) -> None: ...

        def __aiter__(self) -> Any:
            return self

        async def __anext__(self) -> Any:
            raise StopAsyncIteration

    n = {"c": 0}

    def connect(url: str, **kw: Any) -> Conn:
        n["c"] += 1
        return Conn(fail=n["c"] < 3)

    async def go() -> None:
        c = WsClient(
            base_url="http://x",
            token_provider=lambda: minted.append(1) or "t",  # type: ignore[func-returns-value]
            hello=dict,
            on_event=lambda e: asyncio.sleep(0),
            on_audio=lambda b: None,
            connect=connect,
            sleep=lambda s: asyncio.sleep(0),
        )
        t = asyncio.create_task(c.run())
        for _ in range(50):
            await asyncio.sleep(0)
            if n["c"] >= 4:
                break
        await c.stop()
        t.cancel()
        await asyncio.gather(t, return_exceptions=True)

    asyncio.run(go())
    assert n["c"] >= 3 and len(minted) == 1
