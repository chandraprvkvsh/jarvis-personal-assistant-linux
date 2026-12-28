"""voicelog adapter: install/running status and the URL to open. Nothing else.

Voicelog keeps every decision, task and note in the browser's localStorage (per origin) and serves only static files, so
there is no server-side read path. A read tool would have to drive a browser or read browser profile files, which this
assistant does not do. So there is deliberately NO `recent_decisions`; the user opens the app and reads it there.
One origin everywhere: `http://127.0.0.1:<port>`, the same URL the Jarvis Console supervisor opens and serves (it binds
127.0.0.1 only). localStorage is per origin, so data saved under another origin (the old `http://localhost:8790`) is not
visible here: export it from the old origin and import it under this one, once.
PA_VOICELOG_PORT sets the base port for both; PA_CONSOLE_PORT_OFFSET (test runs) shifts both the same way.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx

from personal_assistant import ports
from personal_assistant.tls import shared_ssl_context

DIR_ENV = "PA_VOICELOG_DIR"
PORT_ENV = "PA_VOICELOG_PORT"
DEFAULT_PORT = 8790
MAX_BODY = 65536
HINT = "Start it with: cd <voicelog folder> && python3 -m http.server 8790 (loopback only)"


def voicelog_port() -> int:
    raw = os.environ.get(PORT_ENV, "").strip()
    try:
        n = int(raw) if raw else DEFAULT_PORT
    except ValueError:
        return DEFAULT_PORT
    taken = set(ports.DEFAULT_PORTS.values()) | {
        ports.assistant_port(),
        ports.LEGACY_SEARXNG_PORT,
        ports.OWNER_WELLBEING_PORT,
    }
    return n if 1024 <= n <= 65535 and n not in taken else DEFAULT_PORT


def _offset() -> int:
    try:
        return ports.port_offset()
    except ValueError:
        return 0  # the console reports a bad offset; this adapter only shows a link


def find_dir() -> Path | None:
    cands = [os.environ.get(DIR_ENV, "").strip()]
    home = Path.home()
    cands += [str(home / "voicelog")]
    for c in cands:
        if c:
            p = Path(c).expanduser()
            if (p / "index.html").is_file() and (p / "store.js").is_file():
                return p
    return None


class VoicelogAdapter:
    def __init__(
        self, *, port: int | None = None, directory: Path | None = None, timeout: float = 2.0
    ) -> None:
        self.port = port if port is not None else voicelog_port() + _offset()
        self.directory = directory if directory is not None else find_dir()
        self.timeout = timeout

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/"

    async def running(self) -> bool:
        """GET / on loopback only; running means a 200 whose page title is Voicelog. No redirects, no proxies."""
        try:
            async with httpx.AsyncClient(
                trust_env=False, follow_redirects=False, timeout=self.timeout, verify=shared_ssl_context()
            ) as c:
                async with c.stream("GET", f"http://127.0.0.1:{self.port}/") as r:
                    if r.status_code != 200:
                        return False
                    buf = b""
                    async for chunk in r.aiter_bytes():
                        buf += chunk
                        if len(buf) >= MAX_BODY:
                            break
        except (httpx.HTTPError, OSError):
            return False
        return b"<title>Voicelog</title>" in buf[:MAX_BODY]

    async def status(self) -> dict[str, Any]:
        installed = self.directory is not None
        up = await self.running()
        return {
            "installed": installed,
            "running": up,
            "url": self.url,
            "hint": "" if up else HINT,
            "read_path": "none: decisions live in the browser's localStorage, so they cannot be listed from here",
        }
