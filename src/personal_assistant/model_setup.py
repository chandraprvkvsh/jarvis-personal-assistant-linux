"""The model connection pieces shared by `pa setup` (firstrun/) and the Jarvis settings page (web/jarvis_settings.py):
the llm.env writer (the one secret store, 0600, under XDG_CONFIG_HOME) and the model probe (list models, one ping).

Kept out of firstrun/ on purpose: no web module may import the first-run wizard (tests/advice guard), and
nothing here can grant or carry consent; host-bound advice consent stays in security/advice_setup.py.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import httpx

from personal_assistant import paths

PROBE_MAX_TOKENS = (
    512  # the model spends reasoning tokens before the first visible one: a tiny budget reads as "empty"
)


class ProbeError(Exception):
    pass


@dataclass(frozen=True)
class ProbeResult:
    ok: bool
    detail: str  # never contains the key or the URL


class ModelProbe:
    def list_models(self, url: str, key: str) -> list[str]:  # pragma: no cover - interface
        raise NotImplementedError

    def ping(self, url: str, key: str, model: str) -> ProbeResult:  # pragma: no cover - interface
        raise NotImplementedError


class HttpProbe(ModelProbe):
    def __init__(self, transport: httpx.BaseTransport | None = None, timeout: float = 90.0) -> None:
        self.transport, self.timeout = transport, timeout

    def _client(self, url: str, key: str) -> httpx.Client:
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        return httpx.Client(
            base_url=url.rstrip("/") + "/",
            headers=headers,
            timeout=httpx.Timeout(connect=10.0, read=self.timeout, write=30.0, pool=10.0),
            transport=self.transport,
            trust_env=False,
            follow_redirects=False,
        )

    def list_models(self, url: str, key: str) -> list[str]:
        try:
            with self._client(url, key) as c:
                r = c.get("models")
                r.raise_for_status()
                return [str(m.get("id")) for m in r.json().get("data", []) if m.get("id")]
        except (httpx.HTTPError, ValueError, AttributeError, TypeError):
            return []

    def ping(self, url: str, key: str, model: str) -> ProbeResult:
        body = {
            "model": model,
            "messages": [{"role": "user", "content": "Reply with the single word: ok"}],
            "max_tokens": PROBE_MAX_TOKENS,
            "reasoning_effort": "none",
        }
        try:
            with self._client(url, key) as c:
                r = c.post("chat/completions", json=body)
                r.raise_for_status()
                choice = r.json()["choices"][0]
        except httpx.HTTPStatusError as exc:
            return ProbeResult(False, f"the model server answered {exc.response.status_code}")
        except httpx.TimeoutException:
            return ProbeResult(False, "the model server did not answer in time")
        except httpx.HTTPError:
            return ProbeResult(False, "cannot reach the model server")
        except (ValueError, KeyError, IndexError, TypeError):
            return ProbeResult(False, "the model server answered, but not in the OpenAI chat format")
        if choice.get("finish_reason") == "length" and not (choice.get("message") or {}).get("content"):
            return ProbeResult(
                True, "reachable (the model used its whole budget thinking; that is fine here)"
            )
        return ProbeResult(True, "reachable and answered")


class FileError(Exception):
    """A message fit to show the user (no secrets, no URL)."""


def _atomic_write(path: Path, data: str, mode: int = 0o600) -> None:
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), mode)
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(data)
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def llm_env_path() -> Path:
    return paths.sibling_config_dir() / "llm.env"


def write_llm_env(url: str, key: str, model: str) -> Path:
    for v in (url, key, model):
        if any(c in v for c in "\r\n\x00"):
            raise FileError("a setting contains a line break, which llm.env cannot hold")
    text = f"LLM_BASE_URL={url}\nLLM_API_KEY={key}\nLLM_MODEL={model}\n"
    p = llm_env_path()
    _atomic_write(p, text)
    return p
