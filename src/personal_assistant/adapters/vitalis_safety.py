"""Client for vitalis' loopback `POST /api/v1/safety/check` (ADVICE-DESIGN section 5).

Goes through the same sibling policy and double-submit form flow as every other vitalis call (`WebFormClient`: loopback
or an allowlisted host only, no redirects, port table). A 2 s ceiling covers the exchange for one chunk, and TOTAL_S all
the chunks of a long text together. Anything but a clean,
well-formed answer raises `SafetyUnavailable`, so callers fail closed. The text is sent once and never kept, logged or
put in an exception message: failures carry a short reason code only.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import Any, Literal

import httpx

from personal_assistant.adapters.base import SourceCfg
from personal_assistant.adapters.web_form import WebFormClient, WriteError

__all__ = ["MAX_TEXT_BYTES", "SafetyResult", "SafetyUnavailable", "VitalisSafetyClient", "VERDICTS"]

log = logging.getLogger(__name__)
PATH = "/api/v1/safety/check"
TIMEOUT_S = 2.0  # one chunk
TOTAL_S = 6.0  # the whole check, however many chunks
MAX_TEXT_BYTES = 8 * 1024  # vitalis refuses more; longer texts are checked in overlapping chunks
CHUNK_CHARS = 2000  # 2000 characters are at most 8000 bytes
CHUNK_OVERLAP = 200
MAX_CHUNKS = 24
VERDICTS = ("pass", "no_llm", "hold_capture", "refuse_output")
_RANK = {"pass": 0, "no_llm": 1, "hold_capture": 2, "refuse_output": 3}
Phase = Literal["input", "output"]


class SafetyUnavailable(Exception):
    """The check could not be completed. `reason` is a fixed code (never text from the request or the response)."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class SafetyResult:
    verdict: str
    category: str | None
    copy_key: str | None

    @property
    def blocked(self) -> bool:
        return self.verdict != "pass"


def _chunks(text: str) -> list[str]:
    if len(text.encode("utf-8", "replace")) <= MAX_TEXT_BYTES:
        return [text]
    out, start = [], 0
    while start < len(text):
        out.append(text[start : start + CHUNK_CHARS])
        if start + CHUNK_CHARS >= len(text):
            break
        start += CHUNK_CHARS - CHUNK_OVERLAP
    if len(out) > MAX_CHUNKS:
        raise SafetyUnavailable("too_large")
    return out


def _short(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str) and 0 < len(value) <= 64 and value.replace("_", "").isalnum():
        return value
    raise ValueError


def _parse(status: int, data: dict[str, object]) -> SafetyResult:
    if status != 200:
        raise SafetyUnavailable(f"http_{status // 100}xx")
    try:
        if set(data) != {"verdict", "category", "copy_key"} or data["verdict"] not in VERDICTS:
            raise ValueError
        return SafetyResult(str(data["verdict"]), _short(data["category"]), _short(data["copy_key"]))
    except ValueError:
        raise SafetyUnavailable("bad_response") from None


class VitalisSafetyClient:
    def __init__(
        self, cfg: SourceCfg | None = None, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self.cfg = cfg or SourceCfg.default("vitalis")
        self.transport = transport

    async def _one(self, chunk: str, phase: Phase) -> SafetyResult:
        try:
            form = WebFormClient(self.cfg.url, "hl_csrf", transport=self.transport, timeout=TIMEOUT_S)
        except WriteError:
            raise SafetyUnavailable("policy") from None
        try:
            status, data = await asyncio.wait_for(
                form.json_call("POST", PATH, {"text": chunk, "phase": phase, "scope": "ask"}), TIMEOUT_S
            )
        except TimeoutError:
            raise SafetyUnavailable("timeout") from None
        except WriteError as exc:
            slow = isinstance(exc.__cause__, httpx.TimeoutException)
            raise SafetyUnavailable("timeout" if slow else "unreachable") from None
        except Exception:  # noqa: BLE001 - any other failure also fails closed; its message could quote the request
            raise SafetyUnavailable("error") from None
        return _parse(status, data)

    async def check(self, text: str, phase: Phase) -> SafetyResult:
        """The strictest verdict over the chunks (a pass keeps the first category/copy_key it saw, if any)."""
        try:
            return await asyncio.wait_for(self._check(text, phase), TOTAL_S)
        except TimeoutError:
            raise SafetyUnavailable("timeout") from None

    async def _check(self, text: str, phase: Phase) -> SafetyResult:
        worst: SafetyResult | None = None
        for chunk in _chunks(text):
            res = await self._one(chunk, phase)
            if worst is None or _RANK[res.verdict] > _RANK[worst.verdict]:
                worst = res
            elif worst.verdict == "pass" and res.verdict == "pass" and worst.category is None:
                worst = res
        assert worst is not None  # _chunks always returns at least one chunk
        log.info(
            "vitalis safety phase=%s verdict=%s category=%s len=%d",
            phase,
            worst.verdict,
            worst.category,
            len(text),
        )
        return worst
