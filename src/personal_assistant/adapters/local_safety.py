"""The health gate, in process: the vendored Vitalis rules (agent/vitalis_rules/check.py) behind the same interface as
`VitalisSafetyClient`. It needs no network and no other app. Anything but a clean verdict raises `SafetyUnavailable`, so
callers fail closed. The text is never kept, logged or put in an exception message."""

from __future__ import annotations

import asyncio

from personal_assistant.adapters.vitalis_safety import (
    Phase,
    SafetyResult,
    SafetyUnavailable,
    VitalisSafetyClient,
)

TOTAL_S = 6.0


class LocalSafety(VitalisSafetyClient):
    async def _one(self, chunk: str, phase: Phase) -> SafetyResult:
        try:
            from personal_assistant.agent.vitalis_rules import check as rules

            res = await asyncio.wait_for(asyncio.to_thread(rules.check, chunk, phase), TOTAL_S)
            return SafetyResult(res.verdict, res.category, res.copy_key)
        except TimeoutError:
            raise SafetyUnavailable("timeout") from None
        except Exception:  # noqa: BLE001 - a broken rule file or rule fails closed; the message could quote the text
            raise SafetyUnavailable("error") from None
