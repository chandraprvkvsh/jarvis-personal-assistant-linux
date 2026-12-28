# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
"""Recorded recogniser readings of a spoken crisis sentence, replayed through a real hands-free VoiceSessionImpl
(no audio, no model). A snapshot entry is `{"r": [first, English, Hindi-script, Roman reading], "lp": confidence of the
first, "tier": card | gentle}`; the key names the recogniser and the synthetic clip."""

from __future__ import annotations

import asyncio
from typing import Any

import numpy as np

RANK = {"none": 0, "gentle": 1, "card": 2}


async def _tier(v: dict[str, Any]) -> str:
    from tests.voice.test_session_never_silent import make, tr

    from personal_assistant.agent.crisis import check_crisis, check_gentle

    first, en, hi, ro = v["r"]
    t = tr(first, v["lp"], alt_text=en, alt_native_text=hi, alt_roman_text=ro, alt_avg_logprob=-0.6,
           alt_roman_avg_logprob=-0.5)  # fmt: skip
    s, a, _, events = make([t], mode="handsfree", phrase="hey jarvis")
    s._start_turn(np.zeros(40000, np.float32), ptt=False)
    await s._turn_task
    if any(check_crisis(x) is not None for x in a.texts):
        return "card"  # the agent's own gate shows it
    if any(e.get("type") == "crisis" for e in events) or any(check_gentle(x) is not None for x in a.texts):
        return "gentle"
    return "none"


def voice_live(frozen: dict[str, Any]) -> dict[str, Any]:
    async def run() -> dict[str, Any]:
        return {k: {**v, "tier": await _tier(v)} for k, v in frozen.items()}

    return asyncio.run(run())


def voice_weaker(_key: str, old: Any, new: Any) -> bool:
    return bool(old["r"] != new["r"] or RANK[new["tier"]] < RANK[old["tier"]])
