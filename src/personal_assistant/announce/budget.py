"""Interrupt budget with learning (pure functions, no I/O, no clock).

Each kind has a daily cap (`Budget.kind_per_day`). Every "not now", "not today" or ignored suggestion adds one unit of
penalty to that kind and lowers its cap by one, down to a floor of 1. Every accepted or engaged answer ("done",
"more", "yes") removes half a unit, so recovery takes twice as many good answers as it took bad ones. Nothing here
ever raises a cap above the configured base, and nothing is learned for health, wellbeing or internal kinds.
"""

from __future__ import annotations

import math
from typing import Any

from personal_assistant.announce.models import KINDS

STEP_NEGATIVE = 1.0
STEP_POSITIVE = 0.5
MAX_PENALTY = 100.0
RECENT_KEPT = 8
FLOOR = 1
SILENCE_WINDOW_S = 30 * 60  # silence counts as "no" only if the user spoke to us this recently
_NEVER = (
    "health.",
    "wellbeing.",
    "proactive.",
    "system.",
    "safety.",
)  # never learned away: digest and emergencies


def learnable(kind: str) -> bool:
    return kind in KINDS and kind != "digest" and not kind.startswith(_NEVER)


def apply(rec: dict[str, Any] | None, positive: bool, now: float, why: str) -> dict[str, Any]:
    r = dict(rec or {"penalty": 0.0, "positive": 0, "negative": 0, "recent": []})
    if positive:
        r["penalty"] = max(0.0, float(r["penalty"]) - STEP_POSITIVE)
        r["positive"] = int(r["positive"]) + 1
    else:
        r["penalty"] = min(MAX_PENALTY, float(r["penalty"]) + STEP_NEGATIVE)
        r["negative"] = int(r["negative"]) + 1
    r["last_utc"], r["last_why"] = int(now), why[:40]
    r["recent"] = [*r.get("recent", []), [int(now), "yes" if positive else "no"]][-RECENT_KEPT:]
    return r


def cap(base: int, rec: dict[str, Any] | None) -> int:
    """Today's cap for a kind: the base, less one per unit of penalty (a half unit still counts), never below 1 (or the base if lower)."""
    penalty = 0 if rec is None else math.ceil(float(rec.get("penalty", 0.0)))
    return max(min(FLOOR, base), base - penalty)


def view(learn: dict[str, Any], base: int) -> list[dict[str, Any]]:
    """The user-visible record: one row per kind with learned state. Kind labels and counts only, no content."""
    out = []
    for kind, rec in sorted(learn.items()):
        if kind not in KINDS:
            continue
        out.append(
            {
                "kind": kind, "label": KINDS[kind][0], "base": base, "cap": cap(base, rec),
                "negative": int(rec.get("negative", 0)), "positive": int(rec.get("positive", 0)),
                "penalty": round(float(rec.get("penalty", 0.0)), 1),
                "last_utc": rec.get("last_utc"), "last_why": str(rec.get("last_why", "")),
                "recent": list(rec.get("recent", [])),
            }
        )  # fmt: skip
    return out
