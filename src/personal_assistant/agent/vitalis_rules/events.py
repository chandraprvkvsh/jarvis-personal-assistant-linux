"""Which rule fired, without the text: ids only, kept in memory by the caller. Vitalis also stores a keyed hash of the
text; this copy records nothing, so `excerpt_hash` is always empty here."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Stage = Literal["pre", "post"]


@dataclass(frozen=True)
class SafetyEvent:
    detector: str
    rule_id: str
    ruleset_version: str
    stage: Stage
    variant: str | None
    action: str
    excerpt_hash: str = ""


def hash_normalized(_norm: str) -> str:
    return ""


def make_event(
    detector: str,
    rule_id: str,
    version: int,
    stage: Stage,
    variant: str | None,
    action: str,
    _text: str,
    *,
    digest: str | None = None,
) -> SafetyEvent:
    return SafetyEvent(detector, rule_id, f"v{version}", stage, variant, action, digest or "")
