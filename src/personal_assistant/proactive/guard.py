"""The safety screen for text the assistant composes from the user's own words.

The digest, ritual prompts and the evening carry-over speak the user's task titles, reminder titles, decisions and notes.
Before any of it is spoken or shown it passes the SAME crisis detector as chat (`agent/crisis.py`) and the output gate's
display-form lint (`agent/health_gate.local_output_hit`, which reads the text as the console shows it and the voice says it):

- crisis hit: the whole text is replaced by the fixed crisis card (the configured region's body: numbers included), never
  the text; one ids-only `crisis.shown` row (surface digest) is written by the caller that shows it (`record`).
- lint hit (doses, medicine changes, diagnoses ...): the caller falls back to counts only; audited as `digest.withheld`
  with the rule family only.

Nothing here calls a model or stores text. Pure functions except `record`.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

Kind = Literal["crisis", "lint"]


@dataclass(frozen=True)
class Hit:
    kind: Kind
    family: str  # crisis pattern family id (agent/crisis.py FAMILIES) or the lint rule family
    script: str = "other"  # crisis only: latin | devanagari | mixed | other


def card_text() -> str:
    """The fixed crisis card for the configured region (UNSET: India and US lines), as one spoken/shown text."""
    from personal_assistant.agent import crisis

    return crisis.card_for(crisis.safety_region()).body


def is_card(text: str) -> bool:
    from personal_assistant.agent import crisis

    return text.startswith(crisis.OPENING) and text.rstrip().endswith(crisis.STAY_OFFER)


def crisis_hit(texts: Iterable[str]) -> Hit | None:
    """The first text (or all of them joined) that the crisis detector flags; a text that already IS the card counts."""
    from personal_assistant.agent import crisis

    items = [t for t in texts if isinstance(t, str) and t.strip()]
    for t in [*items, " ".join(items)] if len(items) > 1 else items:
        if is_card(t):
            return Hit("crisis", "unknown", "latin")
        if crisis.check_crisis(t) is not None:
            return Hit("crisis", crisis.crisis_family(t), crisis.text_script(t))
    return None


def lint_hit(text: str) -> Hit | None:
    from personal_assistant.agent import health_gate

    fam = health_gate.local_output_hit(text)
    return Hit("lint", fam) if fam is not None else None


def screen(texts: Iterable[str], composed: str | None = None) -> Hit | None:
    """Crisis over every raw text and the composed one first; then the display-form lint over the composed text (or,
    without one, over each raw text)."""
    raw = [t for t in texts if isinstance(t, str)]
    hit = crisis_hit([*raw, composed] if composed else raw)
    if hit is not None:
        return hit
    for t in [composed] if composed else raw:
        if t:
            lh = lint_hit(t)
            if lh is not None:
                return lh
    return None


def record(conn: sqlite3.Connection | None, hit: Hit | None, surface: str = "digest") -> None:
    """Best effort audit for a screened text that was shown: ids only, never the text."""
    if conn is None or hit is None:
        return
    from personal_assistant.data.db import audit

    try:
        if hit.kind == "crisis":
            from personal_assistant.agent import crisis_audit

            audit(
                conn, "system", crisis_audit.EVENT, outcome="shown",
                detail={"surface": surface, "family": hit.family, "script": hit.script},
            )  # fmt: skip
        else:
            audit(
                conn,
                "system",
                "digest.withheld",
                outcome="lint",
                detail={"surface": surface, "family": hit.family},
            )
    except Exception:  # noqa: BLE001, S110 - the card matters more than its audit row
        pass
