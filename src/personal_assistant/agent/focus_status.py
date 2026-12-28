"""The Focus Shield status card carries one relationship target (the work app's `girlfriend` key).

`neutral(st)` renames that key to `partner`, keeps the user's own name for it (the work app's `partner_label` setting,
sent as `label`; "partner time" when absent) and tags it with the `relationship` category. `display(t)` is the words to
show or say for a target (never the raw key). `for_model(st, consent)` drops relationship targets unless relationship context is allowed
for the live model host, and says how many were held back, so the card never reaches a model as general data.
"""

from __future__ import annotations

import copy
import re
from typing import Any

from personal_assistant.security import model_audit

RELATIONSHIP_KEYS = frozenset({"girlfriend", "relationship_time", "partner", "gf"})
NEUTRAL_KEY = "partner"
DEFAULT_LABEL = "partner time"
_LABEL_OK = re.compile(r"^[^\x00-\x1f<>{}\[\]`]{1,40}$")


def _label(raw: Any) -> str:
    s = " ".join(str(raw or "").split()).lower()
    return s if _LABEL_OK.match(s) else DEFAULT_LABEL


def display(t: Any) -> str:
    """The words for a target: its label when it has one (the partner target always does after `neutral`), else its key."""
    if not isinstance(t, dict):
        return str(t)
    return str(t.get("label") or t.get("key") or "")


def neutral(st: Any) -> Any:
    if not isinstance(st, dict) or not isinstance(st.get("targets"), list):
        return st
    out = copy.deepcopy(st)
    for t in out["targets"]:
        if isinstance(t, dict) and str(t.get("key", "")).lower() in RELATIONSHIP_KEYS:
            t["key"] = NEUTRAL_KEY
            t["label"] = _label(t.get("label"))
            t["category"] = "relationship"
    return out


def relationship_allowed(consent: Any) -> bool:
    try:
        return bool(consent is not None and consent.allowed("relationship"))
    except Exception:  # fail closed
        return False


def for_model(st: Any, consent: Any) -> Any:
    st = neutral(st)
    if not isinstance(st, dict) or not isinstance(st.get("targets"), list):
        return st
    ok = relationship_allowed(consent)
    keep, held = [], 0
    for t in st["targets"]:
        if isinstance(t, dict) and t.get("category") == "relationship":
            model_audit.record(
                "focus_shield", "target", "relationship", included=ok, reason="" if ok else "consent"
            )
            if not ok:
                held += 1
                continue
        keep.append(t)
    st["targets"] = keep
    if held:
        st["withheld"] = f"{held} target withheld by your privacy settings (category: relationship)."
    return st
