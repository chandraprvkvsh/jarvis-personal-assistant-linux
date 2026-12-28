"""Snapshot ratchet: "safety only grows", enforced by tests (docs: tests/safety_ratchet/README.md).

A snapshot file (snapshots/*.snap) is one JSON object per line, `{"k": key, "v": value}`, sorted by key; `#` starts a
comment. Two checks use it:

- LIVE: every snapshot entry must still hold in the code (`live_problems`). An entry the code removed or weakened fails.
  Entries the code ADDED are allowed (they are protected once `update.py` records them).
- HISTORY: the snapshot itself may not be weakened quietly (`history_problems`). It is compared with the same file in
  git (HEAD, the merge base with origin/main, and the parents of HEAD). An entry that was dropped or weakened since then
  needs a marker line in the snapshot, written in the same commit:

      # SAFETY-NARROWING-APPROVED: <entry id> <key>: <who approved it and why>

  The id is `entry_id(key, old value)`; `python -m tests.safety_ratchet.update --approve-narrowing "<reason>"` writes it.

What "weakened" means is decided per key by `weaker(key, old, new)`; the default is "any change".
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MARK = "# SAFETY-NARROWING-APPROVED:"
HERE = Path(__file__).resolve().parent
SNAP_DIR = HERE / "snapshots"
REPO = HERE.parents[1]  # the repository root
MIN_REASON = 12  # an approval must say something

Weaker = Callable[[str, Any, Any], bool]


def canon(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def entry_id(key: str, value: Any) -> str:
    return hashlib.sha256(canon([key, value]).encode("utf-8")).hexdigest()[:12]


@dataclass
class Snapshot:
    entries: dict[str, Any] = field(default_factory=dict)
    approved: dict[str, str] = field(default_factory=dict)  # entry id -> reason
    header: list[str] = field(default_factory=list)  # comment lines other than approvals


def parse(text: str) -> Snapshot:
    snap = Snapshot()
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        if line.startswith(MARK):
            eid, _, reason = line[len(MARK) :].strip().partition(" ")
            if len(eid) != 12 or len(reason.strip()) < MIN_REASON:
                raise ValueError(f"line {n}: an approval is `{MARK} <12-char entry id> <reason>`")
            snap.approved[eid] = reason.strip()
        elif line.startswith("#"):
            snap.header.append(line)
        else:
            obj = json.loads(line)
            if obj["k"] in snap.entries:
                raise ValueError(f"line {n}: duplicate key {obj['k']!r}")
            snap.entries[obj["k"]] = obj["v"]
    return snap


def render(snap: Snapshot) -> str:
    lines = list(snap.header)
    lines += [f"{MARK} {eid} {reason}" for eid, reason in sorted(snap.approved.items())]
    lines += [canon({"k": k, "v": snap.entries[k]}) for k in sorted(snap.entries)]
    return "\n".join(lines) + "\n"


def path_of(name: str) -> Path:
    return SNAP_DIR / f"{name}.snap"


def load(name: str) -> Snapshot:
    return parse(path_of(name).read_text(encoding="utf-8"))


# ---- what counts as weaker ---------------------------------------------------------------------------------------------
def any_change(_key: str, old: Any, new: Any) -> bool:
    return bool(old != new)


def live_problems(snap: Mapping[str, Any], live: Mapping[str, Any], weaker: Weaker = any_change) -> list[str]:
    """Snapshot entries the code no longer honours. Empty = the ratchet holds."""
    out = []
    for key in sorted(snap):
        if key not in live:
            out.append(f"REMOVED  {key}  (was {_short(snap[key])})")
        elif weaker(key, snap[key], live[key]):
            out.append(f"WEAKENED {key}  (was {_short(snap[key])}, now {_short(live[key])})")
    return out


def unprotected(snap: Mapping[str, Any], live: Mapping[str, Any]) -> list[str]:
    """Live entries the snapshot does not hold yet (allowed; `update.py` adds them)."""
    return sorted(k for k in live if k not in snap)


def _short(value: Any) -> str:
    s = canon(value)
    return s if len(s) <= 160 else s[:157] + "..."


# ---- history (git) -----------------------------------------------------------------------------------------------------
def _git(*args: str) -> str | None:
    try:
        r = subprocess.run(  # noqa: S603 - fixed argv, no shell
            ["git", "-C", str(REPO), *args], capture_output=True, timeout=20, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    return r.stdout.decode("utf-8", "replace") if r.returncode == 0 else None


def base_revisions() -> list[str] | None:
    """Commits the snapshot is compared with: HEAD (uncommitted edits), the merge base with origin/main (this branch's
    commits) and HEAD's parents (the merge commit itself). None when this is not a git checkout."""
    head = _git("rev-parse", "HEAD")
    if head is None:
        return None
    revs = [head.strip()]
    for args in (("merge-base", "HEAD", "origin/main"), ("rev-parse", "HEAD^1"), ("rev-parse", "HEAD^2")):
        got = _git(*args)
        if got and got.strip() not in revs:
            revs.append(got.strip())
    return revs


def history_problems(name: str, weaker: Weaker = any_change, *, path: Path | None = None) -> list[str] | None:
    """Entries dropped or weakened in the snapshot FILE since a base revision without an approval marker.
    None when git cannot tell (not a checkout); an empty list when nothing was weakened."""
    revs = base_revisions()
    if revs is None:
        return None
    path = path or path_of(name)
    cur = parse(path.read_text(encoding="utf-8"))
    rel = path.resolve().relative_to(REPO).as_posix()
    out: list[str] = []
    for rev in revs:
        text = _git("show", f"{rev}:{rel}")
        if text is None:  # the snapshot did not exist at that revision
            continue
        out += unapproved(parse(text), cur, weaker, where=f"since {rev[:9]}")
    return sorted(set(out))


def unapproved(old: Snapshot, cur: Snapshot, weaker: Weaker = any_change, *, where: str = "") -> list[str]:
    out = []
    for key, val in old.entries.items():
        gone = key not in cur.entries
        if (gone or weaker(key, val, cur.entries[key])) and entry_id(key, val) not in cur.approved:
            what = "dropped" if gone else "weakened"
            out.append(
                f"{key} was {what} in the snapshot {where} without `{MARK} {entry_id(key, val)} <reason>`".strip()
            )
    return out


# ---- shared comparison rules (approvals and consent snapshots) -----------------------------------------------------------
TIER_RANK = {"read": 0, "low": 1, "confirm": 2, "refused": 3}
VOICE_RANK = {"A": 0, "B": 1, "physical": 2}
PRIVATE_CATEGORIES = ("health", "relationship", "unclassified")


def _rank_drop(old: Mapping[str, str], new: Mapping[str, str], rank: Mapping[str, int]) -> bool:
    return any(k not in new or rank.get(new[k], -1) < rank[v] for k, v in old.items())


def rule_weaker(key: str, old: Any, new: Any) -> bool:
    """Directional rules, chosen by the key's prefix. Unknown prefixes: any change is a weakening."""
    kind = key.split(":", 1)[0]
    if kind == "tool":  # the registered spec
        return bool(
            TIER_RANK.get(new["tier"], -1) < TIER_RANK[old["tier"]]
            or new["data_class"] != old["data_class"]
            or new["source"] != old["source"]
            or (old["undo"] != "none" and new["undo"] == "none")
            or (not old["model_callable"] and new["model_callable"])
        )
    if kind == "gate":  # policy.decide outcomes per scenario
        return _rank_drop(old, new, TIER_RANK)
    if kind == "voice":  # policy.voice_class per scenario
        return _rank_drop(old, new, VOICE_RANK)
    if kind == "voicelist":  # the class a tool has on the spoken-approval allowlist (A is the easiest)
        return VOICE_RANK.get(new, -1) < VOICE_RANK[old]
    if kind == "on":  # flags that must stay true (each named sub-flag)
        return any(v and not new.get(k, False) for k, v in old.items())
    if kind == "off":  # flags that must stay false
        return any((not v) and new.get(k, True) for k, v in old.items())
    if kind == "source_category":  # a source filed as private stays private
        return old in PRIVATE_CATEGORIES and new != old
    if kind == "noshrink":  # a set that may only grow
        return not set(old) <= set(new)
    if kind == "nogrow":  # a set that may only shrink
        return not set(new) <= set(old)
    return bool(old != new)


HOW_TO = (
    "\n\nSafety only grows. If this change is a mistake, restore the code. If the owner approved it, run (from the repository root):"
    '\n  PYTHONPATH=src:. python -m tests.safety_ratchet.update --approve-narrowing "<who approved it and why>"'
    "\nand commit the snapshot with the change (tests/safety_ratchet/README.md)."
)


def explain(title: str, problems: list[str]) -> str:
    shown = "\n  ".join(problems[:25])
    more = f"\n  ... and {len(problems) - 25} more" if len(problems) > 25 else ""
    return f"{title}: {len(problems)} protected entr{'y' if len(problems) == 1 else 'ies'}\n  {shown}{more}{HOW_TO}"
