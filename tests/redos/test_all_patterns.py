r"""Repo-wide ReDoS guard: every compiled regex in personal_assistant (and Vitalis's safety modules) must stay linear.

Patterns run on user text and voice transcripts inside async handlers, so one catastrophic pattern lets one message
freeze the console. This test imports every module (in a subprocess), collects every module-level `re.Pattern` (also in
module-level dicts/lists/tuples/sets and class attributes), and fuzzes each in a subprocess pool of 4 with strings built
from the pattern's own literals (see redos_fuzz.py). Any probe over 1.0 s fails the test.

Allow-list (ALLOWED below, keyed by the exact pattern source; each entry has a comment and an issue line here). These
are in files this change does not own; each issue names the proposed linear rewrite. Remove the entry with the fix.
  (redos-1 and redos-2, agent/advise.py, are fixed and removed.)
  (redos-5, agent/loop.py CLAIMS_BARE/CLAIMS_ACTION, is fixed and removed: `^[^\w\n]*+`.)
  (redos-3, 4, 6, 7, 8 and 9 are fixed and removed with crisis v7: briefing, crisis, announce/text, coexist/hotkey,
  security/logredact, voice/native/devices; see tests/redos/test_owned_rewrites.py.)
Modules that fail to import are reported as failures too (an unimported module is an untested module), except the
ones in IMPORT_SKIP, each with its reason.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from personal_assistant.security import credentials

HERE = Path(__file__).resolve().parent
FUZZ = HERE / "redos_fuzz.py"
ASSISTANT_SRC = HERE.parents[1] / "src"
REPO_ROOT = HERE.parents[1]
VITALIS_SRC = REPO_ROOT / "vitalis" / "src"
CORE_SRC = REPO_ROOT / "libs" / "core" / "src"

# exact pattern source -> issue id (see the docstring). Only for files outside the regex-policy change; never grow it
# without an issue line, and remove an entry in the same change that fixes the pattern.
# redos-10: credentials._VALUE and _PLAIN_VALUE have bounded repeats, are only used with .match(), and only on text of at
# most 300 characters (_answer_span returns early above that). The 50k probes cannot happen there.
ALLOWED: dict[str, str] = {
    credentials._VALUE.pattern: "redos-10",
    credentials._PLAIN_VALUE.pattern: "redos-10",
}
IMPORT_SKIP: dict[str, str] = {}  # "module" -> reason it cannot be imported in the test environment
WORKERS = 4
BATCH = 6


def _env(pythonpath: list[Path]) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("PA_")}
    env["PYTHONPATH"] = os.pathsep.join(str(p) for p in pythonpath)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _collect(
    packages: list[str], pythonpath: list[Path], tmp: Path
) -> tuple[list[dict[str, Any]], list[str]]:
    env = _env(pythonpath)
    env["HOME"] = str(tmp)  # an import must never read the user's real config
    env["XDG_CONFIG_HOME"] = str(tmp / "config")
    env["XDG_DATA_HOME"] = str(tmp / "data")
    r = subprocess.run(
        [sys.executable, str(FUZZ), "collect", *packages],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
        cwd=tmp,
    )
    assert r.returncode == 0, r.stderr[-3000:]
    data = json.loads(r.stdout)
    errors = [e for e in data["errors"] if e.split(":", 1)[0] not in IMPORT_SKIP]
    return data["patterns"], errors


def _fuzz_batch(batch: list[dict[str, Any]], pythonpath: list[Path]) -> list[dict[str, Any]]:
    # backstop: every probe has its own 1.0 s alarm; this only catches a worker that ignores the alarm
    try:
        r = subprocess.run(
            [sys.executable, str(FUZZ), "fuzz"],
            input=json.dumps(batch),
            capture_output=True,
            text=True,
            timeout=60 + 10 * len(batch),
            env=_env(pythonpath),
        )
    except subprocess.TimeoutExpired:
        return [{"where": it["where"], "slow": ["worker timed out (alarm did not fire)"]} for it in batch]
    if r.returncode != 0:
        return [{"where": it["where"], "slow": [f"worker failed: {r.stderr[-500:]}"]} for it in batch]
    out: list[dict[str, Any]] = json.loads(r.stdout)
    return out


def _run_guard(packages: list[str], pythonpath: list[Path], tmp: Path) -> tuple[int, list[str], list[str]]:
    patterns, errors = _collect(packages, pythonpath, tmp)
    batches = [patterns[i : i + BATCH] for i in range(0, len(patterns), BATCH)]
    with ThreadPoolExecutor(WORKERS) as pool:
        results = [r for rs in pool.map(lambda b: _fuzz_batch(b, pythonpath), batches) for r in rs]
    src = {p["where"]: p["pattern"] for p in patterns}

    def allowed(where: str) -> bool:
        pat = src[where]
        return pat in ALLOWED or any(
            pat.endswith("|" + a) for a in ALLOWED
        )  # CLAIMS_ACTION = EXPLICIT | BARE

    flagged = [
        f"{r['where']}: {'; '.join(r['slow'])}" for r in results if r["slow"] and not allowed(r["where"])
    ]
    return len(patterns), flagged, errors


def test_assistant_patterns_are_linear(tmp_path: Path) -> None:
    n, flagged, errors = _run_guard(["personal_assistant"], [ASSISTANT_SRC], tmp_path)
    print(f"assistant: {n} patterns fuzzed, {len(flagged)} flagged")
    assert n > 300, f"only {n} patterns collected: the collector is broken"
    assert not errors, "modules failed to import (add to IMPORT_SKIP with a reason, or fix):\n" + "\n".join(
        errors
    )
    assert not flagged, "super-linear patterns (>1.0 s on a 50k adversarial string):\n" + "\n".join(flagged)


@pytest.mark.skipif(
    not (VITALIS_SRC / "vitalis" / "safety").is_dir(), reason="vitalis tree not present next to assistant"
)
def test_vitalis_safety_patterns_are_linear(tmp_path: Path) -> None:
    n, flagged, errors = _run_guard(["vitalis.safety"], [VITALIS_SRC, CORE_SRC], tmp_path)
    print(f"vitalis.safety: {n} patterns fuzzed, {len(flagged)} flagged")
    assert n > 0
    assert not errors, "\n".join(errors)
    assert not flagged, "super-linear patterns (>1.0 s on a 50k adversarial string):\n" + "\n".join(flagged)
