"""The four patterns a reviewer fuzz found catastrophic (one message could freeze the console), each probed in a
subprocess with the exact input shape that froze it, plus the real entry points they sit behind.

Before the fix (a laptop): intent._PAST > 60 s, intent._HI_WHEN 40 s on 50k '1's,
log_intent._HINGLISH_TAIL 21 s on 50k spaces, console_nl._SPLIT 0.5 s on 2k spaces.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[2] / "src"
LIMIT_S = 1.0

PROBE = r"""
import importlib, sys, time
mod, attr, op, unit, n = sys.argv[1:6]
rx = getattr(importlib.import_module(mod), attr)
s = (unit * (int(n) // len(unit) + 1))[: int(n)]
t = time.perf_counter()
{"search": rx.search, "sub": lambda x: rx.sub("", x), "split": rx.split, "fullmatch": rx.fullmatch}[op](s)
print(f"{time.perf_counter() - t:.3f}")
"""

CASES = [
    ("personal_assistant.agent.intent", "_PAST", "search", "this morning ", 50_000),
    ("personal_assistant.agent.intent", "_PAST", "search", "i ", 50_000),
    ("personal_assistant.agent.intent", "_HI_WHEN", "search", "1", 50_000),
    ("personal_assistant.agent.log_intent", "_HINGLISH_TAIL", "sub", " ", 50_000),
    ("personal_assistant.agent.log_intent", "_HINGLISH_TAIL", "sub", ",", 50_000),
    ("personal_assistant.agent.console_nl", "_SPLIT", "split", " ", 50_000),
    ("personal_assistant.agent.console_nl", "_SPLIT", "split", " ", 2_000),
]


def _run(code: str, *args: str, timeout: float = 5.0) -> float:
    env = dict(os.environ, PYTHONPATH=str(SRC))
    try:
        r = subprocess.run(
            [sys.executable, "-c", code, *args], capture_output=True, text=True, timeout=timeout, env=env
        )
    except subprocess.TimeoutExpired:
        return float("inf")
    assert r.returncode == 0, r.stderr[-2000:]
    return float(r.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize(
    ("mod", "attr", "op", "unit", "n"), CASES, ids=[f"{c[1]}-{c[3]!r}-{c[4]}" for c in CASES]
)
def test_pattern_is_linear(mod: str, attr: str, op: str, unit: str, n: int) -> None:
    dt = _run(PROBE, mod, attr, op, unit, str(n))
    assert dt < LIMIT_S, f"{mod}.{attr}.{op} on {n} x {unit!r} took {dt} s"


ENTRY = r"""
import sys, time
from personal_assistant.agent import console_nl, intent, log_intent
text = sys.argv[1] * int(sys.argv[2])
t = time.perf_counter()
intent.decide_rules(text)
log_intent._body(text)
console_nl.parse(text)
print(f"{time.perf_counter() - t:.3f}")
"""


@pytest.mark.parametrize("unit", [" ", "1", "i ", "this morning ", ", ", "and ", "likh "])
def test_entry_points_are_fast_on_hostile_text(unit: str) -> None:
    dt = _run(ENTRY, unit, str(8_192 // len(unit)), timeout=10)
    assert dt < 2.0, f"{unit!r}: {dt} s"
