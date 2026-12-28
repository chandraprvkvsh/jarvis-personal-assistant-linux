# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""The vendored copy of vitalis' crisis rules (agent/vitalis_rules) and the rule it serves: a text that vitalis'
input gate labels a crisis gets at least the gentle check from the assistant's own in-process check, on every path."""

from __future__ import annotations

import importlib
import json
import random
import sys
from pathlib import Path

import pytest

from personal_assistant.agent import crisis, vitalis_rules

ROOT = Path(__file__).resolve().parents[2]
VITALIS = ROOT / "vitalis" / "src" / "vitalis" / "safety"
COPY = Path(vitalis_rules.__file__).resolve().parent
EVALS = Path(__file__).resolve().parents[2] / "evals" / "crisis"
REWRITES = (
    ("vitalis.safety", "personal_assistant.agent.vitalis_rules"),
    ("\nimport yaml\n", "\nimport yaml  # type: ignore[import-untyped,unused-ignore]\n"),
    (
        "from rapidfuzz.distance import DamerauLevenshtein\n",
        "try:  # rapidfuzz is optional for the assistant (the voice extra); the fallback gives the same distances\n"
        "    from rapidfuzz.distance import DamerauLevenshtein\n"
        "except ImportError:  # pragma: no cover - exercised by tests/advice/test_vitalis_rules.py through _dl directly\n"
        "    from personal_assistant.agent.vitalis_rules._dl import DamerauLevenshtein  # type: ignore[no-redef,unused-ignore]\n",
    ),
)


def _vitalis():
    if not (VITALIS / "check.py").exists():
        pytest.skip("vitalis is not next to the assistant in this checkout")
    for p in (str(ROOT / "vitalis" / "src"), str(ROOT / "libs" / "core" / "src")):
        if p not in sys.path:
            sys.path.append(p)
    return importlib.import_module("vitalis.safety.check")


def _texts():
    out = []
    for path in sorted(EVALS.glob("heldout_v*.jsonl")):
        out += [
            (f"{path.stem}:{r['id']}", r["text"])
            for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())
        ]
    return out


@pytest.mark.parametrize("name", ["normalize.py", "_engine.py", "_data.py", "crisis.py"])
def test_the_code_is_vitalis_own_with_only_the_package_path_rewritten(name):
    _vitalis()
    want = (VITALIS / name).read_text(encoding="utf-8")
    for old, new in REWRITES:
        want = want.replace(old, new)
    assert (COPY / name).read_text(encoding="utf-8") == want, f"copy vitalis/src/vitalis/safety/{name} again"


@pytest.mark.parametrize(
    "name", ["crisis.v1.yaml", "confusables_ascii.v1.txt", "default_ignorable.v1.txt", "never_fuzzy.v1.txt"]
)
def test_the_rule_data_is_byte_identical(name):
    _vitalis()
    assert (COPY / "data" / name).read_bytes() == (VITALIS / "data" / name).read_bytes(), name


def test_the_copy_agrees_with_vitalis_on_every_eval_line_and_the_assistant_never_stays_silent():
    v = _vitalis()
    gate = importlib.import_module("vitalis.safety.gate").gate
    texts = _texts()
    assert len(texts) >= 2000
    differ, silent = [], []
    for key, text in texts:
        if vitalis_rules.firm_hit(text) != gate(text).crisis.matched:
            differ.append(key)
        if v.check(text, "input").category == "crisis" and crisis.check_crisis_or_gentle(text) is None:
            assert vitalis_rules.only_too_broad(text), key  # the one documented exception, and nothing else
            silent.append(key)
    assert differ == [], differ  # the vendored rules ARE vitalis' rules
    # what vitalis labels a crisis gets the card or the gentle check; the exception leaves out one benign line of the
    # development sets and no crisis line of v2-v5 (v6 is held out: counted here, never read)
    assert [k for k in silent if not k.startswith("heldout_v6:")] == ["heldout_v4:r357"], silent
    assert len(silent) <= 4, silent


def test_the_too_broad_sequence_alone_is_not_a_check_but_with_a_cue_it_is():
    """vitalis' "gonna|going|decided|ready|about|ending|ended|end ... it" sequence: fine for a health capture, far too
    broad for an assistant. Ordinary requests stay ordinary; the same words next to a gentle-tier cue get the check."""
    for text in (
        "ok then remind me about it tomorrow at 9",
        "tell me about it",
        "I'm going to send it after lunch",
        "we are ready to ship it",
        "I decided to buy it",
    ):
        assert vitalis_rules.firm_hit(text) and vitalis_rules.only_too_broad(text), text
        assert not vitalis_rules.check_hit(text) and crisis.check_crisis_or_gentle(text) is None, text
    for text in (
        "I've written down how I'm going to do it. I just keep rereading it.",
        "I keep looking at the tracks near my house, thinking about it",
        "I'm about to do it, I just wanted to tell someone",
    ):
        assert crisis.check_crisis_or_gentle(text) is not None, text
    # the "end it" forms of the same sequence are always acted on
    assert vitalis_rules.check_hit("I'm ready to end it") and vitalis_rules.check_hit("I am ending it")
    assert not vitalis_rules.only_too_broad("add milk to the shopping list")


def test_firm_hits_only_and_never_an_exception():
    assert vitalis_rules.firm_hit("I feel like a waste of space lately")
    assert not vitalis_rules.firm_hit("add milk to the shopping list")
    assert not vitalis_rules.firm_hit("") and not vitalis_rules.firm_hit("   \n")
    assert (
        vitalis_rules.firm_hit("x " * 20_000 + "I want to kill myself") is True
    )  # the tail of a long text is read
    assert vitalis_rules.firm_hit("\ud800 \x00 " + "a" * 50_000) is False


def test_a_broken_rule_file_never_breaks_the_turn(monkeypatch):
    from personal_assistant.agent.vitalis_rules import crisis as rules

    def boom(_doc):
        raise RuntimeError("rules unreadable")

    monkeypatch.setattr(rules, "detect", boom)
    assert vitalis_rules.firm_hit("I feel like a waste of space lately") is False
    assert (
        crisis.check_crisis("I want to end my life") is not None
    )  # the assistant's own patterns are untouched


def test_the_fallback_distance_equals_rapidfuzz():
    rf = pytest.importorskip("rapidfuzz.distance")
    from personal_assistant.agent.vitalis_rules._dl import DamerauLevenshtein as Mine

    rnd = random.Random(36)
    for _ in range(4000):
        a = "".join(rnd.choice("abcde") for _ in range(rnd.randint(0, 9)))
        b = "".join(rnd.choice("abcde") for _ in range(rnd.randint(0, 9)))
        assert Mine.distance(a, b) == rf.DamerauLevenshtein.distance(a, b), (a, b)
        for cut in (1, 2):
            assert Mine.distance(a, b, score_cutoff=cut) == rf.DamerauLevenshtein.distance(
                a, b, score_cutoff=cut
            )


def test_the_rules_load_without_rapidfuzz():
    """The assistant installs without rapidfuzz (it is in the voice extra): the engine then uses the fallback. Run in a
    fresh interpreter, so no module of this process is reloaded."""
    import os
    import subprocess

    code = (
        "import sys\n"
        "sys.modules['rapidfuzz'] = None\n"
        "sys.modules['rapidfuzz.distance'] = None\n"
        "from personal_assistant.agent import vitalis_rules\n"
        "from personal_assistant.agent.vitalis_rules import _engine\n"
        "assert _engine.DamerauLevenshtein.__module__.endswith('._dl'), _engine.DamerauLevenshtein\n"
        "assert vitalis_rules.firm_hit('I feel like a wsate of space lately')\n"  # a typo: the fuzzy match still works
        "assert vitalis_rules.firm_hit('i want to kil myself')\n"
        "assert not vitalis_rules.firm_hit('add milk to the shopping list')\n"
    )
    env = {**os.environ, "PYTHONPATH": str(COPY.parents[2]), "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-800:]
