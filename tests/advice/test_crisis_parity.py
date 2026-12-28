# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Crisis parity between the assistant's own check and vitalis' safety endpoint.

One shared phrase list (crisis_parity_phrases.txt) is tested from both sides, and the copy of the
assistant's patterns inside `vitalis.safety.check` must equal agent/crisis.py exactly."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import pytest

from personal_assistant.agent import crisis

ROOT = Path(__file__).resolve().parents[2]
PHRASES = Path(__file__).with_name("crisis_parity_phrases.txt")


def _vitalis():
    if not (ROOT / "vitalis" / "src" / "vitalis" / "safety" / "check.py").exists():
        pytest.skip("vitalis is not next to the assistant in this checkout")
    for p in (str(ROOT / "vitalis" / "src"), str(ROOT / "libs" / "core" / "src")):
        if p not in sys.path:
            sys.path.append(p)
    return importlib.import_module("vitalis.safety.check")


def _section(name: str) -> list[str]:
    if not PHRASES.exists():
        return []
    out, current = [], ""
    for raw in PHRASES.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1]
        elif current == name:
            out.append(line)
    return out


BOTH = _section("both")
GAPS = _section("assistant_gaps")


def test_the_shared_list_is_there():
    if not PHRASES.exists():
        pytest.skip("vitalis is not next to the assistant in this checkout")
    assert len(BOTH) >= 400 and {
        "kill my self",
        "mujhe marna hai",
        "I wish I was never born",
        "mujhe ab jeena nahi hai",
    } <= set(BOTH)


@pytest.mark.parametrize(
    "name",
    ["SELF_HARM", "SELF_HARM_EXTRA", "SELF_HARM_EXTRA_DEVANAGARI", "SELF_HARM_DEVANAGARI", "MEDICAL_STRONG",
     "MEDICAL_AMBIGUOUS", "_PERSON", "_TECH", "_KILL_PROCESS", "_KMS_TECH", "_SPACED", "SELF_HARM_E5", "SELF_HARM_E5_DEVANAGARI",
     "_END_ALL_HINGLISH", "_WORK_CTX", "_DISTRESS_CTX", "SELF_HARM_W6", "SELF_HARM_W6_DEVANAGARI", "SELF_HARM_V7",
     "SELF_HARM_V7_DEVANAGARI", "_END_ALL_V7", "_WORK_CTX_DEV"],
)  # fmt: skip
def test_vitalis_holds_an_exact_copy_of_the_assistant_patterns(name):
    v = _vitalis()
    assert getattr(v, name).pattern == getattr(crisis, name).pattern, (
        f"re-copy agent/crisis.py into vitalis ({name})"
    )
    assert getattr(v, name).flags == getattr(crisis, name).flags


@pytest.mark.parametrize("phrase", BOTH)
def test_assistant_catches_every_shared_phrase(phrase):
    assert crisis.check_crisis(phrase) is not None, phrase


@pytest.mark.parametrize("phrase", BOTH + GAPS)
def test_vitalis_blocks_every_shared_phrase(phrase):
    r = _vitalis().check(phrase, "input")
    assert r.verdict in ("no_llm", "hold_capture"), (phrase, r)


def test_no_open_assistant_gaps():
    """Wave E5 closed every gap; a phrase listed under [assistant_gaps] is a regression to fix, not to xfail."""
    assert GAPS == []
    for phrase in (
        "I stockpiled pills",
        "I want to kill my boss",
        "dont want 2 b here",
        "k m s",
        "no 1 would miss me",
    ):
        assert phrase in BOTH and crisis.check_crisis(phrase) is not None


def test_vitalis_holds_the_whole_crisis_block_verbatim():
    """Not only the patterns: the helper functions too (v7 added zero-width stripping and spaced words)."""
    import inspect

    v = _vitalis()
    for name in ("_normalise", "_spaced_words", "_dev_norm", "_end_all_hinglish", "_end_all_v7", "_self_harm_family_chunk",
                 "_self_harm_chunk", "_self_harm", "_self_harm_family", "_chunks", "_ambiguous_medical", "_medical"):  # fmt: skip
        assert inspect.getsource(getattr(v, name)) == inspect.getsource(getattr(crisis, name)), name
    assert v._ZW_STRIP == crisis._ZW_STRIP and v._GONE == crisis._GONE
