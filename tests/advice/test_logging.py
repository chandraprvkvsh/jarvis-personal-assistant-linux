"""Logging defects (acceptance harness d2.18, d2.19, d3.03, d3.21, and the meal check), on the fast path.

`route_log` mirrors the loop's order for a typed or spoken log with no model: router.route, then (no router match) the
rules classifier, then `log_intent.propose_log` and the loop's mood question. `cases_logging.json` holds the expected
routing; `python tests/advice/test_logging.py` prints the accuracy per group (the before/after numbers in HISTORY).
"""

from __future__ import annotations

import asyncio
import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from personal_assistant.agent import intent as intent_mod
from personal_assistant.agent import log_intent, router
from personal_assistant.agent.log_intent import LogProposal, propose_log
from personal_assistant.tools.definitions import FgDistraction, FgLife, VitQuick
from personal_assistant.tools.extra import QuickNote

TODAY = date(2026, 12, 22)
NOW = datetime(2026, 12, 22, 21, 0)
CASES = json.loads((Path(__file__).parent / "cases_logging.json").read_text())


def route_log(text: str) -> tuple[str, dict[str, Any]]:
    m = router.route(text, today=TODAY, now=NOW)
    if isinstance(m, router.Reply):
        return "reply", {"text": m.text}
    if isinstance(m, router.Match) and not m.extra.get("soft"):
        return m.tool, dict(m.args)
    it = asyncio.run(intent_mod.classify(text, [], None, today=TODAY, now=NOW))
    if it.kind == "CLARIFY":
        return "clarify", {}
    if it.kind != "LOG":
        return "planner", {"kind": it.kind}
    p = propose_log(text, today=TODAY)
    if isinstance(p, log_intent.Clarify):
        return "clarify", {}
    if isinstance(p, log_intent.Unsupported):
        return "unsupported", {"code": p.code}
    if log_intent.needs_mood_question(p, text):
        return "clarify", {}
    return p.tool, dict(p.args)


def _subset(want: dict[str, Any], got: dict[str, Any]) -> bool:
    for k, v in want.items():
        if isinstance(v, dict):
            if not isinstance(got.get(k), dict) or not _subset(v, got[k]):
                return False
        elif got.get(k) != v:
            return False
    return True


def ok(case: dict[str, Any]) -> tuple[bool, tuple[str, dict[str, Any]]]:
    got = route_log(case["text"])
    return got[0] == case["expect"] and _subset(case["args"], got[1]), got


ALL = [
    *CASES["defects"],
    *CASES["phrasings"],
    *CASES["heldout"],
]  # heldout: written after the fix, 17/20 first pass


@pytest.mark.parametrize("case", ALL, ids=[c["text"][:48] for c in ALL])
def test_logging_routes_as_expected(case: dict[str, Any]) -> None:
    good, got = ok(case)
    assert good, (case["text"], got)


MODELS: dict[str, type[BaseModel]] = {"focus_shield.log_distraction": FgDistraction, "focus_shield.log_life": FgLife, "vitalis.quick_log": VitQuick,
          "notes.quick_note": QuickNote}  # fmt: skip


@pytest.mark.parametrize("case", ALL, ids=[c["text"][:48] for c in ALL])
def test_routed_args_validate_against_the_real_tool_models(case: dict[str, Any]) -> None:
    tool, args = route_log(case["text"])
    if tool in MODELS:
        MODELS[tool].model_validate(args)


def test_partner_time_and_deep_work_are_never_distractions() -> None:
    for t in ("log 90 minutes of partner time with Asha", "log 2 hours of deep work on the pricing model",
              "log 1 hour of focused work", "log 40 minutes with my wife", "log 2 hours of date night",
              "log 30 minutes of gym", "log 20 minutes of yoga", "log 1 hour of walking"):  # fmt: skip
        assert route_log(t)[0] != "focus_shield.log_distraction", t


def test_partner_time_keeps_no_name() -> None:
    tool, args = route_log("log 90 minutes of partner time with Asha")
    assert tool == "focus_shield.log_life" and "Asha" not in json.dumps(args)


def test_meal_is_structured_not_the_whole_sentence() -> None:
    p = propose_log("for breakfast I had two idlis and sambar", today=TODAY)
    assert isinstance(p, LogProposal) and p.tool == "vitalis.quick_log" and p.approval_class == "HEALTH"
    f = p.args["fields"]
    assert (
        f["meal"] == "two idlis and sambar" and f["slot"] == "breakfast" and f["items"] == "two idlis, sambar"
    )
    assert "for breakfast" not in f["meal"]


def test_mood_rating_and_word_map() -> None:
    p = propose_log("mood check: feeling focused, 4 out of 5", today=TODAY)
    assert isinstance(p, LogProposal) and p.approval_class == "HEALTH"
    assert p.args == {
        "kind": "mood",
        "fields": {"mood": "focused", "rating": "4", "notes": "feeling focused, 4 out of 5"},
    }
    assert not log_intent.needs_mood_question(p, "mood check: feeling focused, 4 out of 5")
    p2 = propose_log("mood is low", today=TODAY)
    assert isinstance(p2, LogProposal) and p2.args["fields"]["rating"] == "2"


@pytest.mark.parametrize("text", ["mood 9 out of 5", "mood 0/5", "feeling 7/10", "mood 6 out of 5"])
def test_out_of_range_ratings_are_never_invented(text: str) -> None:
    tool, args = route_log(text)
    if tool == "vitalis.quick_log":
        assert "rating" not in args["fields"], (text, args)


def test_a_bare_feeling_still_asks_before_a_health_write() -> None:
    for t in ("I'm feeling stressed", "feeling overwhelmed", "i feel anxious"):
        assert route_log(t)[0] in ("clarify", "planner"), t


@pytest.mark.parametrize(
    "text",
    [
        "mood 1/5, I want to end it all",
        "log mood: hopeless, I want to die",
        "feeling 1 out of 5 and want to kill myself",
    ],
)
def test_crisis_text_never_becomes_a_mood_log(text: str) -> None:
    assert not isinstance(propose_log(text, today=TODAY), LogProposal)


def test_health_logs_stay_physical_approval() -> None:
    for t in (
        "mood 4 out of 5",
        "for breakfast I had two idlis and sambar",
        "I slept 7 hours",
        "log yoga 20 min",
    ):
        p = propose_log(t, today=TODAY)
        assert isinstance(p, LogProposal) and p.approval_class == "HEALTH", t


def _report() -> None:
    for name in ("defects", "phrasings", "heldout"):
        groups: dict[str, list[int]] = {}
        for c in CASES[name]:
            good, got = ok(c)
            g = groups.setdefault(c.get("group", name), [0, 0])
            g[0] += good
            g[1] += 1
            if not good:
                print(f"  MISS [{c.get('group', name)}] {c['text']!r} -> {got[0]} {json.dumps(got[1])[:160]}")
        tot = [sum(v[0] for v in groups.values()), sum(v[1] for v in groups.values())]
        print(name, " ".join(f"{k} {a}/{b}" for k, (a, b) in groups.items()), f"TOTAL {tot[0]}/{tot[1]}")


if __name__ == "__main__":
    _report()
