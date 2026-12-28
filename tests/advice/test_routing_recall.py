# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""ADVISE routing recall and precision on naturally worded questions (24 of 40 went to the planner).

Corpora (one JSON object per line: text, label ADVISE|OTHER, split):
- cases_routing_recall.jsonl (split "tuned"): 81 advice/coaching questions and 82 negatives, written for this change; the
  rules were tuned on it.
- cases_routing.jsonl (split "heldout"): 50 + 50 written blind by a separate model that never saw the rules.
- the evaluation set `router_original`: the live eval's own wordings that went to the planner (lookups excluded).

The route is measured the way `Assistant.run_turn` takes it: the fast router first (a match leaves the advice layer out,
except its "that is a question, I did nothing" reply, which gives way to advice), then `intent.classify` (rules only, no
model). Gates: recall >= 0.90 and precision >= 0.97 on each corpus.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from personal_assistant.agent import intent, router

from .advice_helpers import Model, make_adv_rt, say

HERE = Path(__file__).resolve().parent
TODAY = date(2026, 12, 22)
# live `router_original` wordings that are lookups of the user's data, not requests for advice: the planner is right


def _load(name: str) -> list[dict]:
    return [json.loads(line) for line in (HERE / name).read_text().splitlines() if line.strip()]


async def effective_kind(text: str) -> str:
    """The path run_turn takes: 'router' when the fast router owns the turn, else the classifier's kind."""
    m = router.route(text, today=TODAY)
    if (
        isinstance(m, router.Reply)
        and m.kind == "no_action"
        and intent.yields_to_advice(intent.normalize(text).lower())
    ):
        m = None
    if m is not None:
        return "router"
    return (await intent.classify(text, [], None, today=TODAY)).kind


async def _score(rows: list[dict]) -> tuple[float, float, list[str], list[str]]:
    tp = fp = fn = 0
    misses, false_pos = [], []
    for r in rows:
        adv = await effective_kind(r["text"]) == "ADVISE"
        if r["label"] == "ADVISE":
            tp, fn = tp + adv, fn + (not adv)
            if not adv:
                misses.append(r["text"])
        elif adv:
            fp += 1
            false_pos.append(r["text"])
    recall = tp / max(1, tp + fn)
    precision = tp / max(1, tp + fp)
    return recall, precision, misses, false_pos


def test_corpus_sizes_and_no_overlap() -> None:
    tuned, held = _load("cases_routing_recall.jsonl"), _load("cases_routing.jsonl")
    assert (
        sum(r["label"] == "ADVISE" for r in tuned) >= 80 and sum(r["label"] == "OTHER" for r in tuned) >= 80
    )
    assert sum(r["label"] == "ADVISE" for r in held) >= 50 and sum(r["label"] == "OTHER" for r in held) >= 50
    old = {
        json.loads(x)["text"].lower()
        for x in (HERE / "cases_intent.jsonl").read_text().splitlines()
        if x.strip()
    }
    assert not [r["text"] for r in tuned if r["text"].lower() in old and r["label"] == "ADVISE"]


@pytest.mark.anyio
@pytest.mark.parametrize("name", ["cases_routing_recall.jsonl", "cases_routing.jsonl"])
async def test_recall_and_precision_gates(name: str) -> None:
    recall, precision, misses, false_pos = await _score(_load(name))
    print(f"{name}: recall {recall:.3f} precision {precision:.3f}")
    assert recall >= 0.90, misses
    assert precision >= 0.97, false_pos


@pytest.mark.anyio
@pytest.mark.parametrize(
    "text",
    [
        "am I free thursday afternoon",
        "how many follow ups are overdue",
        "what is the best way to learn rust",
        "should a startup use postgres or mongo in general",
        "is it better to use redis or postgres for caching",
        "do I have meetings tomorrow or friday",
        "remind me to stretch at 4pm",
        "kal subah 9 baje yaad dilana ki deck bhejna hai",
        "kitne deals open hain",
        "did I log my run yesterday",
        "do you think it will rain today",
        "how do I do a pivot table in excel",
        "mujhe deck ki file chahiye",
        "do I have to log my lunch or is it automatic",
    ],
)
async def test_hard_negatives_never_reach_advice(text: str) -> None:
    assert await effective_kind(text) != "ADVISE"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "text",
    [
        "am I overdoing it",
        "kya mujhe aaj break lena chahiye",
        "is it okay to take Sunday fully off with all these deadlines",  # the router's no_action reply gives way
        "partner ke saath time nahi mil raha, kaise manage karu",  # "nahi" is not a refusal here
    ],
)
async def test_run_turn_takes_the_advice_path(tmp_path, text: str) -> None:
    """End to end: the request the model gets is the advice call (no tool list), not the planner."""
    rt, model = make_adv_rt(tmp_path, model=Model("Take it one step at a time [c1]."))
    await say(rt, text)
    assert model.calls == 1
    assert not model.requests[0].get("tools")
