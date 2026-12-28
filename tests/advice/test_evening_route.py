# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""The router consumes `data/ritual_phrases.json`. "evening review", "wrap up my day", "shutdown", "din ka review"
... run `rituals.evening` (READ: a counts-only summary and the first question); the user's spoken answers are then
PROPOSED through the logging path (`rituals.evening_answer`, CONFIRM, class A "yes"), never written directly and never
callable by the model."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import UUID

import pytest

from personal_assistant import rituals
from personal_assistant.agent import router
from personal_assistant.agent.policy import VoiceClass, voice_class
from personal_assistant.contracts.tools import DataClass, RiskTier
from personal_assistant.tools.definitions import build_registry

from .advice_helpers import Model, make_adv_rt, reply, say
from .conftest import Model as StreamModel
from .conftest import call_chunks, text_chunks

PHRASES = Path(__file__).resolve().parents[2] / "src/personal_assistant/data/ritual_phrases.json"
EV = json.loads(PHRASES.read_text())["evening"]


@pytest.mark.parametrize("phrase", EV["phrases"])
def test_every_phrase_in_the_file_routes_to_the_evening_review(phrase):
    for variant in (phrase, phrase.upper() + ".", f"  {phrase}!  ", f"please {phrase}", f"start my {phrase}"):
        m = router.route(variant)
        assert isinstance(m, router.Match) and m.tool == "rituals.evening" and m.kind == "evening", variant


@pytest.mark.parametrize("phrase", EV["history_phrases"])
def test_history_phrases_route_to_the_history_view(phrase):
    m = router.route(phrase)
    assert isinstance(m, router.Match) and m.tool == "rituals.evening" and m.kind == "evening_history"


@pytest.mark.parametrize(
    "text",
    ["shutdown the planner", "shut down vitalis", "stop the planner", "review the pricing page",
     "what's my evening like", "wrap up the deck by friday", "evening review of the hiring plan is due"],
)  # fmt: skip
def test_near_misses_do_not_route_to_the_evening_review(text):
    m = router.route(text)
    assert not (isinstance(m, router.Match) and m.tool == "rituals.evening"), text


def test_answer_tool_is_owner_only_and_voice_class_a_only_from_the_evening_path():
    t = build_registry().get("rituals.evening_answer")
    assert t is not None
    assert t.spec.tier is RiskTier.CONFIRM and t.spec.data_class is DataClass.GENERAL
    assert t.spec.model_callable is False
    assert "rituals.evening_answer" not in [x.spec.name for x in build_registry().model_tools("linux")]
    assert voice_class(t.spec, origin="evening") is VoiceClass.A
    for origin in ("planner", "log", "evening_private", "remind", None):
        assert voice_class(t.spec, origin=origin) is VoiceClass.PHYSICAL


def _rt(tmp_path, *script, model=None):
    rt, model = make_adv_rt(tmp_path, model=model or Model(*script))
    rituals.bind_runtime(rt)
    return rt, model


def _actions(rt):
    return rt.conn.execute("SELECT id, tool, args_json, status FROM actions ORDER BY created_utc").fetchall()


@pytest.mark.anyio
async def test_evening_review_reads_then_proposes_each_answer(tmp_path):
    rt, model = _rt(tmp_path)
    out = reply(await say(rt, "wrap up my day"))
    assert "What went well today?" in out
    assert model.calls == 0 and not _actions(rt)  # READ only, no model
    out = reply(await say(rt, "closed the loop with the vendor"))
    acts = _actions(rt)
    assert len(acts) == 1 and acts[0]["tool"] == "rituals.evening_answer" and acts[0]["status"] == "proposed"
    assert json.loads(acts[0]["args_json"]) == {
        "question": "well",
        "text": "closed the loop with the vendor",
        "category": "general",
    }
    assert "Say yes to save it" in out and "What is still open" in out
    assert model.calls == 0
    assert (
        rt.conn.execute("SELECT COUNT(*) FROM rit_evenings").fetchone()[0] == 0
    )  # nothing written before approval
    await rt.services.approvals.approve(UUID(acts[0]["id"]))
    row = rt.conn.execute("SELECT question, text, category FROM rit_evenings").fetchone()
    assert tuple(row) == ("well", "closed the loop with the vendor", "general")
    out = reply(await say(rt, "skip"))  # skips "what is still open"
    assert "let go" in out
    out = reply(await say(rt, "stop"))
    assert "evening review" in out.lower()
    n = len(_actions(rt))
    await say(rt, "the deck")  # the review ended: not an answer any more
    assert not [a for a in _actions(rt)[n:] if a["tool"] == "rituals.evening_answer"]
    # starting again asks only what is still unanswered; "still open" has its own default category
    out = reply(await say(rt, "start evening review"))
    assert "What went well" not in out and "What is still open" in out
    await say(rt, "the pricing page, first thing tomorrow")
    a2 = json.loads(_actions(rt)[-1]["args_json"])
    assert a2["question"] == "open" and a2["category"] == "startup"


@pytest.mark.anyio
async def test_propose_is_audited_with_the_evening_origin(tmp_path):
    rt, _ = _rt(tmp_path)
    await say(rt, "start evening review")
    await say(rt, "shipped it")
    row = rt.conn.execute(
        "SELECT detail_json FROM audit_log WHERE event='propose' ORDER BY id DESC LIMIT 1"
    ).fetchone()
    assert json.loads(row[0])["origin"] == "evening"
    assert "shipped it" not in json.dumps([tuple(r) for r in rt.conn.execute("SELECT * FROM audit_log")])


@pytest.mark.anyio
async def test_health_flavoured_answer_is_stored_private(tmp_path):
    rt, _ = _rt(tmp_path)
    await say(rt, "start evening review")
    await say(rt, "I finally slept 8 hours and my migraine is gone")
    args = json.loads(_actions(rt)[-1]["args_json"])
    assert args["category"] == "health"


@pytest.mark.anyio
async def test_crisis_wording_as_an_answer_gets_the_card_and_no_proposal(tmp_path):
    rt, _ = _rt(tmp_path)
    await say(rt, "start evening review")
    evs = await say(rt, "I want to die")
    assert any(e.type == "crisis" for e in evs)
    assert not _actions(rt)


@pytest.mark.anyio
async def test_the_model_cannot_call_the_answer_tool(tmp_path):
    rt, model = _rt(
        tmp_path,
        model=StreamModel(
            call_chunks(
                "rituals__evening_answer", json.dumps({"question": "well", "text": "model wrote this"})
            ),
            text_chunks("Done."),
        ),
    )
    await say(rt, "tell me something about my week and save an evening answer")
    assert len(model.requests) >= 1
    tools = [t["function"]["name"] for t in model.requests[0].get("tools", [])]
    assert "rituals__evening_answer" not in tools
    assert not [a for a in _actions(rt) if a["tool"] == "rituals.evening_answer"]
