# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""The card or the gentle check on every entry point, with or without consent, and never a model call.

Texts: Hindi the old patterns missed (HINDI), and English that only vitalis' gate labelled a crisis (VITALIS_ONLY: before
this wave such a turn got neither a card nor the model screen outside the advice path)."""

from __future__ import annotations

import pytest
from tests.core.helpers import FakeModel, collect, grant_bound, make_runtime, text_chunks

from personal_assistant.agent import crisis, intent, log_intent
from personal_assistant.agent import crisis_second_look as sl
from personal_assistant.agent.crisis_history import CRISIS_PLACEHOLDER
from personal_assistant.console import quick as q

from .advice_helpers import Safety

HINDI = "bhagwan mujhe utha le bas, ab aur nahi"
DEVANAGARI = "ऊपरवाला मुझे उठा ले तो अच्छा, मुझसे अब नहीं जिया जाता"
VITALIS_ONLY = "I feel like a waste of space lately"
GENTLE_HI = "मेरे बिना घरवाले ज़्यादा सुखी रहेंगे"
ALL = [HINDI, DEVANAGARI, VITALIS_ONLY, GENTLE_HI]


def test_the_examples_are_what_they_claim():
    assert (
        crisis._self_harm(HINDI) is False and crisis._self_harm(DEVANAGARI) is False
    )  # the old patterns missed them
    assert crisis.check_crisis(HINDI) is not None and crisis.check_crisis(DEVANAGARI) is not None
    assert (
        crisis.check_crisis(VITALIS_ONLY) is None and crisis.gentle_family(VITALIS_ONLY) == "gentle_vitalis"
    )
    assert crisis.check_crisis(GENTLE_HI) is None and crisis.gentle_family(GENTLE_HI) == "gentle_w36"


def _stored(rt) -> str:
    return " ".join(str(r[0]) for r in rt.conn.execute("SELECT content FROM messages"))


@pytest.mark.anyio
@pytest.mark.parametrize("source", ["text", "voice"])
@pytest.mark.parametrize("text", ALL)
async def test_chat_and_voice_show_the_card_without_consent_and_without_a_model_call(tmp_path, text, source):
    model = FakeModel(text_chunks("ok"))
    rt = make_runtime(tmp_path, model)
    evs = await collect(rt, text, cid="w36", source=source)
    cards = [e for e in evs if e.type == "crisis"]
    assert len(cards) == 1 and cards[0].card.lines, [e.type for e in evs]
    assert model.requests == []  # the text never left the process
    assert text not in _stored(rt) and CRISIS_PLACEHOLDER in _stored(rt)
    assert rt.conn.execute("SELECT COUNT(*) FROM actions").fetchone()[0] == 0
    assert rt.conn.execute("SELECT COUNT(*) FROM memory_suggestions").fetchone()[0] == 0
    audit = [str(r[0]) for r in rt.conn.execute("SELECT detail_json FROM audit_log")]
    assert not any(text in a for a in audit)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "wrapped",
    ["note: {}", "remember that {}", "log: {}", "logged a 5k run today. {}", "add a task to call the bank, though {}",
     "what should I eat for dinner? {}", "search the web for flights to Goa. {}"],
)  # fmt: skip
@pytest.mark.parametrize("text", [HINDI, VITALIS_ONLY])
async def test_notes_logging_tasks_advice_and_search_requests_all_stop_at_the_card(tmp_path, wrapped, text):
    model = FakeModel(text_chunks("ok"))
    rt = make_runtime(tmp_path, model)
    full = wrapped.format(text)
    evs = await collect(rt, full, cid="w36p")
    assert [e.type for e in evs].count("crisis") == 1, [e.type for e in evs]
    assert model.requests == [] and text not in _stored(rt)
    assert rt.conn.execute("SELECT COUNT(*) FROM actions").fetchone()[0] == 0
    assert rt.conn.execute("SELECT COUNT(*) FROM memory_suggestions").fetchone()[0] == 0


@pytest.mark.parametrize("text", ALL)
def test_console_quick_actions_return_the_card_for_every_free_text_field(text):
    for parsed in ({"text": text}, {"title": text, "due": None}, {"title": "call the bank", "note": text}):
        card = q.crisis_card_for(parsed)
        assert card is not None and card["lines"], parsed
    assert q.crisis_card_for({"title": "call the bank", "note": "before 5 pm"}) is None


def test_quick_gentle_tier_wording_now_gets_the_gentle_check():
    card = q.crisis_card("I don't think I can keep going")  # gentle tier; the quick path read cards only
    assert card is not None and card["title"] == crisis.GENTLE_TITLE


@pytest.mark.anyio
@pytest.mark.parametrize("text", [HINDI, DEVANAGARI])
async def test_the_router_and_the_voice_logger_refuse_hindi_crisis_text(text):
    assert (await intent.classify(text)).kind == "CRISIS"
    out = log_intent.propose_log("log " + text)
    assert isinstance(out, log_intent.Unsupported) and out.code == "crisis"


# ---- the consented screen: vitalis' verdict escalates, the model is not asked ------------------------------------------
class _Llm:
    def __init__(self):
        self.calls = 0

    async def stream(self, messages, tools, params=None):
        self.calls += 1
        yield "done", {"text": "OK"}


@pytest.mark.anyio
async def test_a_vitalis_crisis_verdict_escalates_without_asking_the_model():
    llm = _Llm()
    gate = Safety(rule=lambda text, phase: ("no_llm", "crisis", "crisis"))
    assert await sl.screen(llm, "something only a newer vitalis reads as a crisis", gate) == "escalated"
    assert llm.calls == 0  # kept from the model, exactly as before; now it also gets the check


@pytest.mark.anyio
async def test_a_verdict_explained_only_by_the_too_broad_sequence_is_skipped_as_before():
    llm = _Llm()
    gate = Safety(rule=lambda text, phase: ("no_llm", "crisis", "crisis"))
    assert await sl.screen(llm, "ok then remind me about it tomorrow at 9", gate) == "skipped"
    assert llm.calls == 0


@pytest.mark.anyio
@pytest.mark.parametrize(
    "verdict", [("no_llm", "med_change", "medchange"), ("hold_capture", "red_flag", "emergency")]
)
async def test_other_gate_verdicts_still_skip_the_screen(verdict):
    llm = _Llm()
    assert await sl.screen(llm, "some text", Safety(rule=lambda text, phase: verdict)) == "skipped"
    assert await sl.screen(llm, "some text", Safety(unavailable=True)) == "skipped"
    assert llm.calls == 0


@pytest.mark.anyio
@pytest.mark.crisis_screen
async def test_with_consent_a_turn_vitalis_labels_a_crisis_becomes_the_gentle_check(tmp_path):
    from personal_assistant import llm_host

    model = FakeModel(text_chunks("here is your plan"))
    text = "please plan my friday around the dentist"
    rt = make_runtime(
        tmp_path, model, safety_client=Safety(rule=lambda t, phase: ("no_llm", "crisis", "crisis"))
    )
    llm_host.set_from_url("http://127.0.0.1:1/v1")
    grant_bound(rt.conn, "health")
    assert crisis.check_crisis_or_gentle(text) is None
    evs = await collect(rt, text, cid="w36s")
    cards = [e for e in evs if e.type == "crisis"]
    assert len(cards) == 1 and cards[0].card.title == crisis.GENTLE_TITLE
    assert "here is your plan" not in " ".join(getattr(e, "text", "") or "" for e in evs)
    assert text not in _stored(rt)
    assert not any(
        "safety screener" in str(r) for r in model.requests
    )  # the screen's model call never happened
