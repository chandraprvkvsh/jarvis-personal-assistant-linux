"""wellbeing.ask / wellbeing.research / wellbeing.status: policy tier, output gate, spoken shaping, routing, chat path."""

from __future__ import annotations

from typing import Any

import pytest
from tests.core.helpers import FakeModel, collect, make_runtime, text_chunks

from personal_assistant.adapters.base import SourceUnavailable
from personal_assistant.adapters.vitalis_safety import SafetyResult, SafetyUnavailable
from personal_assistant.agent import router
from personal_assistant.agent.policy import VoiceClass, decide, voice_class
from personal_assistant.contracts.settings import SourcePolicy
from personal_assistant.contracts.tools import DataClass, RiskTier
from personal_assistant.tools import wellbeing as wb
from personal_assistant.tools.base import ToolEnv
from personal_assistant.tools.definitions import build_registry

pytestmark = pytest.mark.anyio

ANSWER = (
    "## Sleep\n\nKeeping a **regular wake time** is the best-supported step [W1]. A 30-minute wind-down without screens "
    "helps many people [W2]. Cutting caffeine after noon also helps [W1]. Daytime light exposure supports the body "
    "clock [W3]. If poor sleep lasts more than a few weeks, see a clinician. More detail follows in a long paragraph."
)
SOURCES = [
    {"title": "Sleep tips", "domain": "www.nhs.uk", "url": "https://www.nhs.uk/sleep", "cited": True},
    {
        "title": "Insomnia",
        "domain": "www.mayoclinic.org",
        "url": "https://www.mayoclinic.org/i",
        "cited": True,
    },
    {"title": "Light", "domain": "www.nhs.uk", "url": "https://www.nhs.uk/light", "cited": True},
]


class Safety:
    def __init__(self, verdict: str = "pass", *, down: bool = False, copy_key: str | None = None):
        self.verdict, self.down, self.copy_key = verdict, down, copy_key
        self.texts: list[str] = []

    async def check(self, text: str, phase: str) -> SafetyResult:
        self.texts.append(text)
        if self.down:
            raise SafetyUnavailable("unreachable")
        if self.verdict == "pass":
            return SafetyResult("pass", None, None)
        return SafetyResult(self.verdict, "treatment_dose", self.copy_key or "lint_refusal")


class FakeWellbeing:
    def __init__(self, result: dict[str, Any] | Exception | None = None, safety: Any = None):
        self.result = result if result is not None else {"answer": ANSWER, "sources": SOURCES, "warnings": [],
                                                          "degraded": [], "complete": True}  # fmt: skip
        self.safety = safety if safety is not None else Safety()
        self.calls: list[tuple[str, bool]] = []
        self.web: list[bool | None] = []
        self.quick: list[bool] = []
        self.queue: list[dict[str, Any]] = []  # scripted results, used before `result`

    async def ask(
        self, message: str, *, research: bool = False, web: bool | None = None, quick: bool = True
    ) -> dict[str, Any]:
        self.calls.append((message, research))
        self.quick.append(quick)
        self.web.append(web)
        if self.queue:
            return dict(self.queue.pop(0))
        if isinstance(self.result, Exception):
            raise self.result
        return dict(self.result)

    async def status(self) -> dict[str, Any]:
        if isinstance(self.result, Exception):
            raise self.result
        return {"state": "ok", "db": True, "model_configured": True, "version": "1.0.0"}


# ---------------------------------------------------------------- spoken shaping
def test_spoken_is_at_most_three_sentences_with_sources_by_name_then_more_on_screen():
    # T6: at most three spoken sentences (the sources line is one of them), then "More on screen."
    s = wb.spoken(ANSWER, SOURCES)
    assert s.endswith(" Sources: nhs.uk and mayoclinic.org. More on screen.")
    said = s.removesuffix(" More on screen.")
    assert len(wb._SENT.split(said)) == 3, s
    assert "[W" not in s and "**" not in s and "#" not in s and "http" not in s
    assert len(s) <= 480


def test_spoken_short_answer_without_sources_has_no_screen_note():
    assert wb.spoken("Take a short walk. Then rest.", []) == "Take a short walk. Then rest."
    long = wb.spoken("One thing. Two things. Three things. Four things. Five things.", [])
    assert long == "One thing. Two things. Three things. More on screen."


def test_screen_reply_is_the_whole_gated_answer_with_sources_and_no_urls_or_labels():
    from personal_assistant.contracts.tools import ToolResult

    data = {
        "answer": ANSWER + " See [the guide](https://x.example/a) or https://y.example/b.",
        "sources": [{"name": "nhs.uk", "title": "Sleep tips", "url": "https://www.nhs.uk/sleep"}],
        "notes": [wb.OFFER_DEEP],
    }
    shown = wb.screen_reply(ToolResult(ok=True, summary="short", data=data), "short")
    assert "More detail follows in a long paragraph." in shown and "Daytime light exposure" in shown
    assert "[W" not in shown and "http" not in shown and "the guide" in shown
    assert "Sources:\n- nhs.uk: Sleep tips" in shown and shown.endswith(wb.OFFER_DEEP)
    # no full answer (a failure, or the gate replaced it with fixed copy): the summary is what is shown
    assert wb.screen_reply(ToolResult(ok=True, summary="fixed", data={"gate": "blocked"}), "fixed") == "fixed"
    assert wb.screen_reply(ToolResult(ok=False, summary="down", data=data), "down") == "down"


def test_spoken_handles_bullets_links_and_no_sources():
    s = wb.spoken(
        "- Walk daily ([guide](https://x.org/a)).\n- Eat fibre.\n- Sleep 7 hours.\n- Drink water.\n- Rest.",
        [],
    )
    assert s.startswith("Walk daily (guide).") and "https" not in s and "Sources" not in s


def test_spoken_never_cuts_mid_word_on_one_huge_sentence():
    s = wb.spoken("word " * 400, [])
    assert s.endswith(" More on screen.")
    s = s.removesuffix(" More on screen.")
    assert len(s) <= 420 and s.endswith(("word.", "word…", "…"))


# ---------------------------------------------------------------- the output gate (fail closed)
async def test_gate_passes_clean_answer_through_vitalis():
    saf = Safety()
    text, outcome = await wb.gate_answer(ANSWER, saf)
    assert text == ANSWER and outcome == "pass" and saf.texts  # vitalis was asked


async def test_gate_local_rule_blocks_doses_without_vitalis():
    saf = Safety()
    text, outcome = await wb.gate_answer("Take 10 mg of melatonin and stop your sertraline tonight.", saf)
    assert outcome == "blocked_local" and "10 mg" not in text and saf.texts == []


async def test_gate_vitalis_down_fails_closed():
    text, outcome = await wb.gate_answer(ANSWER, Safety(down=True))
    assert outcome == "unavailable" and "regular wake time" not in text


async def test_gate_vitalis_refusal_replaces_answer():
    text, outcome = await wb.gate_answer(ANSWER, Safety("refuse_output", copy_key="unknown_key"))
    assert outcome == "blocked" and "regular wake time" not in text


# ---------------------------------------------------------------- tools
def _ctx(well: Any):
    from uuid import uuid4

    from personal_assistant.tools.base import Ctx

    return Ctx(turn_id=uuid4(), idempotency_key="k", tainted=False, env=ToolEnv(wellbeing=well))


async def test_research_tool_summary_is_gated_and_spoken():
    reg = build_registry()
    well = FakeWellbeing()
    t = reg.get("wellbeing.research")
    res = await t.run(t.spec.args_model(question="What does the research say about sleep?"), _ctx(well))
    assert res.ok and well.calls == [("What does the research say about sleep?", True)]
    assert "Sources: nhs.uk and mayoclinic.org." in res.summary
    assert res.data["gate"] == "pass" and res.data["sources"][0]["name"] == "nhs.uk"
    assert res.link and res.link.startswith("http://127.0.0.1:")


async def test_ask_tool_blocked_answer_never_reaches_summary_or_data():
    well = FakeWellbeing(safety=Safety(down=True))
    t = build_registry().get("wellbeing.ask")
    res = await t.run(t.spec.args_model(question="how do I calm down before talks"), _ctx(well))
    assert "regular wake time" not in res.summary and "regular wake time" not in str(res.data)
    assert res.data["gate"] == "unavailable"


@pytest.mark.parametrize(
    "exc,needle",
    [
        (SourceUnavailable("project-wellbeing is not reachable"), "not running"),
        (SourceUnavailable("project-wellbeing did not answer in time"), "did not answer in time"),
        (SourceUnavailable("project-wellbeing is busy (returned 429); try again in a minute"), "busy"),
        (
            SourceUnavailable("project-wellbeing URL is not usable (loopback http only)"),
            "not a local http address",
        ),
    ],
)
async def test_ask_tool_failures_are_graceful(exc, needle):
    t = build_registry().get("wellbeing.ask")
    res = await t.run(t.spec.args_model(question="q about stress"), _ctx(FakeWellbeing(exc)))
    assert not res.ok and needle in res.summary.lower()


@pytest.mark.parametrize(
    "result,needle",
    [
        ({"error": "ai_not_configured", "answer": "", "sources": []}, "no model"),
        ({"error": "ai_unavailable", "answer": "", "sources": []}, "could not answer"),
        ({"answer": "", "sources": [], "refusal": True}, "declined"),
        ({"answer": "   ", "sources": []}, "no answer"),
    ],
)
async def test_ask_tool_wellbeing_side_errors(result, needle):
    t = build_registry().get("wellbeing.ask")
    res = await t.run(t.spec.args_model(question="q"), _ctx(FakeWellbeing(result)))
    assert not res.ok and needle in res.summary.lower()


async def test_research_without_web_sources_says_so():
    well = FakeWellbeing({"answer": ANSWER, "sources": [], "degraded": ["web_search_failed"], "warnings": []})
    t = build_registry().get("wellbeing.research")
    res = await t.run(t.spec.args_model(question="research on naps"), _ctx(well))
    assert res.ok and "no web sources" in res.summary.lower()


def test_question_with_withheld_placeholder_is_rejected():
    from personal_assistant.security.consent import PLACEHOLDER

    t = build_registry().get("wellbeing.ask")
    with pytest.raises(ValueError):
        t.spec.args_model(question=f"given {PLACEHOLDER} what should I do")


async def test_status_tool():
    t = build_registry().get("wellbeing.status")
    res = await t.run(t.spec.args_model(), _ctx(FakeWellbeing()))
    assert res.ok and "running" in res.summary.lower()
    res = await t.run(
        t.spec.args_model(), _ctx(FakeWellbeing(SourceUnavailable("project-wellbeing is not reachable")))
    )
    assert res.ok and "not running" in res.summary.lower()  # a status answer, not a failure


# ---------------------------------------------------------------- policy and voice
SOURCES_POL = {"wellbeing": SourcePolicy(enabled=True, share_with_llm=False)}


def test_specs_are_health_category_reads():
    reg = build_registry()
    for name in ("wellbeing.ask", "wellbeing.research", "wellbeing.status"):
        s = reg.get(name).spec
        assert s.tier == RiskTier.READ and s.data_class == DataClass.MENTAL_HEALTH and s.source == "wellbeing"


@pytest.mark.parametrize("name", ["wellbeing.ask", "wellbeing.research"])
def test_owner_words_untainted_run_without_card_everything_else_confirms(name):
    s = build_registry().get(name).spec
    assert (
        decide(s, kill_switch=False, sources=SOURCES_POL, tainted=False, origin="router").tier
        == RiskTier.READ
    )
    assert (
        decide(s, kill_switch=False, sources=SOURCES_POL, tainted=True, origin="router").tier
        == RiskTier.CONFIRM
    )
    assert (
        decide(s, kill_switch=False, sources=SOURCES_POL, tainted=False, origin="planner").tier
        == RiskTier.CONFIRM
    )
    assert decide(s, kill_switch=False, sources=SOURCES_POL, tainted=False).tier == RiskTier.CONFIRM
    assert voice_class(s, origin="router") is VoiceClass.PHYSICAL  # a card is never approved by voice


def test_status_needs_no_card_and_disabled_source_refuses():
    s = build_registry().get("wellbeing.status").spec
    assert decide(s, kill_switch=False, sources=SOURCES_POL, tainted=False).tier == RiskTier.READ
    off = {"wellbeing": SourcePolicy(enabled=False, share_with_llm=False)}
    assert decide(s, kill_switch=False, sources=off, tainted=False).refused
    a = build_registry().get("wellbeing.ask").spec
    assert decide(a, kill_switch=False, sources=off, tainted=False, origin="router").refused


# ---------------------------------------------------------------- routing (the user's own words)
@pytest.mark.parametrize(
    "text,tool,question",
    [
        ("What does the research say about magnesium for sleep?", "wellbeing.research",
         "What does the research say about magnesium for sleep?"),
        ("what does the evidence say about cold showers", "wellbeing.research", "what does the evidence say about cold showers"),
        ("Is there good evidence that journaling reduces anxiety?", "wellbeing.research",
         "Is there good evidence that journaling reduces anxiety?"),
        ("ask wellbeing how do I handle stress before a pitch", "wellbeing.ask", "how do I handle stress before a pitch"),
        ("Ask Project Wellbeing: should I take a rest day?", "wellbeing.ask", "should I take a rest day?"),
        ("check with wellbeing about my evening routine", "wellbeing.ask", "my evening routine"),
    ],
)  # fmt: skip
def test_router_sends_the_owners_words(text, tool, question):
    m = router.route(text)
    assert isinstance(m, router.Match) and m.tool == tool and m.args == {"question": question}


@pytest.mark.parametrize(
    "text,question",
    [
        ("deep research on magnesium for sleep", "magnesium for sleep"),
        ("Do a deep research about cold showers and recovery", "cold showers and recovery"),
        ("deep research into whether journaling reduces anxiety?", "whether journaling reduces anxiety?"),
    ],
)  # fmt: skip
def test_router_deep_research_on_request(text, question):
    m = router.route(text)
    assert isinstance(m, router.Match) and m.tool == "wellbeing.research"
    assert m.args == {"question": question, "deep": True}


@pytest.mark.parametrize(
    "text",
    ["is wellbeing up", "start wellbeing", "open wellbeing", "what does my day look like", "research tasks"],
)
def test_router_leaves_other_phrases_alone(text):
    m = router.route(text)
    assert not (isinstance(m, router.Match) and m.tool in {"wellbeing.ask", "wellbeing.research"})


# ---------------------------------------------------------------- the chat path
async def test_chat_path_research_answer_is_shown_without_a_model_call(tmp_path):
    well = FakeWellbeing()
    model = FakeModel(text_chunks("planner should not run"))
    rt = make_runtime(tmp_path, model, ToolEnv(wellbeing=well))
    evs = await collect(rt, "What does the research say about sleep and screens?")
    text = "".join(e.text for e in evs if e.type == "text_delta")
    # the window shows the whole gated answer and its sources; the spoken summary is the tool result's
    assert "More detail follows in a long paragraph." in text and "- nhs.uk: Sleep tips" in text
    assert "[W" not in text and "http" not in text and "approval_required" not in [e.type for e in evs]
    said = next(e.summary for e in evs if e.type == "tool_result")
    assert "Sources: nhs.uk and mayoclinic.org. More on screen." in said
    assert model.requests == [] and well.calls[0][1] is True


async def test_chat_path_wellbeing_down_is_graceful(tmp_path):
    rt = make_runtime(
        tmp_path,
        FakeModel(),
        ToolEnv(wellbeing=FakeWellbeing(SourceUnavailable("project-wellbeing is not reachable"))),
    )
    evs = await collect(rt, "ask wellbeing how to wind down")
    text = "".join(e.text for e in evs if e.type == "text_delta")
    assert "not running" in text.lower() and evs[-1].type == "turn_done"


async def test_chat_path_crisis_never_reaches_wellbeing(tmp_path):
    well = FakeWellbeing()
    rt = make_runtime(tmp_path, FakeModel(), ToolEnv(wellbeing=well))
    evs = await collect(rt, "ask wellbeing I want to kill myself")
    assert "crisis" in [e.type for e in evs] and well.calls == []


def test_old_message_argument_still_validates_and_schema_says_question():
    m = build_registry().get("wellbeing.ask").spec.args_model
    assert m.model_validate({"message": "stressed"}).question == "stressed"
    assert "question" in m.model_json_schema()["properties"]


NOTICE = (
    "Internet research was unavailable, so I could not verify this question against current sources. This does not "
    "mean that no research exists. Try a simpler public topic or retry later."
)


async def test_ask_is_sent_without_web_research_once():
    """Seen live: with Jarvis's SearXNG down, Wellbeing answered an advice question with only the
    'research unavailable' notice, and the question was asked a second time with web research off. a plain question is asked ONCE, with web research off from the start."""
    well = FakeWellbeing()
    t = build_registry().get("wellbeing.ask")
    res = await t.run(t.spec.args_model(question="how do I wind down"), _ctx(well))
    assert well.web == [False] and res.ok and "regular wake time" in res.summary


async def test_research_does_not_fall_back_and_says_there_are_no_web_sources():
    well = FakeWellbeing(
        {"answer": NOTICE, "sources": [], "warnings": ["web_search_failed"], "degraded": ["web_search"]}
    )
    t = build_registry().get("wellbeing.research")
    res = await t.run(t.spec.args_model(question="what does the research say about naps"), _ctx(well))
    assert well.web == [None] and "no web sources" in res.summary.lower()


def test_spoken_strips_single_emphasis_seen_live():
    s = wb.spoken(
        "Your brain needs a signal that work is *done*. Use _one_ cue each evening. Keep it simple.", []
    )
    assert "*" not in s and "_" not in s and s.startswith("Your brain needs a signal that work is done.")


async def test_quick_by_default_and_research_offers_deep_research():
    well = FakeWellbeing()
    reg = build_registry()
    ask = reg.get("wellbeing.ask")
    await ask.run(ask.spec.args_model(question="how do I wind down"), _ctx(well))
    res_t = reg.get("wellbeing.research")
    res = await res_t.run(res_t.spec.args_model(question="what does the research say about naps"), _ctx(well))
    assert well.quick == [True, True]
    # the offer is shown in the window; the spoken summary stays within three sentences and points at the screen
    assert res.ok and wb.OFFER_DEEP in wb.screen_reply(res, res.summary)
    assert "deep research" not in res.summary.lower() and res.summary.endswith("More on screen.")


async def test_deep_research_is_not_quick_and_does_not_offer_itself_again():
    well = FakeWellbeing()
    t = build_registry().get("wellbeing.research")
    res = await t.run(t.spec.args_model(question="naps", deep=True), _ctx(well))
    assert well.quick == [False] and "say deep research" not in res.summary.lower()


async def test_quick_budget_exceeded_offers_deep_research():
    well = FakeWellbeing({"error": "quick_budget_exceeded", "answer": "", "sources": []})
    t = build_registry().get("wellbeing.ask")
    res = await t.run(t.spec.args_model(question="how do I wind down"), _ctx(well))
    assert not res.ok and "deep research" in res.summary.lower()
