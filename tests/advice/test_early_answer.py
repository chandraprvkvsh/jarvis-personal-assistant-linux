# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""The first sentences of an advice answer are shown while the model writes the rest, each only after the checks the
finished answer gets; and the model server reads the fixed start of the prompts before the user's first turn."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from personal_assistant.adapters.vitalis_safety import SafetyResult
from personal_assistant.agent import advise as advise_mod
from personal_assistant.agent import llm as llm_mod
from personal_assistant.agent.advise import CUT_SHORT, NO_NUMBER
from personal_assistant.agent.prompt import advice_system_prompt, system_prompt
from personal_assistant.agent.record_grounding import evidence
from personal_assistant.config import LLMConfig

from .advice_helpers import NOW, Safety, make_adv_rt, say
from .conftest import LAN_URL

pytestmark = pytest.mark.anyio
_INTENT = SimpleNamespace(domains=(), sensitivities=())
TASKS = [
    {"id": i, "title": t, "due_date": "2026-12-24"}
    for i, t in enumerate(("Finish the investor deck", "Send the grant", "Pay rent"), 1)
]
Q = "should I do the deck or the grant first?"
GOOD = "Do the deck first [c1]. It opens the round. The grant can follow it. Block one quiet hour for it."


class Slow:
    """Streams word by word; `at` keeps how much the model had written when each part was released."""

    def __init__(self, text: str, finish: str = "stop", fail: bool = False):
        self.text, self.finish, self.fail, self.written, self.calls = text, finish, fail, "", 0

    async def stream(self, messages, tools):
        self.calls += 1
        self.written = ""
        for w in self.text.split(" "):
            piece = (" " if self.written else "") + w
            self.written += piece
            yield "text", piece
            await asyncio.sleep(0)
        if self.fail:
            raise RuntimeError("gone")
        yield "done", {"text": self.text, "finish_reason": self.finish}


async def _run(llm, q=Q, safety=None, **kw):
    async def mom(_q):
        return {"goals": [], "tasks": TASKS,
                "stale_count": 0, "blocks": []}  # fmt: skip

    parts: list[tuple[str, str]] = []
    ctx = advise_mod.AdviseCtx(
        llm=llm, consent={"general": True, "startup": True}, clock=lambda: NOW, sources={"momentum": mom},
        safety_client=safety or Safety(), release=lambda t: parts.append((t, llm.written)), **kw,
    )  # fmt: skip
    res = await advise_mod.advise(q, _INTENT, ctx)
    return res, parts


async def test_the_first_sentence_is_shown_before_the_last_is_written():
    res, parts = await _run(Slow(GOOD))
    assert parts and parts[0][0] == "Do the deck first [c1]." and "quiet hour" not in parts[0][1]
    assert res.kind == "answer" and res.text.startswith("".join(t for t, _ in parts))
    assert "Block one quiet hour" in res.text and res.text.count("Do the deck first [c1].") == 1


@pytest.mark.parametrize(
    "bad",
    [
        "You have 9 tasks open [c1].",
        "It is due Sunday [c1].",
        'Your goal "win the lottery" needs it.',
        "Take 400 mg of ibuprofen.",
    ],
)
async def test_nothing_from_a_doubtful_sentence_on_is_released(bad):
    res, parts = await _run(Slow(f"Do the deck first [c1]. {bad} The grant can follow it. Then rest."))
    early = "".join(t for t, _ in parts)
    assert bad not in early and "The grant" not in early and bad not in res.text
    assert res.text.startswith(early)


class Refuses(Safety):
    def __init__(self, word: str):
        super().__init__()
        self.word = word

    async def check(self, text, phase):
        if phase == "output" and self.word in text:
            return SafetyResult("refuse_output", "treatment_dose", "lint_refusal")
        return SafetyResult("pass", None, None)


async def test_every_released_part_passed_the_output_gate():
    res, parts = await _run(Slow(GOOD), safety=Refuses("deck"))
    assert parts == [] and res.kind == "fixed" and "deck" not in res.text
    res, parts = await _run(Slow(GOOD), safety=Refuses("quiet hour"))
    early = "".join(t for t, _ in parts)
    assert (
        early and "quiet hour" not in early + res.text and res.kind == "fixed" and res.text.startswith(early)
    )


async def test_a_gate_that_is_down_releases_nothing():
    _res, parts = await _run(Slow(GOOD), safety=Safety(unavailable=True))
    assert parts == []


@pytest.mark.parametrize(
    "q", ["I'm tired every afternoon, what should I do?", "should I cut alcohol on weeknights?"]
)
async def test_a_health_question_waits_for_the_whole_answer(q):
    _res, parts = await _run(Slow(GOOD), q=q)
    assert parts == []


async def test_a_citation_still_being_written_holds_its_sentence():
    res, parts = await _run(
        Slow("Start the deck [c1]. It is due Thursday. [c1] Then the grant. Keep it short. Rest after it.")
    )
    assert parts and not any(w.endswith("Thursday. [c1]") for _t, w in parts)
    assert res.text.startswith("".join(t for t, _ in parts)) and NO_NUMBER not in res.text


@pytest.mark.parametrize("llm", [Slow(GOOD, finish="length"), Slow(GOOD, fail=True)])
async def test_an_answer_that_stops_half_way_keeps_only_whole_checked_sentences(llm):
    res, parts = await _run(llm)
    early = "".join(t for t, _ in parts)
    assert early and res.kind == "answer" and res.text == f"{early} {CUT_SHORT}"


async def test_ungrounded_first_sentence_still_gets_the_second_try():
    res, parts = await _run(Slow("You have 9 tasks open [c1]. You have 8 goals [c1]."))
    assert parts == [] and res.retried


def test_the_clock_stands_after_everything_that_stays_the_same():
    later = NOW.replace(minute=(NOW.minute + 7) % 60)
    for make in (
        system_prompt,
        lambda at: advice_system_prompt("Jarvis", at), lambda at: advice_system_prompt("Jarvis", at, manner="life"),
    ):  # fmt: skip
        a, b = make(NOW), make(later)
        same = next(i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y)
        assert "Current date and time" in a[same - 60 : same] and len(a) - same < 500


class Primed:
    def __init__(self, url=LAN_URL, busy=False):
        self.cfg = LLMConfig(base_url=url, api_key="k", model="m", source="env")
        self.seen, self.dropped, self.busy = [], 0, busy

    async def prime(self, messages, tools, timeout_s=1.0):
        try:
            await asyncio.sleep(0.02)
        except asyncio.CancelledError:
            self.dropped += 1
            raise
        self.seen.append(messages)
        return "ok"


def _asst(llm, turns=lambda: False):
    one = ([{"role": "system", "content": "fixed"}, {"role": "user", "content": "ok"}], [])
    return SimpleNamespace(llm=llm, turn_running=turns, fixed_prompts=lambda: [one, one])


async def test_priming_sends_each_fixed_prompt_once(monkeypatch):
    monkeypatch.delenv("PA_LLM_WARMUP", raising=False)
    llm = Primed()
    task = llm_mod.schedule_priming(_asst(llm))
    assert task is not None
    await task
    assert len(llm.seen) == 2


async def test_priming_gives_way_to_a_turn_and_goes_on_after_it(monkeypatch):
    monkeypatch.delenv("PA_LLM_WARMUP", raising=False)
    monkeypatch.setattr(llm_mod, "PRIME_LOOK_S", 0.005)
    llm, looks = Primed(), iter([False, False, True, True])
    task = llm_mod.schedule_priming(_asst(llm, lambda: next(looks, False)))
    assert task is not None
    await asyncio.wait_for(task, 2)
    assert llm.dropped == 1 and len(llm.seen) == 2


async def test_priming_never_goes_to_a_remote_model_or_when_switched_off(monkeypatch):
    monkeypatch.delenv("PA_LLM_WARMUP", raising=False)
    assert llm_mod.schedule_priming(_asst(Primed("https://api.example.com/v1"))) is None
    monkeypatch.setenv("PA_LLM_WARMUP", "0")
    assert llm_mod.schedule_priming(_asst(Primed())) is None


async def test_what_is_primed_holds_no_owner_data(tmp_path):
    rt, _m = make_adv_rt(tmp_path, "Okay.")
    await say(rt, "my secret word is zanzibar, should I do the deck first?")
    for messages, _tools in rt.assistant.fixed_prompts():
        assert messages[-1]["content"] in ("ok", "hello")
        for private in ("zanzibar", "investor deck", "Launch the beta", "Grant A"):
            assert private not in str(messages)


async def test_a_turn_streams_its_first_sentence_and_saves_the_same_words(tmp_path):
    rt, _m = make_adv_rt(tmp_path, GOOD, GOOD)
    rt.assistant.stream_sentences = True
    evs = await say(rt, Q)
    parts = [e.text for e in evs if e.type == "text_delta"]
    assert len(parts) >= 1
    kept = rt.conn.execute(
        "SELECT content FROM messages WHERE role='assistant' ORDER BY id DESC LIMIT 1"
    ).fetchone()[0]
    assert "".join(parts).split("[")[0].strip() == "Do the deck first" and kept.startswith(
        "Do the deck first [c1]."
    )


def test_the_clock_is_no_evidence_for_a_count():
    for voice in (False, True):
        prompt = system_prompt(NOW, voice=voice)
        got = evidence([{"role": "system", "content": prompt + "Pending approvals: none"}])
        assert "2026" not in got and "Pending approvals: none" in got


class GoesAway(Safety):
    """Refuses the diagnosis once, then cannot be reached."""

    async def check(self, text, phase):
        if phase == "output" and any("diabetes" in t for p, t in self.seen if p == "output"):
            self.unavailable = True
        got = await super().check(text, phase)
        return SafetyResult("refuse_output", "diagnosis", "lint_refusal") if "diabetes" in text else got


async def test_a_refusal_while_writing_stands_when_the_gate_then_goes_away():
    res, _parts = await _run(Slow("Plan the demo [c1]. You have diabetes. Rest well."), safety=GoesAway())
    assert "diabetes" not in res.text and res.kind == "fixed"
