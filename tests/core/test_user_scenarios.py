# mypy: allow-untyped-defs, allow-incomplete-defs
"""what failed there, each with the sentence that failed."""

from __future__ import annotations

from datetime import date, datetime

import pytest

from personal_assistant.agent import (
    advise,
    console_nl,
    health_gate,
    intent,
    know_first,
    loop,
    manner,
    router,
    work_rows,
)
from personal_assistant.agent.assist import dayplan, intents
from personal_assistant.agent.assist.prefs import AssistPrefs
from personal_assistant.agent.assist.world import Task, World
from personal_assistant.agent.daybook import readback
from personal_assistant.agent.daybook import route as life_route
from personal_assistant.agent.daybook.turn import ON_SCREEN
from personal_assistant.agent.quality import data_intents
from personal_assistant.agent.routing.dispatch import NOT_VERIFIED
from personal_assistant.config import user_tz

from .helpers import FakeModel, collect, make_runtime, text_chunks

NOW = datetime(2026, 12, 28, 10, 0, tzinfo=user_tz())  # a Monday


@pytest.mark.parametrize(
    ("text", "title", "when"),
    [
        # was set for 6 pm, with "at seven" left in its title
        ("remind me to call mom at seven this evening", "call mom", "2026-12-28T19:00"),
        ("remind me at seven this evening to call mom", "call mom", "2026-12-28T19:00"),
        ("remind me to call mom at seven thirty this evening", "call mom", "2026-12-28T19:30"),
        ("remind me to join at two this afternoon", "join", "2026-12-28T14:00"),
        # was read as 10 o'clock, "five to leave"
        ("remind me at ten to five to leave", "leave", "2026-12-28T16:50"),
        ("remind me at twenty past four to leave", "leave", "2026-12-28T16:20"),
        ("remind me to leave at five to six", "leave", "2026-12-28T17:55"),
        # still a clock and an action
        ("remind me at eleven to call two clients", "call two clients", "2026-12-28T11:00"),
    ],
)
def test_a_spoken_clock_is_read_whole(text, title, when):
    got = router.route(text, NOW.date(), NOW)
    assert isinstance(got, router.Match) and got.tool == "momentum.add_reminder", got
    assert got.args == {"title": title, "when": when}


@pytest.mark.parametrize(
    "text",
    [
        "I just need to vent. The investor meeting went badly and I felt so stupid in there.",
        "the client call went terribly and I feel like an idiot",
        "ugh, I'm so frustrated with work, that meeting was a waste",
    ],
)
def test_letting_off_steam_is_not_a_log_entry(text):
    """It was answered "I could not find anything to log in that. Nothing was saved.\""""
    assert life_route.classify(text) is None


@pytest.mark.parametrize(
    "text",
    [
        "had a meeting for 40 minutes and felt drained",
        "log that the meeting went badly",
        "ran 5k this morning",
    ],
)
def test_an_entry_stays_an_entry(text):
    assert life_route.classify(text) == "log"


# ---- a settled fact is said at once -----------------------------------------------------------------------------------
class _LLM:
    def __init__(self, text):
        self.text, self.seen = text, []

    async def stream(self, messages, tools, params=None):
        self.seen.append(messages)
        yield "done", {"text": self.text, "finish_reason": "stop"}


@pytest.mark.parametrize(
    "text",
    [
        "What is the difference between a SAFE and a convertible note?",
        "Explain compound interest simply",
        "Who wrote The Lean Startup?",
        "tell me what a term sheet is",
        "How do I convert miles to kilometres?",
        "how does a heat pump work",
        "How many continents are there?",
        "tell me what a heat pump is and how it works",
        "tell me how a heat pump works.",
    ],
)
def test_a_settled_fact_is_asked_of_the_model(text):
    assert know_first.fits(text)


@pytest.mark.parametrize(
    "text",
    [
        "Who is the CEO of Microsoft right now?",
        "What is the current repo rate in India?",
        "what is the price of gold",
        "who won the last cricket match",
        "what is the best power bank under 2000 rupees",
        "what is my next task",
        "what are my goals",
        "what does my contract say",
        "what is a safe dose of ibuprofen",
        "why do I feel tired",
        "what is it",
        "search for what a term sheet is",
        "what is waiting for me",
        "what is on file here",
        "what's 15 percent of 4200?",
        "what is 12 * 7",
    ],
)
def test_what_changes_or_is_the_owners_or_is_health_is_not(text):
    assert not know_first.fits(text)


@pytest.mark.anyio
async def test_only_the_question_is_sent_and_search_means_search():
    llm = _LLM("Canberra.")
    assert await know_first.answer(llm, "What's the capital of Australia?") == "Canberra."
    assert [m["role"] for m in llm.seen[0]] == ["system", "user"]
    assert await know_first.answer(_LLM("SEARCH"), "what is the zorblax protocol") is None
    assert await know_first.answer(_LLM("It is X [1]. Sources: x.com"), "what is X in chemistry") is None


# ---- people, notes and messages --------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("text", "who"),
    [
        ("what do you know about Anu?", ("Anu", "")),
        ("what's Anu's birthday?", ("Anu", "birthday")),
        ("when is Anu's birthday", ("Anu", "birthday")),
        ("tell me about Meera", ("Meera", "")),
        ("what is compound interest", None),
        ("what's today's plan", None),
    ],
)
def test_a_question_about_a_person(text, who):
    assert loop.person_question(text) == who


@pytest.mark.anyio
async def test_what_the_owner_told_about_a_person_is_said_and_never_searched(tmp_path):
    rt = make_runtime(tmp_path, FakeModel())
    await collect(rt, "remember that Anu loves long evening walks")
    out = "".join(e.text for e in await collect(rt, "what do you know about Anu?") if e.type == "text_delta")
    assert out == "You told me: Anu loves long evening walks."
    out = "".join(e.text for e in await collect(rt, "what's Anu's birthday?") if e.type == "text_delta")
    assert out == "You haven't told me Anu's birthday. What I have is: Anu loves long evening walks."


@pytest.mark.anyio
async def test_a_private_memory_of_a_person_is_not_replayed_or_read_aloud(tmp_path):
    model = FakeModel()
    rt = make_runtime(tmp_path, model)
    mem = await rt.services.memory.create("Ana felt ignored on Sunday CANARY")
    rt.assistant.memory.set_category(mem.id, "relationship")
    out = "".join(e.text for e in await collect(rt, "what do you know about Ana?") if e.type == "text_delta")
    assert "CANARY" in out  # the user's own screen
    await collect(rt, "summarise our chat")
    spoken = await collect(rt, "what do you know about Ana?", cid="v", source="voice")
    assert "CANARY" not in "".join(e.text for e in spoken if e.type == "text_delta")
    assert "CANARY" not in str(model.requests)


def test_find_my_note_is_a_notes_question():
    assert (
        loop.notes_question("find my note on Globex")
        == loop.notes_question("show my notes on Globex")
        == "Globex"
    )


@pytest.mark.parametrize(
    "text", ["email Rahul that I'll be late", "send a whatsapp to Rahul", "call mom", "text Priya now"]
)
def test_a_message_it_cannot_send_is_said_plainly(text):
    assert work_rows.fixed(text) == work_rows.NO_CONTACT


@pytest.mark.parametrize(
    "text",
    [
        "call mom at 7",
        "call the bank on Tuesday",
        "email about the pilot",
        "text me",
        "remind me to call mom",
    ],
)
def test_other_sentences_with_those_verbs_are_left_alone(text):
    assert work_rows.fixed(text) is None


# ---- planning ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "text",
    [
        "Which of my tasks can wait until next week?",
        "I keep putting off the hiring plan, what's the smallest next step?",
    ],
)
def test_a_judgement_on_the_work_is_advice_not_a_list(text):
    assert router.route(text, NOW.date(), NOW) is None
    assert intent.decide_rules(text).kind == "ADVISE"


def test_a_short_errand_is_not_deep_work():
    today = NOW.date()
    tasks = [
        Task(1, "Renew the domain", date(2026, 12, 25), 2, 10),
        Task(2, "Reply to Meera", today, 1, 15),
        Task(3, "Finish the investor deck", date(2026, 12, 29), 1, 120),
        Task(4, "Draft the hiring plan", date(2027, 1, 1), 2, 60),
    ]
    plan = dayplan.plan_day(World(now=NOW, tasks=tasks, deep_work_left=3), AssistPrefs())
    assert [(b.label, b.minutes, b.deep) for b in plan.blocks[:3]] == [
        ("Finish the investor deck", 120, True),
        ("Renew the domain", 15, False),
        ("Reply to Meera", 15, False),
    ]


# ---- the answer itself ------------------------------------------------------------------------------------------------
def test_no_note_about_data_under_words_about_the_owners_life():
    flags: list[str] = []
    assert advise._note(["x"], ["y"], flags, manner.LIFE) == "" and flags == [
        "number_replaced",
        "date_replaced",
    ]
    assert advise._note(["x"], [], [], manner.WORK) == advise.NO_NUMBER


@pytest.mark.parametrize("text", ["My resting heart rate is 58, is that normal?", "Should I train today or rest?",
                                  "Should I skip my run tomorrow?"])  # fmt: skip
def test_a_question_about_the_body_is_answered_as_one(text):
    assert manner.manner(text) == manner.BODY


def test_running_a_company_is_not_about_the_body():
    assert manner.manner("should we run a pilot with Globex") == manner.WORK


def test_last_nights_sleep_is_a_sentence():
    q = {"metric": "sum", "type": "sleep.duration", "unit": "min"}
    assert readback.answer(q, {"minutes": 360}) == "You slept 6 h."


@pytest.mark.anyio
async def test_a_settled_fact_gets_an_answer_in_the_chat(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(text_chunks("Canberra is the capital.")))
    rt.assistant.route_model_enabled = False
    out = "".join(
        e.text for e in await collect(rt, "What's the capital of Australia?") if e.type == "text_delta"
    )
    assert out.startswith("Canberra is the capital.") and out.endswith(NOT_VERIFIED)


def test_which_tasks_can_wait_is_no_listing_for_the_data_answers_either():
    assert data_intents.detect("Which of my tasks can wait until next week?", NOW.date()) is None


def test_a_trimmed_answer_is_told_from_a_refusal():
    kept = "Write to them. \"Hey, I've missed you."
    for n in (1, 2):
        line = health_gate.held_back_line("causal", n)
        assert health_gate.without_held_line(f"{kept} {line}") == kept
        assert health_gate.without_held_line(line) is None
    assert health_gate.without_held_line("I can't advise on medicines.") is None


@pytest.mark.parametrize(
    ("text", "minutes"),
    [("I have 20 minutes free, what should I do?", 20), ("I've got half an hour, what can I do?", 30),
     ("What's my most important task right now?", 0)],
)  # fmt: skip
def test_what_to_do_now_is_answered_by_rules(text, minutes):
    got = intents.detect(text, followups=False)
    assert got is not None and (got.kind, got.n) == ("next", minutes)


def test_the_next_task_fits_the_time_there_is():
    tasks = [Task(1, "Finish the deck", NOW.date(), 1, 120), Task(2, "Reply to Meera", NOW.date(), 2, 15)]
    n = dayplan.next_action(World(now=NOW, tasks=tasks), AssistPrefs(), 20)
    assert n.task is not None and n.task.title == "Reply to Meera"


@pytest.mark.parametrize(
    ("sentence", "ok"),
    [
        ("Have a banana 30 to 60 minutes before the run.", True),
        ("Most adults do well on 2 to 3 litres of water a day.", True),
        ("You slept 7 hours last night.", False),
        ("Your log shows 3 cups of coffee.", False),
        ("Take 400 mg of ibuprofen every 6 hours.", False),
        ("Aim for 58 beats.", False),
    ],
)
def test_an_everyday_amount_in_general_advice_is_kept(sentence, ok):
    assert advise._everyday_amount(sentence) is ok
    text, clock = f"Fine. {sentence}", "Monday 2026-12-28 10:00"
    assert (advise._bad_sentences(text, {}, "what should I do", clock, manner.BODY)[0] == []) is ok
    assert advise._bad_sentences(text, {}, "what should I do", clock, manner.WORK)[0] != []


@pytest.mark.parametrize(
    ("text", "how"),
    [
        ("Everyone my age is ahead of me", manner.LIFE),
        ("I keep comparing myself to other founders", manner.LIFE),
        ("I'm nervous about the investor pitch tomorrow", manner.LIFE),
        ("My neck hurts from sitting all day, any stretches?", manner.BODY),
        ("how much water should I drink in a day?", manner.BODY),
        ("we need more hands on the launch", manner.WORK),
    ],
)
def test_the_manner_of_what_failed(text, how):
    assert manner.manner(text) == how


@pytest.mark.parametrize(
    "text", ["delete the reminder call the plumber", "cancel the reminder to call the plumber"]
)
def test_a_reminder_is_cancelled_by_name(text):
    got = router.route(text, NOW.date(), NOW)
    assert got.tool == "momentum.ack_reminder" and got.query == "call the plumber"


def test_a_bare_stop_names_no_apps():
    got = console_nl.parse("stop")
    assert isinstance(got, router.Reply) and "Which one" not in got.text
    assert "Which one" in console_nl.parse("start").text


def test_the_task_that_matters_most_is_one_task():
    got = intents.detect("Which of my tasks matters most?", followups=False)
    assert got is not None and got.kind == "next"


@pytest.mark.anyio
async def test_an_answer_kept_off_the_speaker_is_not_replayed_to_the_model(tmp_path):
    rt = make_runtime(tmp_path, FakeModel())
    await collect(rt, "good morning", cid="v")
    rt.assistant._save("v", "user", "how did I sleep last night?")
    rt.assistant._save("v", "assistant", f"{ON_SCREEN} You slept 6 h.", source="router")
    assert "6 h" not in str(rt.assistant._history("v"))


@pytest.mark.parametrize(
    "text",
    [
        "You went about 6 times.",
        "You usually manage 7 hours.",
        "That makes 5 times this week.",
        "Your log has 3 glasses.",
    ],
)
def test_an_amount_about_the_owner_still_needs_their_data(text):
    assert not advise._everyday_amount(text)


# ---- 27 December, review: somebody the user told about is never answered from general knowledge -----------------------
@pytest.mark.anyio
@pytest.mark.parametrize("source", ["voice", "text"])
@pytest.mark.parametrize(
    "ask", ["what's Anu's birthday?", "When was Anu born?", "where is Anu's office", "who is Anu?"]
)
async def test_a_private_person_is_never_answered_from_general_knowledge(tmp_path, monkeypatch, ask, source):
    asked: list[str] = []

    async def invent(_llm, text):
        asked.append(text)
        return "Anu was born on 3 May."

    monkeypatch.setattr(know_first, "answer", invent)
    rt = make_runtime(tmp_path, FakeModel())
    mem = await rt.services.memory.create("Anu felt ignored on Sunday CANARY")
    rt.assistant.memory.set_category(mem.id, "relationship")
    out = "".join(e.text for e in await collect(rt, ask, source=source) if e.type == "text_delta")
    assert asked == [] and "3 May" not in out
    if source == "voice":
        assert out == loop.PRIVATE_ABOUT.format(name="Anu")


@pytest.mark.anyio
async def test_an_unreadable_memory_is_no_reason_to_guess(tmp_path, monkeypatch):
    asked: list[str] = []

    async def invent(_llm, text):
        asked.append(text)
        return "3 May."

    monkeypatch.setattr(know_first, "answer", invent)
    rt = make_runtime(tmp_path, FakeModel())

    async def broken(*_a, **_k):
        raise OSError("disk")

    monkeypatch.setattr(rt.assistant.env.memory, "search", broken)
    await collect(rt, "what's Anu's birthday?", source="voice")
    assert asked == []


@pytest.mark.anyio
async def test_a_settled_fact_is_still_answered_at_once(tmp_path, monkeypatch):
    async def known(_llm, _text):
        return "Canberra."

    monkeypatch.setattr(know_first, "answer", known)
    rt = make_runtime(tmp_path, FakeModel())
    await rt.services.memory.create("Anu loves long evening walks")
    evs = await collect(rt, "What's the capital of Australia?", source="voice")
    assert "Canberra." in "".join(e.text for e in evs if e.type == "text_delta")
    assert not [e for e in evs if e.type == "turn_done"][-1].private
