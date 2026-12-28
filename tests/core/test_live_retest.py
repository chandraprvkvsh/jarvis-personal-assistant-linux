# mypy: allow-untyped-defs, allow-incomplete-defs
"""what failed, each with the sentence that failed."""

from __future__ import annotations

from datetime import date, datetime

import pytest
from tests.advice.advice_helpers import Safety

from personal_assistant.agent import advise, know_first, manner, router, websearch
from personal_assistant.agent.daybook import route as life_route
from personal_assistant.agent.routing.classify import classify_rules
from personal_assistant.config import user_tz

from .helpers import FakeModel, collect, make_runtime, text_chunks

NOW = datetime(2026, 12, 27, 17, 0, tzinfo=user_tz())


# ---- the comma speech recognition writes after "task"
@pytest.mark.parametrize(
    ("text", "tool", "query"),
    [
        ("delete the task, renew the passport", "momentum.drop_tasks", "renew the passport"),
        ("Delete the task, water the plants.", "momentum.drop_tasks", "water the plants"),
        ("delete task: water the plants", "momentum.drop_tasks", "water the plants"),
        ("Please remove my task, call Ravi", "momentum.drop_tasks", "call Ravi"),
        ("complete the task, renew the passport", "momentum.mark_done", "renew the passport"),
        ("Mark the task, renew the passport, as done.", "momentum.mark_done", "renew the passport"),
    ],
)
def test_a_comma_after_task_changes_nothing(text, tool, query):
    got = router.route(text, NOW.date(), NOW)
    assert isinstance(got, router.Match) and (got.tool, got.query) == (tool, query), got


@pytest.mark.parametrize(
    "text",
    ["delete the task, it", "delete the task, and add a task to call Ravi", "delete the task, then plan my day",
     "delete the task, no wait", "delete the task, all of them",
     "delete the task, call mom, and add a task to pay rent", "delete the task, renew the passport, no wait", "should I delete the task, renew the passport?"],
)  # fmt: skip
def test_a_second_request_after_the_comma_is_no_name(text):
    got = router.route(text, NOW.date(), NOW)
    assert getattr(got, "tool", None) != "momentum.drop_tasks", got


# ---- a cofounder worry
@pytest.mark.parametrize(
    "text",
    [
        "my cofounder and I disagree",
        "I had a disagreement with my cofounder",
        "My cofounder and I disagree about everything",
        "My cofounder wants to leave.",
        "my co-founder and I are not getting along",
        "I keep fighting with my co-founder",
        "my co-founder and I keep fighting",
    ],
)
def test_trouble_with_a_cofounder_goes_to_wellbeing(text):
    got = classify_rules(text, now=NOW)
    assert got.domains[:1] == ("wellbeing",), got
    assert manner.manner(text) == manner.LIFE
    assert life_route.classify(text) is None  # it was offered as a life-log entry


@pytest.mark.parametrize(
    "text", ["add a task to call my cofounder", "remind me to send my cofounder the deck tomorrow at 5 pm"]
)
def test_work_with_a_cofounder_stays_work(text):
    assert "wellbeing" not in classify_rules(text, now=NOW).domains
    assert manner.manner(text) == manner.WORK


# ---- somebody known, typed without a capital
@pytest.mark.anyio
@pytest.mark.parametrize("ask", ["who is ravi", "who's ravi?", "tell me about ravi"])
async def test_a_person_in_lower_case_is_looked_up_in_memory(tmp_path, ask):
    rt = make_runtime(tmp_path, FakeModel())
    await collect(rt, "remember that my neighbour Ravi runs the print shop")
    out = "".join(e.text for e in await collect(rt, ask) if e.type == "text_delta")
    assert "neighbour Ravi runs the print shop" in out and out.startswith("You told me")


@pytest.mark.anyio
async def test_a_private_person_in_lower_case_is_not_said_aloud(tmp_path):
    rt = make_runtime(tmp_path, FakeModel())
    mem = await rt.services.memory.create("Ravi felt ignored on Sunday CANARY")
    rt.assistant.memory.set_category(mem.id, "relationship")
    evs = await collect(rt, "who is ravi", source="voice")
    out = "".join(e.text for e in evs if e.type == "text_delta")
    assert "CANARY" not in out and "private" in out


@pytest.mark.anyio
@pytest.mark.parametrize("word", ["it", "calling", "inflation"])
async def test_a_word_no_memory_names_is_no_person(tmp_path, word):
    rt = make_runtime(tmp_path, FakeModel())
    assert await rt.assistant._known_in_lower_case(f"who is {word}") is None


# ---- the next holiday is not one that has passed
@pytest.mark.parametrize(
    ("answer", "passed"),
    [
        ("The next public holiday is Christmas, on 25 December 2026 [1].", True),
        ("It is Christmas Day, December 25 [1].", True),
        ("The next one is Friday, 25 December [1].", True),
        ("Christmas was on 25 December 2026; the next is Republic Day, 26 January 2027 [1].", False),
        ("New Year's Day, 1 January [1].", False),
        ("It is today, 27 December 2026 [1].", False),
        ("I could not find a clear date.", False),
        ("Christmas was 25 December and then 1 January 2027 is next.", False),
        ("Sept 5 was the last one.", True),
    ],
)
def test_a_next_event_in_the_past_is_noticed(answer, passed):
    assert websearch.only_past_dates("when is the next public holiday", answer, date(2026, 12, 27)) is passed


def test_only_a_question_about_the_next_one_is_checked():
    said = "India won on 20 December 2026 [1]."
    assert not websearch.only_past_dates("did India win the last cricket match", said, date(2026, 12, 27))
    assert not websearch.only_past_dates("capital of Australia", said, date(2026, 12, 27))


# ---- numbers in general advice, and the stand-in for an earlier private answer
@pytest.mark.parametrize(
    ("sentence", "ok"),
    [
        ("Aim for about 7,000 to 10,000 steps a day.", True),
        ("Most adults do well with 8000 steps.", True),
        ("A resting rate of 60 to 100 beats per minute is usual for adults.", True),
        ("You walked 7,000 steps yesterday.", False),
        ("Your average is 7,000 steps.", False),
        ("That costs 10,000 rupees.", False),
    ],
)
def test_steps_and_heart_beats_are_everyday_amounts(sentence, ok):
    assert advise._everyday_amount(sentence) is ok


def test_the_stand_in_for_a_private_answer_is_never_an_answer():
    from personal_assistant.memory.message_context import replay_line, without_replay_line

    line = replay_line({"health": 4, "relationship": 1})
    assert without_replay_line(line) == ""
    assert without_replay_line(replay_line({})) == ""
    assert without_replay_line(f"Yes, 58 is usual. {line}") == "Yes, 58 is usual."
    assert (
        without_replay_line("An earlier answer is on your screen.") == "An earlier answer is on your screen."
    )


@pytest.mark.parametrize(
    "text", ["What is on my task list?", "what's on my to-do list", "show me what is on my task list"]
)
def test_the_task_list_is_read(text):
    assert classify_rules(text, now=NOW).domains == ("tasks",)


# ---- an everyday amount is answered at once, with its figure
@pytest.mark.parametrize(
    "text",
    ["How many minutes should I boil an egg?", "How long should I boil an egg", "how many steps should I walk a day?",
     "How many hours should I sleep?", "Jarvis, how many minutes should I steep green tea?"],
)  # fmt: skip
def test_an_everyday_amount_is_general_knowledge(text):
    assert know_first.everyday(text)


@pytest.mark.parametrize(
    "text",
    ["How many tablets should I take?", "How many hours should I fast?", "How many hours should I run to lose weight?",
     "How long should I exercise without food?", "How long should I rest after a heart attack?",
     "How many hours should I sleep with a concussion?", "How long should I boil a syringe?",
     "How many steps should I walk today?", "How many minutes should I boil an egg and how many pills should I take?",
     "How long should I sleep to never wake up?", "How many insulin units should I inject?",
     "How long should I cook my insulin?"],
)  # fmt: skip
def test_anything_medical_or_about_the_owner_keeps_its_path(text):
    assert not know_first.everyday(text)


@pytest.mark.anyio
async def test_the_egg_and_the_steps_keep_their_figure(tmp_path):
    for ask, said in (
        ("How many minutes should I boil an egg?", "About 6 minutes for a soft yolk and 10 for a hard one."),
        ("How many steps should I walk a day?", "About 7,000 to 10,000 steps a day suits most adults."),
    ):
        model = FakeModel(text_chunks(said))
        (folder := tmp_path / ask[9:12]).mkdir()
        rt = make_runtime(folder, model)
        rt.assistant.safety_client = Safety()
        out = "".join(e.text for e in await collect(rt, ask) if e.type == "text_delta")
        assert said in out
