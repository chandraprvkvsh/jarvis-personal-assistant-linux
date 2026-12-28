# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
"""Everyday Hinglish commands that failed in the scenario catalogue and their neighbours.

"bijli wala task ho gaya" was answered "I could not find anything to log"; "woh mummy wala reminder cancel kar do" went to
the model, which said the reminder was not in the list. HIN-16 ("परसों ... याद दिलाना") is not changed: tests/core/
test_devanagari_reminders.py pins the question for "parso"."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import pytest

from personal_assistant.agent import hinglish_route, plain_tasks, router
from personal_assistant.agent.hinglish_route import english_request, for_turn
from personal_assistant.config import user_tz
from personal_assistant.voice.hinglish_commands import to_english

pytestmark = pytest.mark.anyio

NOW = datetime(2026, 12, 25, 10, 0, tzinfo=user_tz())


class Planner:
    def __init__(self, tasks=(), reminders=()):
        self._tasks = [{"id": i, "title": t} for i, t in enumerate(tasks, 1)]
        self._reminders = [{"id": i, "title": t, "due_utc": 0} for i, t in enumerate(reminders, 1)]

    async def tasks(self, limit=50):
        return self._tasks

    async def reminders(self):
        return self._reminders


COMMANDS = [
    ("woh mummy wala reminder cancel kar do", "cancel the mummy reminder"),
    ("Mummy wala reminder hata do", "cancel the mummy reminder"),
    ("dawai ka reminder delete karo", "cancel the dawai reminder"),
    ("bijli wala task done kar do", "mark the bijli task done"),
    ("bijli wala task complete karo", "mark the bijli task done"),
    ("do glass paani log karo", "log 2 glasses of water"),
    ("paani log karo 1 glass", "log 1 glass of water"),
    ("saat ghante ki neend log karo", "slept 7 hours"),
    ("kal raat sadhe 6 ghante ki neend log kar do", "slept 6.5 hours last night"),
    ("mujhe mere goals dikhao", "what are my goals"),
    ("mujhe mere tasks dikhao", "show my tasks"),
    ("mujhe mere reminders batao", "what reminders do I have"),
]


@pytest.mark.parametrize(("said", "english"), COMMANDS)
def test_an_everyday_command_is_read_typed_and_spoken(said, english):
    assert english_request(said) == english
    assert to_english(said) == english


@pytest.mark.parametrize(
    "said",
    [
        "haan kar do",  # an approval answer is never a command
        "haan, cancel kar do",
        "reminder cancel kar do",  # which one? not guessed
        "sab wala reminder cancel kar do",
        "kal wala reminder cancel kar do",
        "mummy wala reminder cancel mat karo",
        "kya bijli wala task ho gaya",
        "bijli wala task ho gaya?",  # a question, not a statement
        "bijli wala task khatam ho gaya hai ?",
        "bijli wala task nahi ho gaya",
        "sab khatam kar do",
        "25 glass paani log karo",
        "20 ghante ki neend log karo",
    ],
)
def test_what_is_not_one_named_thing_is_left_alone(said):
    assert to_english(said) is None
    assert english_request(said) is None


def test_a_note_about_a_task_stays_a_note():
    assert to_english("note kar lo ki bijli wala task ho gaya") == "note that bijli wala task ho gaya"


@pytest.mark.parametrize(
    "said", ["bijli wala task ho gaya", "bijli wala task ho gaya hai", "bijli wala task khatam ho gaya"]
)
async def test_hin_11_a_task_said_to_be_done_is_offered_on_a_card(said):
    text = for_turn(said, NOW) or said
    env = SimpleNamespace(momentum=Planner(tasks=["buy milk", "bijli ka bill bharna hai"]))
    got = await plain_tasks.done_statement(text, env)
    assert isinstance(got, router.Match) and got.tool == "momentum.mark_done"
    assert got.args == {"task_id": 2} and got.extra["card"] is True


async def test_hin_12_the_named_reminder_is_found_for_the_usual_card():
    text = for_turn("woh mummy wala reminder cancel kar do", NOW)
    assert text == "cancel the mummy reminder"
    match = router.route(text, NOW.date(), NOW)
    assert isinstance(match, router.Match) and match.kind == "reminder_cancel"
    env = SimpleNamespace(momentum=Planner(reminders=["gas band karna", "Mummy ko call karna"]))
    got = await router.resolve(match, env)
    assert isinstance(got, router.Match) and got.tool == "momentum.ack_reminder"
    assert got.extra["title"] == "Mummy ko call karna"


def test_a_devanagari_question_is_not_a_done_statement():
    assert english_request("बिजली वाला टास्क हो गया?") is None


@pytest.mark.parametrize("check", ["check_crisis", "check_gentle"])
def test_the_rewritten_done_statement_is_checked_too(monkeypatch, check):
    seen = []

    def flag_rewrite(text):
        seen.append(text)
        return object() if text == "bijli task ho gaya" else None

    monkeypatch.setattr(hinglish_route, check, flag_rewrite)
    assert english_request("bijli wala task ho gaya hai") is None
    assert seen == ["bijli wala task ho gaya hai", "bijli task ho gaya"]


@pytest.mark.parametrize("check", ["check_crisis", "check_gentle"])
def test_the_romanised_sentence_is_checked_before_the_rewrite_drops_words(monkeypatch, check):
    said = "बिजली वाला टास्क खत्म हो गया"
    latin = hinglish_route._roman(said)[0]
    assert latin != said
    monkeypatch.setattr(hinglish_route, check, lambda text: object() if text == latin else None)
    assert english_request(said) is None


def test_a_crisis_sentence_in_a_command_shape_is_never_rewritten():
    assert english_request("khud ko khatam karna hai wala task done kar do") is None
    assert english_request("mujhe marna hai wala reminder hata do") is None
