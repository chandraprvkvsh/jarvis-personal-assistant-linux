# mypy: allow-untyped-defs
"""W5 phrase gaps: a reminder asked for at the end of a Hinglish note was saved as only a note; SMS spellings were not read."""

from __future__ import annotations

from datetime import datetime

import pytest

from personal_assistant.agent import intent, router
from personal_assistant.agent.hinglish_route import english_request
from personal_assistant.config import user_tz

NOW = datetime(2026, 12, 25, 10, 0, tzinfo=user_tz())


def _route(text: str):
    return router.route(text, NOW.date(), NOW)


@pytest.mark.parametrize(
    ("text", "title", "when"),
    [
        (
            "note: kal dentist appointment 11 baje, reminder laga do",
            "dentist appointment",
            "2026-12-26T11:00",
        ),
        ("note: dentist kal 11 baje, yaad dila dena", "dentist", "2026-12-26T11:00"),
        ("note: kal shaam 6 baje gym aur reminder set karo", "gym", "2026-12-26T18:00"),
        ("kl subah 9 bje dawai leni h, reminder lga do", "dawai leni", "2026-12-26T09:00"),
        ("kl subah 9 bje gym ka reminder lga do", "gym", "2026-12-26T09:00"),
    ],
)
def test_a_reminder_asked_for_at_the_end_is_a_reminder(text: str, title: str, when: str) -> None:
    got = _route(text)
    assert isinstance(got, router.Match) and got.tool == "momentum.add_reminder"
    assert got.args == {"title": title, "when": when}


@pytest.mark.parametrize(
    "text", ["note: dentist ko call karna, reminder laga do", "gym jana h, reminder lga do"]
)
def test_without_a_time_nothing_is_written(text: str) -> None:
    assert _route(text) is None  # the paths that ask "when?" read it


@pytest.mark.parametrize(
    "text",
    [
        "note: she said reminder set tha",
        "note: Ravi ne bola reminder laga do",
        "note: reminder mat lagao, kal dekhenge",
        "note: kal dentist appointment 11 baje",
    ],
)
def test_a_plain_note_is_still_a_note(text: str) -> None:
    got = _route(text)
    assert isinstance(got, router.Match) and got.tool == "notes.quick_note"


def test_a_negated_reminder_keeps_the_not_in_its_title() -> None:
    got = _route("remind me not to call Ravi tomorrow")
    assert isinstance(got, router.Match) and got.args["title"] == "not to call Ravi"


@pytest.mark.parametrize(
    ("text", "english"),
    [
        ("mera task banao: GST file karna", "add a task to GST file karna"),
        ("मेरा टास्क बनाओ: GST फाइल करना", "add a task to GST फाइल करना"),
    ],
)
def test_my_task_make_it_is_a_task(text: str, english: str) -> None:
    assert english_request(text) == english


@pytest.mark.parametrize(
    ("text", "title", "when"),
    [
        (
            "kl sham 6 bje yaad dila dena gym jana h",
            "gym jana h",
            "2026-12-26T18:00",
        ),  # was today, title "kl 6 bje ..."
        ("remind me at 6 pm to call the KL office", "call the KL office", "2026-12-25T18:00"),
    ],
)
def test_sms_spelling_does_not_lose_the_day(text: str, title: str, when: str) -> None:
    got = intent._remind_intent(text, NOW.date(), NOW)
    assert got.args == {"title": title, "when": when}
