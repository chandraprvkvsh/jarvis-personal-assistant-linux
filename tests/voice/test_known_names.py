"""The user's own names as local speech vocabulary, the light repair of mis-heard names, and
digit strings. The file-audio voice run heard the command right and the title wrong: "Rahul" -> "RARHUL", "call" ->
"cool", "Series A" -> "series, an"; and "703-995" for a code said digit by digit."""

from __future__ import annotations

import json
import time

import pytest

from personal_assistant.data.db import connect, migrate
from personal_assistant.voice import known_names as kn
from personal_assistant.voice import vocab

NAMES = ["Rahul", "Series A", "Priya Sharma", "Sequoia", "Meera", "GST", "Aarav"]


@pytest.fixture
def conn(tmp_path):
    c = connect(tmp_path / "a.db")
    migrate(c)
    yield c
    c.close()


def _card(conn, source: str, labels: list[str]) -> None:
    payload = json.dumps([{"label": x, "value": "", "detail": None} for x in labels])
    conn.execute("INSERT INTO ops_cache VALUES(?,?,?,?,?)", (source, payload, 1, None, int(time.time())))
    conn.commit()


@pytest.mark.parametrize(
    ("heard", "want"),
    [
        (
            "Add a task to call RARHUL about the series, an deck",
            "Add a task to call Rahul about the Series A deck",
        ),
        ("add a task to cool Rarhul", "add a task to call Rahul"),
        ("Cool Rahul at five", "Call Rahul at five"),
        ("email Pria Sharma the deck", "email Priya Sharma the deck"),
        ("the series an round closes Friday", "the Series A round closes Friday"),
        ("Remind me to ping Mira tomorrow", "Remind me to ping Meera tomorrow"),
        ("Meet with Sequoya on Monday", "Meet with Sequoia on Monday"),
        ("Priya sharma called", "Priya Sharma called"),
        ("Set a reminder for Arav's birthday", "Set a reminder for Aarav's birthday"),
        ("Add a task to Cole Raul about the deck", "Add a task to call Rahul about the deck"),
        ("Email Prius Sharma, the pitch deck", "Email Priya Sharma, the pitch deck"),
    ],
)
def test_misheard_names_are_written_as_the_known_name(heard, want):
    assert kn.correct_names(heard, NAMES) == want


@pytest.mark.parametrize(
    "plain",
    [
        "call Rahul",
        "I really like the series",
        "the series is good",
        "that is a cool idea",
        "tell me about the weather",
        "call the bank about my real loan",
        "add a task to review the pricing page tomorrow",
        "what are my tasks for today",
        "Remind me to drink water at four",
        "Rahul's birthday is on Friday",
        "Set a reminder for Aarav's birthday on the 12th of March.",
    ],
)
def test_ordinary_speech_is_left_alone(plain):
    assert kn.correct_names(plain, NAMES) == plain


def test_two_names_that_both_fit_change_nothing():
    assert kn.correct_names("call Rahil today", ["Rahul", "Rahim", "Rahila"]) == "call Rahil today"
    assert kn.correct_names("call Rarhul", []) == "call Rarhul"


def test_names_come_from_the_owners_own_local_data(conn):
    kn.set_enabled(conn, True)
    conn.execute("INSERT INTO rel_people(name, created_utc) VALUES('Asha', 1)")
    _card(
        conn,
        "today",
        ["Call Rahul about the Series A deck", "Renew the domain", "Send Meera's invoice by Friday"],
    )
    _card(conn, "pipeline", ["Sequoia: follow up"])
    _card(conn, "health", ["Doctor Kapoor appointment"])  # a health card is never read
    _card(conn, "wellbeing", ["Therapist Nandini"])
    terms = kn.auto_terms(conn)
    assert terms[0] == "Asha"
    assert {"Rahul", "Series A", "Meera", "Sequoia"} <= set(terms)
    assert not {"Kapoor", "Nandini", "Doctor Kapoor", "Therapist Nandini", "Call", "Renew"} & set(terms)


def test_auto_names_are_off_until_the_owner_turns_them_on_and_changes_are_audited_without_the_names(conn):
    _card(conn, "today", ["Call Rahul"])
    conn.execute("INSERT INTO rel_people(name, created_utc) VALUES('Asha', 1)")
    assert kn.enabled(conn) is False and kn.auto_terms(conn) == []  # the default: nothing is mined
    kn.set_enabled(conn, True)
    assert kn.auto_terms(conn) == ["Asha", "Rahul"]
    kn.set_enabled(conn, False)
    assert kn.auto_terms(conn) == [] and kn.enabled(conn) is False
    rows = [r[0] for r in conn.execute("SELECT detail_json FROM audit_log WHERE event=?", (kn.SETTINGS_KEY,))]
    assert len(rows) == 2 and all("Rahul" not in (r or "") and "Asha" not in (r or "") for r in rows)


def test_prompt_carries_the_auto_names_and_off_means_off(conn, monkeypatch, tmp_path):
    from personal_assistant import paths

    _card(conn, "today", ["Call Rahul about the Series A deck"])
    monkeypatch.setattr(paths, "db_path", lambda: tmp_path / "a.db")
    monkeypatch.setattr(vocab, "_cached", None)
    assert "Rahul" not in (vocab.stored_prompt() or "")  # off by default
    kn.set_enabled(conn, True)
    monkeypatch.setattr(vocab, "_cached", None)
    p = vocab.stored_prompt()
    assert (
        p is not None
        and "Momentum" in p
        and "Rahul" in p
        and "Series A" in p
        and len(p) <= vocab.MAX_PROMPT_CHARS + 1
    )
    vocab.turn_off(conn)
    monkeypatch.setattr(vocab, "_cached", None)
    assert vocab.stored_prompt() is None


@pytest.mark.parametrize(
    ("heard", "want"),
    [
        ("my pin is 703-95", "my pin is 70395"),
        ("the code is 7 0 3 9 5", "the code is 70395"),
        ("OTP is four eight two one", "OTP is 4821"),
        ("pin code 560 001", "pin code 560001"),
        ("zip 94 105 please", "zip 94105 please"),
        ("call me at 5-6 pm", "call me at 5-6 pm"),
        ("code 404", "code 404"),
        ("remind me on 12-03 about the pin", "remind me on 12-03 about the pin"),
        ("add 3 tasks and 2 reminders", "add 3 tasks and 2 reminders"),
        ("I walked five two one zero steps", "I walked five two one zero steps"),
    ],
)
def test_code_digits_are_joined_only_after_a_code_word(heard, want):
    assert kn.join_code_digits(heard) == want
