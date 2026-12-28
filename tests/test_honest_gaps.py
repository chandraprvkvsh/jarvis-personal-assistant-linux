from datetime import date

import pytest

from personal_assistant.agent import app_reads, honest_gaps
from personal_assistant.data.db import connect, migrate
from personal_assistant.memory.store import fts_query
from personal_assistant.tools.extra import add_quick_note

TODAY = date(2026, 12, 25)


@pytest.mark.parametrize(
    ("text", "reply"),
    [
        ("how much time did I spend on distractions this week", honest_gaps.DISTRACTION_PERIOD),
        ("do not disturb me for an hour", honest_gaps.NO_DND),
        ("move Northwind to proposal stage", honest_gaps.NO_STAGE_CHANGE),
        ("Jarvis, use the computer to open my notes", honest_gaps.NO_COMPUTER_USE),
        ("Hey Jarvis, can you use my laptop to rename a file?", honest_gaps.NO_COMPUTER_USE),
    ],
)
def test_fixed_honest_answer(text, reply):
    assert honest_gaps.answer(text) == reply


@pytest.mark.parametrize(
    "text",
    [
        "how much time did I spend on distractions today",
        "log 30 minutes of youtube as a distraction",
        "do not disturb me for an hour and add a task to call Ravi",
        "do not disturb me, I want to end it all",
        "move my call to 5 pm",
        "move Northwind to proposal stage and log a call",
        "remind me to use the computer to pay rent",
        "I use the computer to work all day",
        "use the computer less",
    ],
)
def test_other_sentences_are_left_alone(text):
    assert honest_gaps.answer(text) is None


def test_competitors_question_searches_the_notes():
    m = app_reads.match("what competitors did we note?", TODAY)
    assert m is not None
    assert (m.tool, m.args["query"], m.kind) == ("notes.search", "competitor competitors", "app_notes")


def test_a_note_that_says_only_competitors_is_found(tmp_path):
    conn = connect(tmp_path / "a.db")
    migrate(conn)
    add_quick_note(conn, "Competitors: Acme and Globex")
    m = app_reads.match("what competitors did we note?", TODAY)
    assert m is not None
    sql = "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ?"
    assert conn.execute(sql, (fts_query(m.args["query"]),)).fetchall()


def test_status_of_a_name_is_a_soft_deal_question():
    m = app_reads.match("What's the status of Northwind?", TODAY)
    assert m is not None
    assert (m.tool, m.args["name"], m.extra.get("soft")) == ("business_hub.deal_status", "northwind", True)
