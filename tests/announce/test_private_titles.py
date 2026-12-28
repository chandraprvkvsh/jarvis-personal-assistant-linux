# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
"""Titles that read as health or relationship are never announced, stored in the announcer or put in the digest."""

import pytest
from tests.proactive.test_digest import NOW, full_sources

from personal_assistant.announce import text
from personal_assistant.proactive.digest import build_digest

from .fakes import World, at

pytestmark = pytest.mark.anyio
PRIVATE = "take sertraline after lunch"


def test_templates_leave_a_private_title_out():
    assert text.reminder(PRIVATE) == ("You have a reminder.", "You have a reminder.")
    assert text.checkin("therapy")[0] == "A time block is starting."
    assert text.routine("medicine check")[0] == "A routine finished."
    line, _, detail = text.followups(2, "date night with my wife")
    assert "First" not in line and detail == ""
    assert text.reminder("call the bank")[0] == "Reminder: call the bank."


def test_a_private_word_past_the_spoken_cut_still_counts():
    assert text.public_title("one two three four five six seven eight nine ten sertraline", 10) == ""


async def test_a_health_reminder_is_spoken_and_stored_without_its_title(tmp_path):
    w = World(tmp_path, at(10, 0, 30))
    w.remind(1, PRIVATE, at(10, 0))
    await w.tick()
    assert len(w.said) == 1 and "You have a reminder" in w.said[0]
    rows = " ".join(str(tuple(r)) for r in w.rt.conn.execute("SELECT * FROM announcements"))
    assert "sertraline" not in (rows + " ".join(w.said)).lower()


async def test_the_missed_summary_names_only_ordinary_reminders(tmp_path):
    w = World(tmp_path, at(12, 0))
    w.remind(1, PRIVATE, at(9, 0), status="delivered")
    w.remind(2, "call the bank", at(9, 30), status="delivered")
    await w.tick()
    assert len(w.said) == 1
    assert "a private reminder at 09:00, call the bank at 09:30" in w.said[0], w.said


def _private_day(**kw):
    return full_sources(
        tasks=[{"title": "Book the therapist", "priority": 1}, {"title": "Send the deck", "priority": 2}],
        reminders=[{"title": "blood test report", "due_utc": int(NOW + 3600)}],
        blocks=[{"title": "Therapy", "start_local": "2026-12-22 10:00"}],
        carry_over="ask the doctor about sleep",
        **kw,
    )


def test_the_digest_keeps_the_items_but_not_their_private_titles():
    d = build_digest(NOW, _private_day())
    assert "a private task and Send the deck" in d.text
    assert "a private reminder at 9:30 am" in d.text and "a private block at 10 am" in d.text
    assert not any(w in d.text.lower() for w in ("therap", "blood", "doctor"))


def test_the_owner_can_still_allow_private_titles_in_the_digest():
    assert "Book the therapist" in build_digest(NOW, _private_day(speak_private=True)).text
