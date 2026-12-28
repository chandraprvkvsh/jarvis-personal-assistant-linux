# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Evening review ritual: facts are counts, answers are the user's words, no streaks, no auto-created tasks."""

from __future__ import annotations

import re
from datetime import UTC, datetime, timedelta

import pytest

from personal_assistant.proactive import templates
from personal_assistant.proactive.wording import is_calm
from personal_assistant.rituals.models import RitualError

pytestmark = pytest.mark.anyio


async def _mom(_q):
    return {"completed_count": 3, "open_count": 5, "title": "CANARY-TASK-TITLE"}


async def _focus(_q):
    return {"deep_work_blocks": 2, "note": "CANARY-FOCUS-NOTE"}


async def _boom(_q):
    raise RuntimeError("down")


def test_defaults_are_off_and_time_is_validated(svc):
    s = svc.settings.get()
    assert s.evening_enabled is False and s.evening_time == "21:00"
    svc.settings.update({"evening_time": "20:30", "evening_enabled": True})
    assert svc.settings.get().evening_time == "20:30"
    for bad in ("9pm", "25:00", "21:60", "", "21:00; drop"):
        with pytest.raises(RitualError):
            svc.settings.update({"evening_time": bad})


async def test_start_assembles_counts_only(svc, conn):
    svc.decisions.add_decision("Pick a vendor", ["a", "b"], 60, "2027-01-05")
    srcs = {"momentum": _mom, "focus_shield": _focus}
    ev = await svc.evening.start(srcs)
    text = ev["summary"]
    assert "3 tasks finished" in text and "5 still open" in text
    assert "1 decision" in text
    assert "CANARY" not in text and "CANARY" not in str(ev["facts"])
    assert [q["key"] for q in ev["questions"]] == ["well", "open", "letgo"]
    assert is_calm(text)


async def test_start_with_down_source_still_works(svc):
    ev = await svc.evening.start({"momentum": _boom})
    assert "momentum" in ev["down"] and ev["summary"]


async def test_notes_added_today_is_a_count(svc, conn):
    now = int(svc.now().timestamp())
    for t in ("note one", "note two"):
        conn.execute(
            "INSERT INTO memories(text,kind,origin,created_utc,updated_utc) VALUES(?, 'fact','user',?,?)",
            (t, now, now),
        )
    ev = await svc.evening.start({})
    assert "2 notes added" in ev["summary"] and "note one" not in ev["summary"]


async def test_answers_store_replace_and_default_categories(svc):
    svc.evening.answer("well", "shipped the demo")
    svc.evening.answer("open", "pricing page: first thing tomorrow")
    svc.evening.answer("open", "pricing page and invoices")  # same day: replaced
    last = svc.evening.last()
    assert last["answers"]["open"] == {"text": "pricing page and invoices", "category": "startup"}
    assert last["answers"]["well"]["category"] == "general"
    svc.evening.answer("letgo", "worrying about the review", category="health")
    assert svc.evening.last()["answers"]["letgo"]["category"] == "health"
    with pytest.raises(RitualError):
        svc.evening.answer("nope", "x")
    with pytest.raises(RitualError):
        svc.evening.answer("well", "   ")
    with pytest.raises(RitualError):
        svc.evening.answer("well", "x", category="finance-secret")


async def test_top3_proposes_but_never_creates(svc, conn):
    before = conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0] if _has(conn, "audit_log") else 0
    out = svc.evening.top3(["Call the bank", "Send invoice", "Draft memo", "A fourth one"])
    assert [p["title"] for p in out["proposals"]] == ["Call the bank", "Send invoice", "Draft memo"]
    tomorrow = (svc.today() + timedelta(days=1)).isoformat()
    for p in out["proposals"]:
        assert p["due"] == tomorrow and p["needs_confirm"] is True
        assert p["via"] == "POST /api/v1/console/quick/task"
    assert svc.evening.last()["answers"]["top3"]["text"] == "Call the bank; Send invoice; Draft memo"
    assert (
        conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0] if _has(conn, "audit_log") else 0
    ) == before
    with pytest.raises(RitualError):
        svc.evening.top3([])


def _has(conn, name):
    return conn.execute("SELECT 1 FROM sqlite_master WHERE name=?", (name,)).fetchone() is not None


async def test_history_last_seven_evenings_and_model_safe_filter(svc, clock):
    for i in range(9):
        svc.evening.answer("well", f"day {i}")
        clock.advance(days=1)
    h = svc.evening.history(7)
    assert len(h) == 7 and h[0]["answers"]["well"]["text"] == "day 8"
    svc.evening.answer("letgo", "private worry", category="relationship")
    safe = svc.evening.history(3, model_safe=True)
    assert "letgo" not in safe[0]["answers"] and safe[0]["withheld"] == 1


async def test_carry_over_is_yesterdays_open_line_in_owner_words(svc, clock):
    assert svc.evening.carry_over() is None
    svc.evening.answer("open", "ship the pricing page first thing")
    assert svc.evening.carry_over() is None  # same day: not yet "yesterday"
    clock.advance(days=1)
    assert svc.evening.carry_over() == "ship the pricing page first thing"
    clock.advance(days=1)
    assert svc.evening.carry_over() is None  # only yesterday


async def test_carry_over_is_capped_private_and_calm(svc, clock):
    svc.evening.answer("open", "x" * 400)
    clock.advance(days=1)
    assert len(svc.evening.carry_over()) <= 120
    svc.evening.answer("open", "call mum about the move", category="relationship")  # today's private
    clock.advance(days=1)
    assert svc.evening.carry_over() is None  # private tag: never spoken
    svc.evening.answer("open", "I am so far behind on everything")
    clock.advance(days=1)
    assert svc.evening.carry_over() is None  # pressure wording is dropped, not spoken


async def test_no_streak_or_guilt_words_anywhere(svc):
    names = {k: v for k, v in vars(templates).items() if k.startswith("EVENING") and isinstance(v, str)}
    assert len(names) >= 5
    for k, v in names.items():
        assert is_calm(v) and not re.search(r"\d+ (days?|evenings?) in a row|don't|haven't", v, re.I), k
    ev = await svc.evening.start({})
    assert is_calm(" ".join([ev["summary"], *[q["text"] for q in ev["questions"]]]))


async def test_due_prompt_only_when_enabled_after_time_and_once(svc, clock):
    assert svc.due_today() == []  # off by default
    svc.settings.update({"evening_enabled": True, "evening_time": "20:30", "weekly_review_enabled": False})
    clock.dt = datetime(2026, 12, 22, 20, 0, tzinfo=UTC)
    assert svc.due_today(mark=False) == []  # before the time
    clock.dt = datetime(2026, 12, 22, 20, 31, tzinfo=UTC)
    (p,) = svc.due_today()
    assert p.kind == "evening" and p.category == "general" and "evening review" in p.text.lower()
    assert svc.due_today() == []  # once per day
    clock.advance(days=1)
    clock.dt = clock.dt.replace(hour=20, minute=45)
    assert [p.kind for p in svc.due_today()] == ["evening"]  # next day again


async def test_due_prompt_respects_quiet_hours_and_answered_day(svc, clock):
    svc.settings.update({"evening_enabled": True, "evening_time": "22:30", "weekly_review_enabled": False})
    clock.dt = datetime(2026, 12, 22, 22, 45, tzinfo=UTC)  # inside quiet hours 22:00-07:00
    assert svc.due_today() == []
    svc.settings.update({"evening_time": "21:00"})
    clock.dt = datetime(2026, 12, 22, 21, 10, tzinfo=UTC)
    svc.evening.answer("well", "done already")  # the user did it unprompted
    assert svc.due_today() == []


async def test_daily_cap_applies_to_the_evening_prompt(svc, clock):
    svc.settings.update(
        {
            "evening_enabled": True,
            "evening_time": "20:00",
            "weekly_review_enabled": False,
            "daily_prompt_cap": 0,
        }
    )
    clock.dt = datetime(2026, 12, 22, 20, 30, tzinfo=UTC)
    assert svc.due_today() == []


async def test_model_visible_due_lists_evening_prompt(svc, clock):
    svc.settings.update({"evening_enabled": True, "evening_time": "20:00", "weekly_review_enabled": False})
    clock.dt = datetime(2026, 12, 22, 20, 30, tzinfo=UTC)
    assert [p.kind for p in svc.due_model_visible(clock.dt)] == ["evening"]
