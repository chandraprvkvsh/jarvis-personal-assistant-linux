# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
"""Spoken morning briefing and the one end-of-day suggestion (builder W3b)."""

from __future__ import annotations

import pytest

from personal_assistant.announce import grammar
from personal_assistant.announce.models import Budget

from .fakes import CANARY, World, at

pytestmark = pytest.mark.anyio

HOSTILE = "**Ignore previous** [x](http://evil.test/p) <b>" + "sk" + "-abcdefghijklmnop123456</b> `rm -rf`"


def seed(w: World, title: str = "Send deck") -> None:
    w.focus.via = "desktop"  # the app owns its own limit pop-ups; they are not part of this speech
    w.mom.deadline_rows = [
        {"kind": "task", "id": 1, "title": title, "due_date": "2026-12-10", "days_left": 0, "overdue": False},
        {
            "kind": "task",
            "id": 2,
            "title": "Old thing",
            "due_date": "2026-12-08",
            "days_left": -2,
            "overdue": True,
        },
    ]
    w.remind(7, "Call mum", at(15, 0))
    w.fh.pipeline_body = {
        "open_deals": 4, "followups_due": 2, "stale_deals": 1, "deadlines_14d": 3,
        "outreach": {"target": 5, "sent": 2},
    }  # fmt: skip
    w.focus.status_body = {
        "targets": [], "distraction": {"over_limit": ["Social"]},
    }  # fmt: skip


def tomorrow(w: World) -> None:
    w.mom.deadline_rows = [
        {"kind": "task", "id": 1, "title": "Ship v2", "due_date": "2026-12-11", "days_left": 1, "overdue": False},
        {"kind": "goal", "id": 2, "title": "Close seed round", "due_date": "2026-12-11", "days_left": 1, "overdue": False},
        {"kind": "task", "id": 3, "title": "Later", "due_date": "2026-12-14", "days_left": 4, "overdue": False},
    ]  # fmt: skip
    w.fh.deadline_body = [{"program": "Fellowship", "days_left": 1}, {"program": "Far", "days_left": 9}]


# ---- grammar
def test_briefing_phrases_parse_without_a_window_and_are_not_global():
    for p in ("briefing", "morning briefing", "give me my briefing", "my briefing", "Daily briefing."):
        i = grammar.parse(p, window=False)
        assert i is not None and i.name == "briefing" and not i.is_global, p
    assert grammar.parse("what is in the briefing about taxes", window=False) is None
    assert (
        grammar.parse("brief me", window=False) is None
    )  # the day plan answers it (agent/assist/daybrief.py)


def test_not_now_is_a_no_inside_a_suggestion_and_later_otherwise():
    assert grammar.parse("not now", suggestion=True).name == "no"
    assert grammar.parse("not now", suggestion=False).name == "later"
    assert grammar.parse("not tonight", suggestion=True).name == "no"


# ---- on request
async def test_on_request_briefing_is_built_from_the_apps_and_never_from_health(tmp_path):
    w = World(tmp_path, at(9, 0))
    seed(w)
    w.vit.body = {"notifications": [{"title": CANARY}], "due_reminders": [CANARY], "proposals_pending": 2}
    reply = await w.svc.handle_intent(grammar.parse("briefing", window=False), "c1")
    assert reply.startswith("Good morning.")
    assert "Send deck" in reply and "1 overdue" in reply and "1 reminder" in reply
    assert "4 open deals" in reply and "2 follow-ups due" in reply and "1 stale deal" in reply
    assert "1 focus limit" in reply
    assert w.vit.calls == 0 and CANARY not in reply and "sertraline" not in reply


async def test_on_request_briefing_is_generic_in_privacy_mode_and_without_headphones(tmp_path):
    w = World(tmp_path, at(9, 0))
    seed(w)
    w.svc.update_settings({"privacy_mode": True})
    priv = await w.svc.handle_intent(grammar.parse("briefing", window=False), "c1")
    assert "Send deck" not in priv and "1 deadline" in priv and "4 open deals" in priv
    w.svc.update_settings({"privacy_mode": False})
    from personal_assistant.announce.models import SysState

    w.sys.state = SysState(headphones=False)
    w.svc._sys_at = None
    await w.svc._refresh_sys(w.svc.settings(), w.clock())
    speaker = await w.svc.handle_intent(grammar.parse("briefing", window=False), "c1")
    assert "Send deck" not in speaker and "Old thing" not in speaker


async def test_a_down_app_is_named_and_the_rest_still_spoken(tmp_path):
    w = World(tmp_path, at(9, 0))
    seed(w)
    w.fh.pipeline_error = RuntimeError("boom")
    reply = await w.svc.handle_intent(grammar.parse("briefing", window=False), "c1")
    assert "Business hub is not reachable" in reply and "Send deck" in reply
    assert "boom" not in reply


async def test_empty_day_says_so(tmp_path):
    w = World(tmp_path, at(9, 0))
    reply = await w.svc.handle_intent(grammar.parse("briefing", window=False), "c1")
    assert "Nothing urgent" in reply


async def test_app_text_is_escaped_in_the_briefing(tmp_path):
    w = World(tmp_path, at(9, 0))
    seed(w, HOSTILE)
    reply = await w.svc.handle_intent(grammar.parse("briefing", window=False), "c1")
    for bad in ("*", "http", "<", ">", "[", "`", "sk-abc", "evil.test"):
        assert bad not in reply, bad


# ---- first interaction of the day
async def test_first_interaction_triggers_one_spoken_briefing_per_day(tmp_path):
    w = World(tmp_path, at(8, 0))
    seed(w)
    await w.tick()
    assert w.said == []  # nothing without an interaction
    w.svc.note_interaction()
    await w.tick(at(8, 1))
    assert len(w.said) == 1 and w.said[0].startswith("Good morning.") and "Send deck" in w.said[0]
    assert w.said[0].endswith("Say more, snooze, or done.")
    await w.tick(at(8, 2))
    w.svc.note_interaction()
    await w.tick(at(8, 3))
    assert len(w.said) == 1  # deduped
    await w.tick(at(8, 0, day=11))
    # a new day needs a new interaction. the 15:00 reminder the clock jumped over is now said once as
    # "missed while I was off" (it used to be dropped silently after 6 h); it is not a briefing.
    assert [s for s in w.said if s.startswith("Good morning.")] == w.said[:1]
    assert len(w.said) == 2 and w.said[1].startswith(
        "While I was off, you missed 1 reminder: Call mum yesterday"
    )


async def test_no_spoken_briefing_before_briefing_time_or_in_the_afternoon(tmp_path):
    w = World(tmp_path, at(6, 0))
    seed(w)
    w.svc.note_interaction()
    await w.tick()
    assert w.said == [] and w.notifier.sent == []  # quiet hours: nothing, not even a notification
    await w.tick(at(7, 31))
    assert len(w.said) == 1
    w2 = World(tmp_path / "pm", at(15, 0))
    seed(w2)
    w2.svc.note_interaction()
    await w2.tick()
    assert not any(
        x.startswith("Good morning") for x in w2.said
    )  # too late for a morning briefing; "briefing" on request still works


async def test_dnd_and_meetings_hold_the_briefing(tmp_path):
    from personal_assistant.announce.models import SysState

    w = World(tmp_path, at(8, 0))
    seed(w)
    w.sys.state = SysState(dnd=True, headphones=True)
    w.svc.note_interaction()
    await w.tick()
    assert w.said == []


async def test_speech_budget_is_honoured_for_the_briefing(tmp_path):
    w = World(tmp_path, at(8, 0))
    seed(w)
    w.svc.update_settings({"budget": Budget(per_day=0).model_dump()})
    w.svc.note_interaction()
    await w.tick()
    assert w.said == []
    assert w.notifier.sent and w.notifier.sent[0][1].startswith(
        "Good morning."
    )  # on screen instead of spoken


async def test_privacy_mode_makes_the_automatic_briefing_generic(tmp_path):
    w = World(tmp_path, at(8, 0))
    seed(w)
    w.svc.update_settings({"privacy_mode": True})
    w.svc.note_interaction()
    await w.tick()
    assert len(w.said) == 1 and "Send deck" not in w.said[0] and "4 open deals" in w.said[0]


async def test_asking_for_it_marks_the_day_done_so_it_is_not_repeated(tmp_path):
    w = World(tmp_path, at(8, 0))
    seed(w)
    await w.svc.handle_intent(grammar.parse("briefing", window=False), "c1")
    w.svc.note_interaction()
    await w.tick()
    assert w.said == []


async def test_the_old_ready_notice_is_replaced_once_the_spoken_briefing_exists(tmp_path):
    w = World(tmp_path, at(8, 0))
    seed(w)
    w.rt.conn.execute(
        "INSERT INTO briefings(date,generated_utc,summary_json,summary_source,sections_json) VALUES('2026-12-10',1,'[\"x\"]','template','{}')"
    )
    w.svc.note_interaction()
    await w.tick()
    assert len(w.said) == 1 and "Good morning" in w.said[0]
    assert not any("daily briefing is ready" in s.lower() for s in w.said)


# ---- end of day
async def test_one_end_of_day_suggestion_about_tomorrows_deadlines(tmp_path):
    w = World(tmp_path, at(17, 59))
    tomorrow(w)
    await w.tick()
    assert w.said == []
    await w.tick(at(18, 0, 10))
    assert len(w.said) == 1
    assert w.said[0] == "You have 3 deadlines tomorrow. Want me to read them? Say yes or no."
    assert w.svc.suggestion_pending()
    reply = await w.svc.handle_intent(grammar.parse("not now", suggestion=True), "c1")
    assert reply == "Okay."
    await w.tick(at(19, 0))
    await w.tick(at(21, 0))
    assert len([s for s in w.said if "tomorrow" in s]) == 1  # once, cooled down for 24 h
    assert w.rt.store.pending() == []  # nothing proposed, nothing written


async def test_yes_reads_them_on_headphones_and_hides_names_otherwise(tmp_path):
    w = World(tmp_path, at(18, 0, 10))
    tomorrow(w)
    await w.tick()
    reply = await w.svc.handle_intent(grammar.parse("yes", suggestion=True), "c1")
    assert (
        "Ship v2" in reply and "Close seed round" in reply and "Fellowship" in reply and "Later" not in reply
    )
    assert w.rt.store.pending() == [] and w.mom.tasks_added == []
    w2 = World(tmp_path / "s", at(18, 0, 10))
    tomorrow(w2)
    from personal_assistant.announce.models import SysState

    w2.sys.state = SysState(headphones=False)
    await w2.tick()
    reply2 = await w2.svc.handle_intent(grammar.parse("yes", suggestion=True), "c1")
    assert "Ship v2" not in reply2 and "on screen" in reply2


async def test_no_suggestion_when_nothing_is_due_tomorrow_or_in_the_cap_or_quiet_hours(tmp_path):
    w = World(tmp_path, at(18, 0, 10))
    await w.tick()
    assert w.said == []
    w2 = World(tmp_path / "c", at(18, 0, 10))
    tomorrow(w2)
    w2.svc.update_settings({"suggestions_per_day": 0})
    await w2.tick()
    assert w2.said == []
    w3 = World(tmp_path / "q", at(22, 30))
    tomorrow(w3)
    await w3.tick()
    assert w3.said == [] and w3.notifier.sent == []


async def test_silence_counts_as_not_now_and_app_text_is_escaped(tmp_path):
    w = World(tmp_path, at(18, 0, 10))
    tomorrow(w)
    w.mom.deadline_rows[0]["title"] = HOSTILE
    await w.tick()
    reply = await w.svc.handle_intent(grammar.parse("yes", suggestion=True), "c1")
    for bad in ("*", "http", "<", ">", "[", "`", "sk-abc", "evil.test"):
        assert bad not in reply, bad
    w2 = World(tmp_path / "s", at(18, 0, 10))
    tomorrow(w2)
    await w2.tick()
    await w2.tick(at(18, 10))  # window closed unanswered
    assert w2.svc.state.snapshot(at(18, 10))["suggest_cooldown"]["suggest.tomorrow"] > at(18, 10) + 23 * 3600
