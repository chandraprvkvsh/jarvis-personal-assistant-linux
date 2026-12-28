# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
"""Interrupt budget with learning: per-kind daily cap that "not now" lowers and engagement slowly restores."""

from __future__ import annotations

import pytest

from personal_assistant.announce import grammar
from personal_assistant.announce.models import Action, AnnounceSettings
from personal_assistant.announce.policy import decide

from .fakes import World, at
from .helpers import NOON, cand, facts
from .test_suggest import GYM
from .test_voice_client import HALF, hear, make

pytestmark = pytest.mark.anyio

GYM_BODY = {"targets": [GYM], "distraction": {"over_limit": []}}


# ---- policy: the per-kind cap (pure)
def test_kind_cap_reached_turns_speech_into_a_notification():
    c = cand(kind="plan.checkin", importance=2)
    f = facts(kind_caps={"plan.checkin": 2}, kind_spoken={"plan.checkin": (NOON - 5000, NOON - 4000)})
    d = decide(c, f)
    assert d.action == Action.NOTIFY and d.rule == 10 and "daily cap" in d.reason


def test_under_the_cap_still_speaks_and_other_kinds_are_not_counted():
    c = cand(kind="plan.checkin", importance=2)
    f = facts(
        kind_caps={"plan.checkin": 2}, kind_spoken={"plan.checkin": (NOON - 5000,), "focus.limit": (1.0, 2.0)}
    )
    assert decide(c, f).action == Action.SPEAK


def test_old_speech_outside_24h_does_not_count():
    c = cand(kind="plan.checkin", importance=2)
    f = facts(kind_caps={"plan.checkin": 1}, kind_spoken={"plan.checkin": (NOON - 90000,)})
    assert decide(c, f).action == Action.SPEAK


def test_importance_3_is_exempt_from_the_learned_cap():
    c = cand(kind="reminder.due", importance=3)
    f = facts(kind_caps={"reminder.due": 1}, kind_spoken={"reminder.due": (NOON - 5000,)})
    assert decide(c, f).action == Action.SPEAK


def test_a_suggestion_over_the_cap_waits_instead_of_notifying():
    c = cand(kind="pace.gym", importance=2, suggestion=True)
    f = facts(kind_caps={"pace.gym": 1}, kind_spoken={"pace.gym": (NOON - 5000,)})
    d = decide(c, f)
    assert d.action == Action.WAIT and d.rule == 10


def test_health_is_never_spoken_whatever_the_caps_say():
    for c in (
        cand(kind="health.nudge", importance=3, privacy="health"),
        cand(kind="wellbeing.nudge", privacy="mental_health"),
    ):
        s = AnnounceSettings(kinds={"health.nudge": True, "wellbeing.nudge": True})
        assert decide(c, facts(settings=s, kind_caps={c.kind: 50})).action != Action.SPEAK


# ---- learning (service, fake clock)
async def reminder_spoken(w, iid=1, h=10, m=0):
    w.remind(iid, "Call mum", at(h, m))
    await w.tick(at(h, m, 5))
    return f"momentum.reminder:{iid}:{int(at(h, m))}"


async def test_not_today_lowers_the_kinds_cap_and_it_is_visible(tmp_path):
    w = World(tmp_path, at(9, 59))
    base = w.svc.settings().budget.kind_per_day
    await reminder_spoken(w)
    assert (
        await w.svc.handle_intent(grammar.parse("not today"), "c1") == "Okay, quiet on that until tomorrow."
    )
    (rec,) = w.svc.learned_view()
    assert rec["kind"] == "reminder.due" and rec["negative"] == 1 and rec["positive"] == 0
    assert rec["cap"] == base - 1 and rec["base"] == base and rec["last_utc"] == int(at(10, 0, 5))
    assert rec["label"] == "reminder"


async def test_not_now_later_counts_as_a_no_and_ack_as_engagement(tmp_path):
    w = World(tmp_path, at(9, 59))
    await reminder_spoken(w, 1)
    await w.svc.handle_intent(grammar.parse("not now"), "c1")  # LATER outside a suggestion
    (rec,) = w.svc.learned_view()
    assert rec["negative"] == 1
    await reminder_spoken(w, 2, 11)
    await w.svc.handle_intent(grammar.parse("done"), "c1")
    (rec,) = w.svc.learned_view()
    assert rec["positive"] == 1 and rec["negative"] == 1


async def test_cap_has_a_floor_of_one(tmp_path):
    w = World(tmp_path, at(9, 59))
    for _ in range(30):
        w.svc.state.learn("plan.checkin", False, at(10, 0), "not today")
    (rec,) = w.svc.learned_view()
    assert rec["cap"] == 1 and rec["negative"] == 30
    w.svc.update_settings({"budget": {"kind_per_day": 1}})
    assert w.svc.learned_view()[0]["cap"] == 1


async def test_recovery_is_slow_and_never_above_the_base(tmp_path):
    w = World(tmp_path, at(10, 0))
    base = w.svc.settings().budget.kind_per_day
    for _ in range(4):
        w.svc.state.learn("plan.checkin", False, at(10, 0), "not today")
    assert w.svc.learned_view()[0]["cap"] == base - 4
    w.svc.state.learn("plan.checkin", True, at(10, 1), "acknowledged")
    assert w.svc.learned_view()[0]["cap"] == base - 4  # one yes is not enough
    w.svc.state.learn("plan.checkin", True, at(10, 2), "acknowledged")
    assert w.svc.learned_view()[0]["cap"] == base - 3  # two yeses restore one
    for _ in range(40):
        w.svc.state.learn("plan.checkin", True, at(10, 3), "acknowledged")
    assert w.svc.learned_view()[0]["cap"] == base


async def test_suggestion_no_is_negative_and_yes_is_positive(tmp_path):
    w = World(tmp_path, at(18, 0, 10))
    w.focus.status_body = GYM_BODY
    await w.tick()
    await w.svc.handle_intent(grammar.parse("no", suggestion=True), "c1")
    (rec,) = w.svc.learned_view()
    assert rec["kind"] == "pace.gym" and rec["negative"] == 1
    w2 = World(tmp_path / "y", at(18, 0, 10))
    w2.focus.status_body = GYM_BODY
    await w2.tick()
    await w2.svc.handle_intent(grammar.parse("yes", suggestion=True), "c1")
    assert w2.svc.learned_view()[0]["positive"] == 1


async def test_silence_on_a_suggestion_counts_as_no_only_if_the_user_is_around(tmp_path):
    w = World(tmp_path, at(18, 0, 10))
    w.focus.status_body = GYM_BODY
    w.svc.note_interaction()  # a gated utterance a moment ago: the user is here
    await w.tick()
    await w.tick(at(18, 5))  # window closed with no answer
    (rec,) = w.svc.learned_view()
    assert rec["kind"] == "pace.gym" and rec["negative"] == 1 and "silence" in rec["last_why"]
    away = World(tmp_path / "away", at(18, 0, 10))  # never interacted today: silence says nothing
    away.focus.status_body = GYM_BODY
    await away.tick()
    await away.tick(at(18, 5))
    assert away.svc.learned_view() == []


async def test_silence_does_not_count_when_the_last_interaction_is_old(tmp_path):
    w = World(tmp_path, at(15, 0))
    w.svc.note_interaction()
    w.focus.status_body = GYM_BODY
    w.clock.to(at(18, 0, 10))  # three hours later
    await w.tick()
    await w.tick(at(18, 5))
    assert w.svc.learned_view() == []


async def test_learned_cap_is_enforced_by_the_tick(tmp_path):
    w = World(tmp_path, at(9, 59))
    w.svc.update_settings({"budget": {"min_gap_s": 0}})
    w.mom.blocks = [{"id": 4, "title": "Deep work", "start_local": "2026-12-10T10:00"}]
    for _ in range(20):
        w.svc.state.learn("plan.checkin", False, at(9, 0), "not today")  # cap is 1 now
    await w.tick(at(10, 0, 5))
    assert len(w.said) == 1
    w.mom.blocks.append({"id": 5, "title": "Inbox", "start_local": "2026-12-10T10:10"})
    await w.tick(at(10, 10, 5))
    assert len(w.said) == 1  # over the learned cap: a notification instead
    assert any("time" in n[1].lower() or "block" in n[1].lower() or n[1] for n in w.notifier.sent)
    # a day later the first utterance has left the rolling 24 h window
    w.mom.blocks = [{"id": 6, "title": "Review", "start_local": "2026-12-11T10:30"}]
    await w.tick(at(10, 30, 5, day=11))
    assert len(w.said) == 2


async def test_health_and_digest_kinds_are_never_learned(tmp_path):
    w = World(tmp_path, at(10, 0))
    for k in ("health.nudge", "wellbeing.nudge", "digest", "made.up"):
        w.svc.state.learn(k, False, at(10, 0), "not today")
    assert w.svc.learned_view() == []


# ---- reset
async def test_reset_one_kind_or_everything(tmp_path):
    w = World(tmp_path, at(10, 0))
    w.svc.state.learn("plan.checkin", False, at(10, 0), "not today")
    w.svc.state.learn("pace.gym", False, at(10, 0), "no")
    w.svc.reset_learned("plan.checkin")
    assert [r["kind"] for r in w.svc.learned_view()] == ["pace.gym"]
    w.svc.reset_learned()
    assert w.svc.learned_view() == []
    assert w.svc.state.snapshot(at(10, 0))["learn"] == {}


async def test_learning_survives_a_restart(tmp_path):
    w = World(tmp_path, at(10, 0))
    w.svc.state.learn("plan.checkin", False, at(10, 0), "not today")
    from personal_assistant.announce.store import RuntimeState

    assert RuntimeState(w.rt.conn).snapshot(at(10, 1))["learn"]["plan.checkin"]["penalty"] == 1.0


# ---- echo / TV: same gated grammar rules
async def test_a_bare_not_today_from_a_full_duplex_mic_teaches_nothing(tmp_path):
    w, session, sink, events, tts, inner, detach, run = await make(tmp_path, heard="not today")
    w.remind(7, "Take the parcel", at(10, 0))
    await w.tick()
    await hear(session)  # a TV said it: no press, no wake phrase, no half-duplex
    assert w.svc.learned_view() == []
    assert w.row(f"momentum.reminder:7:{int(at(10, 0))}").state == "spoken"
    detach()
    run.cancel()


async def test_wake_phrase_plus_not_today_teaches(tmp_path):
    w, session, sink, events, tts, inner, detach, run = await make(tmp_path, heard="hey jarvis not today")
    w.remind(7, "Take the parcel", at(10, 0))
    await w.tick()
    await hear(session)
    assert [(r["kind"], r["negative"]) for r in w.svc.learned_view()] == [("reminder.due", 1)]
    detach()
    run.cancel()


async def test_half_duplex_client_not_now_teaches(tmp_path):
    w, session, sink, events, tts, inner, detach, run = await make(tmp_path, heard="not now")
    session.client_caps = dict(HALF)
    w.remind(7, "Take the parcel", at(10, 0))
    await w.tick()
    await hear(session)
    assert w.svc.learned_view()[0]["negative"] == 1
    detach()
    run.cancel()


# ---- defer while the user is speaking
async def test_the_client_is_busy_while_the_user_speaks_and_does_not_start_speech(tmp_path):
    w, session, sink, events, tts, inner, detach, run = await make(tmp_path)
    (client,) = w.svc.clients.clients
    assert client.busy is False
    session._in_speech = True  # the VAD heard the user start
    assert client.busy is True and w.svc.clients.pick() is None
    assert await client.speak("Reminder.", "k", "reminder.due") is None and sink.played == []
    session._in_speech = False
    session._ptt_active = True  # button held
    assert client.busy is True
    session._ptt_active = False
    assert client.busy is False
    detach()
    run.cancel()


async def test_speech_is_deferred_not_lost_while_the_user_speaks(tmp_path):
    w, session, sink, events, tts, inner, detach, run = await make(tmp_path)
    w.remind(7, "Take the parcel", at(10, 0))
    session._in_speech = True
    rep = await w.tick()
    assert rep.spoken == [] and sink.played == []
    assert w.row(f"momentum.reminder:7:{int(at(10, 0))}").state == "pending"
    session._in_speech = False
    await w.tick(at(10, 1, 10))
    assert len(sink.played) == 1  # said once the user has finished
    detach()
    run.cancel()


async def test_a_user_who_starts_talking_during_synthesis_cancels_the_announcement(tmp_path):
    w, session, sink, events, tts, inner, detach, run = await make(tmp_path)
    (client,) = w.svc.clients.clients
    orig = tts.synthesize

    def synth(*a, **k):
        session._in_speech = True  # the user starts while we are still synthesising
        return orig(*a, **k)

    tts.synthesize = synth
    assert await client.speak("Reminder.", "k", "reminder.due") is None
    assert sink.played == [] and not any(e["type"] == "announce_begin" for e in events)
    detach()
    run.cancel()
