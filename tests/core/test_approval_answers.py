"""Spoken approval answers found of the voice E2E.

1. The 20 s window is for SAYING the answer. It was judged when recognition finished, so an answer said at second 12
   that needed the second recogniser (8 to 10 s) arrived "after" the window and the action stayed proposed.
2. A Hinglish "no" ("nahi", "rehne do") in any reading rejects or cancels: the safe direction, no setting.
3. Natural yes forms ("yes sir", "yeah go ahead", "haan kar do") approve ONLY a yes-or-no challenge of class A, ONLY
   when the user has switched `natural_yes` on (default off), and never with other words around them.
"""

from __future__ import annotations

import pytest

from personal_assistant.agent.voice_approval import LATE_ANSWER_GRACE_S, WINDOW_S, ApprovalSettings

from .va_helpers import LOGP, Harness

pytestmark = pytest.mark.anyio


async def class_a(tmp_path, **settings):
    h = Harness(tmp_path)
    if settings:
        h.mgr.update_config(settings)
    rec = h.propose("business_hub.add_task", {"title": "Call Ravi"}, preview="Add task: call Ravi")
    _, offer = await h.challenge(rec)
    assert offer.voice and h.mgr.active.code is None
    return h, rec


# ------------------------------------------------------------------ 1. the window is for saying the answer
async def test_an_answer_said_inside_the_window_counts_when_recognition_ends_after_it(tmp_path):
    h, rec = await class_a(tmp_path)
    h.clock.advance(WINDOW_S + 3.0)  # recognition finished 4.5 s after the window closed ...
    r = await h.say("yes", ago=9.0)  # ... of an answer that began 4.5 s before it did
    assert r is not None and r.result == "approved" and len(h.fh.added) == 1


async def test_an_answer_begun_after_the_window_is_too_late(tmp_path):
    h, rec = await class_a(tmp_path)
    h.clock.advance(WINDOW_S + 3.0)
    r = await h.say("yes", ago=1.0)
    assert r is None and h.fh.added == [] and h.status(rec) == "proposed" and h.mgr.active is None


async def test_the_grace_is_bounded(tmp_path):
    h, rec = await class_a(tmp_path)
    h.clock.advance(WINDOW_S + LATE_ANSWER_GRACE_S + 1.0)
    r = await h.say("yes", ago=LATE_ANSWER_GRACE_S + 5.0)  # "begun in time", but far too long ago to believe
    assert r is None and h.fh.added == [] and h.status(rec) == "proposed"


async def test_nothing_else_changes_while_a_late_answer_may_arrive(tmp_path):
    h, rec = await class_a(tmp_path)
    h.clock.advance(WINDOW_S + 2.0)
    assert h.mgr.challenge_live()  # still the one challenge: no second one, nothing speaks over it
    other = h.propose("business_hub.add_task", {"title": "Other"}, preview="Add task: other")
    offer = await h.mgr.offer(other, session_key=1, turn_id=other.turn_id)
    assert not offer.voice and offer.reason == "busy"
    h.clock.advance(LATE_ANSWER_GRACE_S)
    assert not h.mgr.challenge_live()
    assert [tuple(r)[0] for r in h.rt.conn.execute("SELECT state FROM approval_challenges")] == ["expired"]


async def test_a_code_said_in_time_and_recognised_late(tmp_path):
    h = Harness(tmp_path)
    rec, _ = await h.challenge()
    code = h.code
    h.clock.advance(WINDOW_S + 2.0)
    r = await h.say(f"confirm {code}", ago=8.0)
    assert r is not None and r.result == "approved" and h.mom.done == [7]


# ------------------------------------------------------------------ 2. a Hinglish no
@pytest.mark.parametrize(
    "roman", ["nahi", "Nahi.", "nahin", "rehne do", "Rahne do.", "mat karo", "cancel kar do"]
)
async def test_a_hinglish_no_in_the_roman_reading_never_approves_and_ends_the_challenge(tmp_path, roman):
    h, rec = await class_a(tmp_path)
    r = await h.mgr.heard(
        "Rehanidor.", avg_logprob=-0.75, started_ago=0.5, session_key=1, alts=[(roman, -0.5)]
    )
    assert r is not None and r.result in ("reject", "cancel")
    assert h.fh.added == [] and h.status(rec) in ("rejected", "proposed") and h.mgr.active is None


async def test_nahi_as_the_first_reading(tmp_path):
    h, rec = await class_a(tmp_path)
    r = await h.say("Nahi!")
    assert r is not None and r.result == "reject" and h.status(rec) == "rejected"


# ------------------------------------------------------------------ 3. natural yes: off by default, class A only
NATURAL = ["Yes, sir.", "yeah, go ahead", "Yes, go ahead.", "go ahead"]


def test_the_setting_is_off_by_default():
    assert ApprovalSettings().natural_yes is False


@pytest.mark.parametrize("said", NATURAL)
async def test_off_by_default_a_natural_yes_approves_nothing(tmp_path, said):
    h, rec = await class_a(tmp_path)
    r = await h.say(said)
    assert (r is None or not r.decided) and h.fh.added == [] and h.status(rec) == "proposed"


@pytest.mark.parametrize("said", NATURAL)
async def test_switched_on_it_approves_a_class_a_yes_or_no(tmp_path, said):
    h, rec = await class_a(tmp_path, natural_yes=True)
    r = await h.say(said)
    assert r is not None and r.result == "approved" and len(h.fh.added) == 1
    assert h.events("approval.decided")[0]["detail_json"] == '{"via": "voice_yes"}'


@pytest.mark.parametrize("roman", ["Haan kar do.", "haan kar do", "ji haan", "haan ji"])
async def test_switched_on_a_hinglish_yes_in_the_roman_reading(tmp_path, roman):
    h, rec = await class_a(tmp_path, natural_yes=True)
    r = await h.mgr.heard(
        "Hanker Dole.", avg_logprob=-0.71, started_ago=0.5, session_key=1, alts=[(roman, -0.6)]
    )
    assert r is not None and r.result == "approved" and len(h.fh.added) == 1


async def test_off_by_default_the_roman_reading_approves_nothing(tmp_path):
    h, rec = await class_a(tmp_path)
    r = await h.mgr.heard(
        "Hanker Dole.", avg_logprob=-0.71, started_ago=0.5, session_key=1, alts=[("Haan kar do.", -0.6)]
    )
    assert (r is None or not r.decided) and h.fh.added == []


@pytest.mark.parametrize(
    "said",
    [
        "yes but make it ten",
        "yes sir but not today",
        "yeah go ahead and delete the old ones too",
        "go ahead and mark everything done",
        "yes and also add another task",
        "no go ahead",
        "don't go ahead",
        "should I go ahead",
        "yes sir no sir",
        "haan kar do aur sab delete kar do",
        "haan lekin kal",
        "go",
        "sir",
        "ahead",
        "sure thing delete it",
    ],
)
async def test_switched_on_extra_words_never_approve(tmp_path, said):
    h, rec = await class_a(tmp_path, natural_yes=True)
    r = await h.say(said)
    r2 = None
    if h.mgr.active is not None:
        r2 = await h.mgr.heard(
            "Mumble.", avg_logprob=-0.75, started_ago=0.5, session_key=1, alts=[(said, -0.4)]
        )
    assert h.fh.added == [] and h.status(rec) != "succeeded"
    assert not (r and r.decided and r.result == "approved") and not (r2 and r2.result == "approved")


async def test_switched_on_it_never_answers_a_code_challenge(tmp_path):
    h = Harness(tmp_path)
    h.mgr.update_config({"natural_yes": True})
    rec, offer = await h.challenge()  # momentum.mark_done: class B, a code
    assert h.mgr.active.code is not None
    for said in ("yes sir", "yeah go ahead", "go ahead"):
        r = await h.say(said)
        assert r is None or not r.decided
    r = await h.mgr.heard(
        "Mumble.", avg_logprob=-0.75, started_ago=0.5, session_key=1, alts=[("haan kar do", -0.4)]
    )
    assert (r is None or not r.decided) and h.mom.done == [] and h.status(rec) == "proposed"


async def test_switched_on_it_never_answers_class_b_in_convenience_mode(tmp_path):
    h = Harness(tmp_path)
    h.mgr.update_config({"natural_yes": True, "mode": "convenience"})
    rec, offer = await h.challenge()  # class B without a code in this mode
    assert offer.voice and h.mgr.active.code is None
    for said in ("yes sir", "yeah go ahead"):
        r = await h.say(said)
        assert r is None or not r.decided
    assert h.mom.done == [] and h.status(rec) == "proposed"
    r = await h.say("yes")  # the plain yes of convenience mode is unchanged
    assert r.result == "approved"


async def test_switched_on_a_health_entry_still_has_no_spoken_approval(tmp_path):
    h = Harness(tmp_path)
    h.mgr.update_config({"natural_yes": True})
    rec = h.propose(
        "vitalis.quick_log", {"kind": "activity", "fields": {"activity": "run"}}, preview="Log a run"
    )
    offer = await h.mgr.offer(rec, session_key=1, turn_id=rec.turn_id)
    assert not offer.voice and h.mgr.active is None


async def test_switched_on_the_other_checks_still_apply(tmp_path):
    h, rec = await class_a(tmp_path, natural_yes=True)
    r = await h.say("yes sir", logp=-0.95)  # doubtful
    assert r.result == "low_conf" and h.fh.added == []
    h2, rec2 = await class_a(tmp_path / "b", natural_yes=True)
    h2.probe.lock = True
    r = await h2.say("yeah go ahead")
    assert r.result == "locked" and h2.fh.added == []
    h3, rec3 = await class_a(tmp_path / "c", natural_yes=True)
    r = await h3.say("go ahead", session=2)  # another client
    assert r.result == "other_session" and h3.fh.added == []
    h4, rec4 = await class_a(tmp_path / "d", natural_yes=True)
    r = await h4.mgr.heard(
        "Mumble.", avg_logprob=LOGP, started_ago=0.5, session_key=1, alts=[("haan kar do", -0.95)]
    )
    assert (r is None or not r.decided) and h4.fh.added == []  # a doubtful Roman reading


def test_natural_yes_is_off_until_the_settings_route_is_told_otherwise() -> None:
    """The only switch: the authenticated settings route. Nothing turns it on by itself, and an unknown value is refused."""
    from personal_assistant.agent.voice_approval import ApprovalSettings
    from personal_assistant.api.voice_approvals import SettingsPatch

    assert ApprovalSettings().natural_yes is False
    assert SettingsPatch().model_dump(exclude_none=True) == {}
    assert SettingsPatch(natural_yes=True).model_dump(exclude_none=True) == {"natural_yes": True}
    assert ApprovalSettings.model_validate(
        {**ApprovalSettings().model_dump(), "natural_yes": True}
    ).natural_yes


# ------------------------------------------------------------------ 4. the yes is acknowledged before the action runs
async def test_a_matched_yes_is_acknowledged_before_the_action_runs(tmp_path):
    """After "yes" the first sound was the result, 16 to 25 s later (the Planner call). The session is told
    the moment the answer matched, so it can say "Okay." at once. Only on a match."""
    h, rec = await class_a(tmp_path)
    seen: list[int] = []
    h.mgr.on_match = lambda: seen.append(len(h.fh.added))
    r = await h.say("yes")
    assert r is not None and r.result == "approved"
    assert seen == [0]  # called once, before the task was added


@pytest.mark.parametrize("said", ["yes but make it ten", "maybe", "what is the date today"])
async def test_no_acknowledgement_without_a_match(tmp_path, said):
    h, rec = await class_a(tmp_path)
    seen: list[int] = []
    h.mgr.on_match = lambda: seen.append(1)
    await h.say(said)
    assert seen == [] and h.fh.added == []


async def test_a_failing_acknowledgement_never_blocks_the_approval(tmp_path):
    h, rec = await class_a(tmp_path)

    def boom() -> None:
        raise RuntimeError("speaker gone")

    h.mgr.on_match = boom
    r = await h.say("yes")
    assert r is not None and r.result == "approved" and len(h.fh.added) == 1
