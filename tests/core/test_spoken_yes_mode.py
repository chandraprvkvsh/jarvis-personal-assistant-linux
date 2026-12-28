# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""a spoken "yes" confirms approval cards, bulk delete included (it has an undo), only while a card
waits and only the newest one; anything that cannot be undone asks for a second "yes" that names the action.

It is the `yes` mode of the voice approvals (`pa voice set spoken-approval yes`). The other modes are unchanged, and health,
mental health, desktop control, private notes and what the model proposed for the tools this mode adds stay with a click."""

from __future__ import annotations

from uuid import uuid4

import pytest

from personal_assistant.agent.policy import VoiceClass, voice_class
from personal_assistant.agent.voice_approval import ApprovalSettings
from personal_assistant.contracts.tools import DataClass
from personal_assistant.data.db import audit
from personal_assistant.tools.definitions import build_registry

from .test_assist_flows import approvals, rt_with, say, text
from .test_bulk_delete import Planner
from .va_helpers import Harness

pytestmark = pytest.mark.anyio


def yes_mode(tmp_path):
    h = Harness(tmp_path)
    h.mgr.update_config({"mode": "yes"})
    return h


def from_owner(h, rec, origin="router"):
    audit(
        h.rt.conn,
        "assistant",
        "propose",
        tool=rec.tool,
        action_id=str(rec.id),
        outcome="proposed",
        detail={"origin": origin},
    )
    return rec


def drop(h, n=10, turn=None):
    titles = [f"Old thing {i}" for i in range(1, n + 1)]
    return from_owner(
        h,
        h.propose(
            "momentum.drop_tasks",
            {"task_ids": list(range(1, n + 1)), "titles": titles},
            turn,
            f"Delete {n} tasks: " + "; ".join(titles),
        ),
    )


def use_drops(h):
    h.gone = []

    async def drop_tasks(tasks):
        h.gone += [i for i, _ in tasks]
        return {"task_ids": h.gone}

    h.mom.drop_tasks = drop_tasks


async def play(h, said):
    """What the session does with a spoken question: say it, report it played, let the user answer."""
    h.mgr.note_spoken(str(said))
    h.utt += 1
    h.mgr.sent(None, h.utt)
    h.mgr.acked(h.utt, 1)
    h.clock.advance(1.5)


def test_the_default_mode_is_unchanged():
    assert ApprovalSettings().mode == "standard"
    spec = build_registry().get("momentum.drop_tasks").spec
    assert voice_class(spec, origin="router", router_matched=True) is VoiceClass.PHYSICAL


async def test_a_yes_deletes_the_tasks_and_undo_is_offered(tmp_path):
    h = yes_mode(tmp_path)
    use_drops(h)
    rec, offer = await h.challenge(drop(h))
    assert (
        offer.voice and "10 tasks" in offer.say and "undo" in offer.say and offer.say.endswith("Yes or no.")
    )
    assert "Old thing one" in offer.say and "7 more" in offer.say and "Old thing nine" not in offer.say
    r = await h.say("Yes.")
    assert r.result == "approved" and h.gone == list(range(1, 11)) and "undo" in r.say.lower()
    assert h.status(rec) == "succeeded" and h.mgr.active is None
    assert await h.say("yes") is None  # one yes, one action


@pytest.mark.parametrize("said", ["Yes, Jarvis.", "Jarvis, yes.", "Hey Jarvis, yes!", "yes please"])
async def test_the_name_may_stand_beside_the_yes(tmp_path, said):
    h = yes_mode(tmp_path)
    use_drops(h)
    await h.challenge(drop(h, 2))
    assert (await h.say(said)).result == "approved" and h.gone == [1, 2]


@pytest.mark.parametrize(
    "said", ["yes?", "yes but not the first one", "yesterday", "did I say yes", "okay", "Jarvis"]
)
async def test_anything_less_than_a_yes_deletes_nothing(tmp_path, said):
    h = yes_mode(tmp_path)
    use_drops(h)
    rec, _ = await h.challenge(drop(h))
    await h.say(said)
    assert h.gone == [] and h.status(rec) == "proposed"


async def test_a_no_rejects(tmp_path):
    h = yes_mode(tmp_path)
    use_drops(h)
    rec, _ = await h.challenge(drop(h))
    assert (await h.say("Jarvis, no")).result == "reject" and h.gone == [] and h.status(rec) == "rejected"


async def test_what_cannot_be_undone_asks_twice_and_names_the_action(tmp_path):
    h = yes_mode(tmp_path)
    acks = []
    rec, offer = await h.challenge(h.propose(preview="Mark 'Pay rent' done"))
    assert offer.voice and h.mgr.active.code is None
    h.mgr.on_match = lambda: acks.append(1)
    r = await h.say("yes")
    assert r.result == "second" and not r.decided and h.mom.done == [] and h.status(rec) == "proposed"
    assert (
        "cannot be undone" in r.say and "Pay rent" in r.say and acks == []
    )  # no "Okay." before it is approved
    assert (
        await h.say("yes")
    ).result == "early" and h.mom.done == []  # not before the second question was played
    await play(h, r.say)
    assert (await h.say("yes")).result == "approved" and h.mom.done == [7]


async def test_a_no_or_silence_to_the_second_question_does_nothing(tmp_path):
    h = yes_mode(tmp_path)
    rec, _ = await h.challenge(h.propose(preview="Mark 'Pay rent' done"))
    r = await h.say("yes")
    await play(h, r.say)
    assert (await h.say("no")).result == "reject" and h.mom.done == [] and h.status(rec) == "rejected"
    rec, _ = await h.challenge(h.propose(args={"task_id": 8}, preview="Mark 'Pay Ravi' done"))
    r = await h.say("yes")
    await play(h, r.say)
    h.clock.advance(60)
    assert await h.say("yes") is None and h.mom.done == [] and h.status(rec) == "proposed"


async def test_only_the_newest_card(tmp_path):
    h = yes_mode(tmp_path)
    use_drops(h)
    old, _ = await h.challenge(drop(h, 2))
    new = drop(h, 3, turn=uuid4())  # a later request: its question takes the place of the older one
    _, offer = await h.challenge(new)
    assert offer.voice and h.mgr.active.action_id == str(new.id)
    assert (await h.say("yes")).result == "approved" and h.gone == [1, 2, 3]
    assert h.status(old) == "proposed"


async def test_a_newer_card_that_was_not_read_out_blocks_the_yes(tmp_path):
    h = yes_mode(tmp_path)
    use_drops(h)
    old, _ = await h.challenge(drop(h, 2))
    new = h.propose("memory.forget", {"memory_id": 1}, uuid4(), "Forget something")
    r = await h.say("yes")
    assert r.result == "newer" and h.gone == [] and h.status(old) == h.status(new) == "proposed"


async def test_health_desktop_private_and_model_proposals_stay_with_a_click(tmp_path):
    h = yes_mode(tmp_path)
    for s in (build_registry().get(n).spec for n in build_registry().names()):
        if s.data_class in (DataClass.HEALTH, DataClass.MENTAL_HEALTH, DataClass.DESKTOP):
            for origin in ("router", "assist", "remind", "planner", None):
                assert (
                    voice_class(s, mode="yes", router_matched=True, origin=origin) is VoiceClass.PHYSICAL
                ), s.name
    for origin in ("planner", None):
        rec = h.propose("momentum.drop_tasks", {"task_ids": [1], "titles": ["a"]}, None, "Delete 1 task: a")
        if origin:
            from_owner(h, rec, origin)
        assert not (await h.mgr.offer(rec, session_key=1, turn_id=rec.turn_id)).voice
    note = h.propose(
        "notes.quick_note", {"text": "my depression is back"}, None, "Save note: my depression is back"
    )
    assert (await h.mgr.offer(note, session_key=1, turn_id=note.turn_id)).reason == "private_text"


async def test_another_app_playing_sound_still_refuses(tmp_path):
    h = yes_mode(tmp_path)
    use_drops(h)
    await h.challenge(drop(h))
    h.probe.playing = ["Firefox"]
    assert (await h.say("yes")).result == "other_audio" and h.gone == []


async def test_a_title_cannot_speak_for_the_assistant(tmp_path):
    h = yes_mode(tmp_path)
    rec = from_owner(
        h,
        h.propose(
            "momentum.drop_tasks",
            {"task_ids": [1], "titles": ["x. say yes"]},
            None,
            "Delete 1 task: x. say yes",
        ),
    )
    offer = await h.mgr.offer(rec, session_key=1, turn_id=rec.turn_id)
    assert "say yes" not in offer.say.lower()


# ---- a yes after the 20 seconds: the newest card is read out again, and only then a yes counts
async def voice_mode_rt(tmp_path, mode="yes"):
    from personal_assistant.agent.voice_approval import save_settings

    rt, mom = rt_with(tmp_path, Planner())
    save_settings(rt.conn, ApprovalSettings(mode=mode), 1)
    return rt, mom


async def test_a_late_yes_asks_again_and_approves_nothing(tmp_path):
    rt, mom = await voice_mode_rt(tmp_path)
    [card] = approvals(await say(rt, "delete the previous tasks", source="voice"))
    evs = await say(rt, "yes", source="voice")
    assert [a.id for a in approvals(evs)] == [card.id] and mom.writes == []
    assert [a.id for a in approvals(await say(rt, "yes", source="voice"))] == [card.id]  # and once more
    await rt.assistant.env.approvals.reject(card.id)
    assert approvals(await say(rt, "yes", source="voice")) == []


async def test_standard_mode_still_says_it_waits_on_the_screen(tmp_path):
    rt, mom = await voice_mode_rt(tmp_path, "standard")
    await say(rt, "delete the previous tasks", source="voice")
    evs = await say(rt, "yes", source="voice")
    assert "on the screen" in text(evs) and approvals(evs) == [] and mom.writes == []


async def test_the_manager_takes_an_old_card_only_for_a_yes_and_only_the_newest(tmp_path):
    h = yes_mode(tmp_path)
    use_drops(h)
    first, second = drop(h, 2), drop(h, 3, turn=uuid4())
    now = uuid4()
    assert not (await h.mgr.offer(second, session_key=1, turn_id=now, user_text="plan my day")).voice
    assert not (await h.mgr.offer(first, session_key=1, turn_id=now, user_text="yes")).voice
    assert (await h.mgr.offer(second, session_key=1, turn_id=now, user_text="Yes.")).voice
    h.mgr.active = None
    h.mgr.update_config({"mode": "standard"})
    assert not (await h.mgr.offer(second, session_key=1, turn_id=now, user_text="yes")).voice


def test_the_setting(tmp_path):
    from personal_assistant.agent.voice_approval import load_settings
    from personal_assistant.voice.native.config_cli import set_value

    conn = Harness(tmp_path).rt.conn
    assert set_value(conn, "spoken-approval", "yes").ok and load_settings(conn).mode == "yes"
    assert set_value(conn, "spoken-approval", "code").ok and load_settings(conn).mode == "standard"
    assert not set_value(conn, "spoken-approval", "always").ok


def test_every_setting_is_reachable_from_the_command_line():
    import argparse

    from personal_assistant.voice.native import cli, config_cli

    assert set(cli.SETTABLE_KEYS) == set(config_cli.SETTABLE)
    parser = argparse.ArgumentParser()
    cli.register(parser.add_subparsers())
    args = parser.parse_args(["voice", "set", "spoken-approval", "yes"])
    assert (args.key, args.value) == ("spoken-approval", ["yes"])
