# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
""" "Yes, do it" is a spoken yes for tasks and reminders only, never for a deletion or anything that
cannot be undone."""

from __future__ import annotations

from datetime import datetime

import pytest

from personal_assistant.agent.policy import DO_IT_TOOLS, takes_do_it
from personal_assistant.config import user_tz
from personal_assistant.tools import access
from personal_assistant.tools.definitions import build_registry
from personal_assistant.voice.speak import readback as rb

from .test_spoken_yes_mode import drop, from_owner, play, use_drops, yes_mode
from .va_helpers import Harness

pytestmark = pytest.mark.anyio


def reminder(h):
    h.added = []

    async def add_reminder(*a, **kw):
        h.added.append((a, kw))
        return {"id": 3}

    h.mom.add_reminder = add_reminder
    args = {"title": "Water the plants", "when": "2026-12-28T18:00"}
    return from_owner(
        h, h.propose("momentum.add_reminder", args, None, "Remind you: Water the plants, 2026-12-28 18:00")
    )


def yes_card(h, rec):
    """The open yes-or-no question about `rec`, whatever its read-back rules (those have their own tests)."""
    from personal_assistant.agent.policy import VoiceClass

    spec = h.rt.store.registry.get(rec.tool)
    offer = h.mgr._issue(rec, spec, VoiceClass.A, h.mgr.config(), 1, True)
    h.mgr.note_spoken("The question.")
    h.utt += 1
    h.mgr.sent(offer.challenge_id, h.utt)
    h.mgr.acked(h.utt, 1)
    h.clock.advance(1.5)


@pytest.mark.parametrize("said", ["Yes, do it.", "yes do it", "Jarvis, yes, do it.", "Yes, do it, Jarvis."])
async def test_yes_do_it_approves_a_reminder(tmp_path, monkeypatch, said):
    # the reminder's fixed date must still be ahead for the tool's "already passed" check
    monkeypatch.setattr(access, "_now", lambda: datetime(2026, 12, 22, 9, 0, tzinfo=user_tz()))
    h = yes_mode(tmp_path)
    rec = reminder(h)
    yes_card(h, rec)
    r = await h.say(said)
    assert r.result == "approved" and h.status(rec) == "succeeded" and len(h.added) == 1


@pytest.mark.parametrize(
    "said",
    ["Yes, do it?", "yes do it later", "do it", "yes, don't do it", "yes do it for the other one", "did you do it",
     "he said yes do it"],
)  # fmt: skip
async def test_other_words_do_not(tmp_path, said):
    h = yes_mode(tmp_path)
    rec = reminder(h)
    yes_card(h, rec)
    await h.say(said)
    assert h.status(rec) == "proposed"


async def test_a_deletion_needs_a_plain_yes(tmp_path):
    h = yes_mode(tmp_path)
    use_drops(h)
    rec, offer = await h.challenge(drop(h, 2))
    assert offer.voice
    r = await h.say("Yes, do it.")
    assert r.result == "mismatch" and "just yes" in r.say and h.gone == [] and h.status(rec) == "proposed"
    assert (await h.say("yes")).result == "approved" and h.gone == [1, 2]


async def test_what_cannot_be_undone_needs_plain_yeses(tmp_path):
    h = yes_mode(tmp_path)
    rec, _ = await h.challenge(h.propose(preview="Mark 'Pay rent' done"))
    assert (await h.say("Yes, do it.")).result == "mismatch" and h.mom.done == []
    r = await h.say("yes")
    assert r.result == "second"
    await play(h, r.say)
    assert (await h.say("yes, do it")).result == "mismatch" and h.mom.done == []
    assert h.status(rec) == "proposed"


async def test_a_code_is_never_replaced(tmp_path):
    h = Harness(tmp_path)
    rec, _ = await h.challenge()
    assert h.mgr.active.code is not None
    await h.say("Yes, do it.")
    assert h.status(rec) == "proposed" and h.mom.done == []


def test_only_undoable_task_and_reminder_tools_are_listed():
    reg = build_registry()
    listed = {n for n in reg.names() if takes_do_it(reg.get(n).spec)}
    assert listed == DO_IT_TOOLS
    bad = (
        "drop",
        "delete",
        "forget",
        "stop",
        "clear",
        "done",
        "complete",
        "console",
        "daybook",
        "vitalis",
        "log",
    )
    assert not [n for n in listed if any(b in n for b in bad)]


@pytest.mark.parametrize(
    ("pending", "ok"),
    [
        ("add a task to call the plumber", True),
        ("remind me to call the plumber tomorrow at 6 pm", True),
        ("delete all my tasks", False),
        ("delete the reminder call the plumber", False),
        ("forget what I said about Ravi", False),
        ("mark pay rent done", False),
        ("stop focus shield", False),
    ],
)
def test_did_you_say(pending, ok):
    assert rb.is_do_it("Yes, do it.") and not rb.is_do_it("yes, do it?") and not rb.is_yes("Yes, do it.")
    assert rb.takes_do_it(pending) is ok
