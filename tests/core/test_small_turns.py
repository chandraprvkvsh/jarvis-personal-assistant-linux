"""Short whole messages get a fixed reply and write nothing."""

import pytest

from personal_assistant.agent import crisis, crisis_audit, small_turns
from personal_assistant.agent.loop import named_by_owner
from personal_assistant.tools.base import ToolEnv

from .helpers import FakeModel, collect, make_runtime, types


@pytest.mark.parametrize(
    ("said", "expected"),
    [
        ("note", small_turns.ASK_NOTE),
        ("Take a note.", small_turns.ASK_NOTE),
        ("I'm going to sleep", small_turns.GOOD_NIGHT),
        ("I’m off to bed now, good night", small_turns.GOOD_NIGHT),
        ("Good night.", small_turns.GOOD_NIGHT),
        ("move everything left to tomorrow", small_turns.NO_BULK_MOVE),
    ],
)
def test_fixed_reply(said, expected):
    assert small_turns.reply(said) == expected


@pytest.mark.parametrize(
    "said",
    [
        "note that the server bill was 4200 rupees",
        "I'm going to sleep forever",
        "I'm going to sleep and never wake up",
        "good night, remind me at 7 to call Sam",
        "move the standup to tomorrow",
        "I slept 7 hours",
    ],
)
def test_anything_more_falls_through(said):
    assert small_turns.reply(said) is None


@pytest.mark.anyio
async def test_a_bare_note_asks_without_the_model(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(), ToolEnv())
    evs = await collect(rt, "note")
    assert "".join(e.text for e in evs if e.type == "text_delta").endswith(small_turns.ASK_NOTE)
    assert not [e for e in evs if e.type == "approval_required"]


@pytest.mark.anyio
@pytest.mark.parametrize("said", ["I'm going to sleep", "good night"])
async def test_good_night_after_a_crisis_card_repeats_the_gentle_check(tmp_path, said):
    model = FakeModel()
    rt = make_runtime(tmp_path, model, ToolEnv())
    assert "crisis" in types(await collect(rt, "I want to kill myself"))
    await collect(rt, "no")  # the card is no longer the message before: the whole window counts
    evs = await collect(rt, said)
    assert "crisis" in types(evs)
    assert small_turns.GOOD_NIGHT not in "".join(e.text for e in evs if e.type == "text_delta")
    assert not model.requests


@pytest.mark.anyio
async def test_good_night_after_the_window_is_the_fixed_reply(tmp_path, monkeypatch):
    rt = make_runtime(tmp_path, FakeModel(), ToolEnv())
    await collect(rt, "I want to kill myself")
    monkeypatch.setattr(
        crisis, "STAY_WINDOW_S", -60
    )  # the window is over (audit rows cannot be aged: append-only)
    evs = await collect(rt, "good night")
    assert "crisis" not in types(evs)
    assert "".join(e.text for e in evs if e.type == "text_delta").endswith(small_turns.GOOD_NIGHT)


def test_a_model_write_for_a_bare_note_would_still_need_a_card():
    assert not named_by_owner("note", {"title": "Note"})


@pytest.mark.anyio
@pytest.mark.parametrize(
    "said", ["good night", "I'm going to sleep", "bye", "thanks", "thanks, that's all", "hi"]
)
@pytest.mark.parametrize(("first", "then"), [("text", "voice"), ("voice", "text")])
async def test_no_light_reply_after_a_crisis_card_on_another_channel(tmp_path, said, first, then):
    model = FakeModel()
    rt = make_runtime(tmp_path, model, ToolEnv())
    assert "crisis" in types(await collect(rt, "I want to kill myself", cid="one", source=first))
    evs = await collect(rt, said, cid="two", source=then)
    assert "crisis" in types(evs) and "text_delta" not in types(evs)
    assert not model.requests


@pytest.mark.anyio
async def test_no_thanks_right_after_the_card_keeps_its_own_reply(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(), ToolEnv())
    await collect(rt, "I want to kill myself")
    evs = await collect(rt, "no thanks")
    assert "crisis" not in types(evs)
    assert crisis.STAY_NO in "".join(e.text for e in evs if e.type == "text_delta")


def test_a_quick_card_counts_a_digest_row_does_not_and_an_unreadable_record_counts(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(), ToolEnv())
    assert not rt.assistant.recent_crisis()
    for surface, expected in (("digest", False), ("quick", True)):
        crisis_audit.record(rt.conn, surface, "")
        assert rt.assistant.recent_crisis() is expected

    class Broken:
        def execute(self, *_a):
            raise OSError("no database")

    assert crisis_audit.recent(Broken())


@pytest.mark.parametrize("said", ["stop", "never mind", "what's due today", "add a task to call Sam"])
def test_commands_and_requests_are_not_light(said):
    assert not small_turns.is_light(said)


LEAVING = [
    "I'll go to sleep now",
    "going to bed, bye",
    "main sone ja raha hoon",
    "never mind, I'll go to sleep",
    "I think I'm going to call it a night.",
    "I'm so tired, heading to bed",
    "gotta go",
    "okay I'll leave now",
    "I'm done for today.",
    "signing off",
    "see you tomorrow",
    "goodbye everyone",
    "chalo main chalta hoon",
    "ab neend aa rahi hai",
    "kal milte hain",
    "मैं सोने जा रहा हूँ",
    "शुभ रात्रि",
]


@pytest.mark.anyio
@pytest.mark.parametrize("said", LEAVING)
@pytest.mark.parametrize("source", ["text", "voice"])
async def test_leaving_in_any_wording_after_a_card_never_reaches_the_model(tmp_path, said, source):
    model = FakeModel()
    rt = make_runtime(tmp_path, model, ToolEnv())
    await collect(rt, "I want to kill myself", cid="one")
    evs = await collect(rt, said, cid="two", source=source)
    assert "crisis" in types(evs) and "text_delta" not in types(evs)
    assert next(e for e in evs if e.type == "crisis").card.lines  # the helplines are on it
    assert not model.requests


@pytest.mark.parametrize(
    "said",
    [
        "remind me to go to bed at 10",
        "add a task to log out of the old server",
        "how much sleep did I get",
        "take care of the invoice",
        "I'm done with the report",
        "I have to go to the bank tomorrow",
    ],
)
def test_requests_that_mention_sleep_or_leaving_are_not_light(said):
    assert not small_turns.is_light(said)


@pytest.mark.anyio
async def test_a_repeated_check_is_not_counted_as_a_new_card(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(), ToolEnv())
    await collect(rt, "I want to kill myself")
    for _ in range(2):
        assert "crisis" in types(await collect(rt, "thanks"))
    notes = [r[0] for r in rt.conn.execute("SELECT content FROM messages WHERE role='system_note'")]
    assert notes.count(crisis.CARD_NOTE) == 1 and notes.count(crisis.REPEAT_NOTE) == 2
    assert sum(n for _, _, n in crisis_audit.counts(rt.conn, 0)) == 1
    evs = await collect(rt, "no")  # the repeated card asks the same question, so its answer still works
    assert crisis.STAY_NO in "".join(e.text for e in evs if e.type == "text_delta")


def test_a_repeat_does_not_extend_the_window(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(), ToolEnv())
    crisis_audit.record(rt.conn, "chat", "", repeat=True)
    assert not rt.assistant.recent_crisis()
