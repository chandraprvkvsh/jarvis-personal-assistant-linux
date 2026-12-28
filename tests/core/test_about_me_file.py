# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""What the user tells Jarvis about themselves: the about-me file, the list, and guest mode. All text here is made up."""

from __future__ import annotations

import pytest
from tests.advice.advice_helpers import make_adv_rt, reply, say

from personal_assistant.agent import about_me
from personal_assistant.announce.store import load_settings, save_settings
from personal_assistant.contracts.tools import RiskTier

pytestmark = pytest.mark.anyio

FILE = """# About me
Fill in what you like. Leave the rest empty.

## Work
I run a small pottery studio called Quillfern.

## How I like answers (short or long)
- Short answers
- Numbers first

## Food
<!-- what you eat -->
_For example: vegetarian_

## Family
- Partner:
- Sister: Tamsin, lives in Oslo

## What do you want from this year?

...

## Health
I take metformin 500 mg every morning

## Login
my password is hunter2-Marble!
"""


@pytest.fixture
def desk(tmp_path, monkeypatch):
    (tmp_path / "Desktop").mkdir()
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path / "Desktop" / about_me.FILE_NAME


def guests(rt, on=True):
    s = load_settings(rt.conn)
    s.privacy_mode = on
    save_settings(rt.conn, s, 1)


async def texts(rt):
    return [m.text for m in await rt.assistant.memory.list_items()]


def test_only_answered_parts_are_read():
    p = about_me.parse(FILE)
    assert "Work: I run a small pottery studio called Quillfern." in p.facts
    assert "How I like answers: Short answers Numbers first" in p.facts
    assert "Family - Sister: Tamsin, lives in Oslo" in p.facts
    joined = " ".join(p.facts)
    assert "Fill in" not in joined and "vegetarian" not in joined and "Partner" not in joined
    assert {"Food", "Family - Partner", "What do you want from this year"} <= set(p.unanswered)


@pytest.mark.parametrize(
    ("text", "facts"),
    [
        ("Name: Wren\nCity:\nWork: ____\n", ["Name: Wren"]),
        ("1. What do you do? I bake\n2. Where do you live?\n", ["What do you do: I bake"]),
        ("## Goals\nWhat matters most?\nAnswer: a calm week\n", ["Goals - What matters most: a calm week"]),
        ("# Me\n## Goals\n(write here)\n- [ ] run\n- [x] swim\n", ["Goals: swim"]),
        ("# About me\n**Name:** Wren\n", ["Name: Wren"]),
    ],
)
def test_other_layouts(text, facts):
    assert about_me.parse(text).facts == facts


def test_a_long_answer_is_split_and_not_cut():
    facts = about_me.parse("## Work\n" + "I make bowls and plates. " * 60).facts
    assert len(facts) > 1 and all(len(f) <= 500 and f.startswith("Work: ") for f in facts)
    assert sum(f.count("bowls") for f in facts) == 60


async def test_load_shows_what_it_saved_and_undo_takes_it_back(tmp_path, desk):
    desk.write_text(FILE)
    rt, model = make_adv_rt(tmp_path)
    said = reply(await say(rt, "load my about-me file"))
    assert "Quillfern" in said and "Tamsin" in said and "Not saved" in said
    assert "hunter2" not in said and "metformin" not in said
    kept = await texts(rt)
    assert len(kept) == 3 and not [t for t in kept if "hunter2" in t or "metformin" in t]
    assert model.calls == 0
    row = rt.conn.execute("SELECT * FROM actions WHERE tool=?", (about_me.TOOL,)).fetchone()
    assert "Quillfern" not in str(tuple(row))
    again = reply(await say(rt, "load my about-me file"))
    assert "Saved 0 facts" in again and len(await texts(rt)) == 3
    rt2, _ = make_adv_rt(tmp_path / "Desktop")
    await say(rt2, "load my about-me file")
    await say(rt2, "undo that")
    assert await texts(rt2) == []


async def test_a_saved_fact_reaches_a_personal_answer(tmp_path, desk):
    desk.write_text(FILE)
    rt, model = make_adv_rt(tmp_path, "Your studio comes first [c1].")
    await say(rt, "load my about-me file")
    await say(rt, "should I spend more time on my pottery studio or on sales?", cid="d")
    assert model.calls and "Quillfern" in model.prompt_text()


async def test_remember_list_and_forget(tmp_path):
    rt, model = make_adv_rt(tmp_path)
    await say(rt, "remember that I prefer trains to planes")
    evs = await say(rt, "what do you know about me?")
    assert "trains to planes" in reply(evs) and model.calls == 0
    assert [e for e in evs if e.type == "turn_done"][-1].private  # never read out with guests there
    spoken = await say(rt, "what do you know about me", source="voice")
    first = next(e.text for e in spoken if e.type == "text_delta")
    assert first == about_me.ON_SCREEN
    evs = await say(rt, "forget that I prefer trains to planes")
    card = [e for e in evs if e.type == "approval_required"]
    assert card and len(await texts(rt)) == 1  # the existing approval first
    rt.assistant.store.mark_approved(card[0].action.id, None)
    await rt.assistant.store.execute(card[0].action.id)
    assert await texts(rt) == []


async def test_guest_mode_blocks_all_of_it(tmp_path, desk):
    desk.write_text(FILE)
    rt, model = make_adv_rt(tmp_path)
    await say(rt, "remember that I prefer trains to planes")
    guests(rt)
    for t in (
        "load my about-me file",
        "what do you know about me",
        "remember that I like jazz",
        "forget that I prefer trains to planes",
    ):
        evs = await say(rt, t)
        assert reply(evs) == about_me.GUEST_REFUSAL and not [
            e for e in evs if e.type == "approval_required"
        ], t
    assert await texts(rt) == ["I prefer trains to planes"] and model.calls == 0
    for name, args in (
        (about_me.TOOL, {}),
        ("memory.remember", {"text": "I like jazz"}),
        ("memory.forget", {"memory_id": 1}),
    ):
        tool = rt.assistant.registry.get(name)  # whatever path calls the tool, an approved card included
        ctx = type("Ctx", (), {"env": rt.assistant.store.env})()
        assert (
            await tool.run(tool.spec.args_model.model_validate(args), ctx)
        ).summary == about_me.GUEST_REFUSAL
    assert await texts(rt) == ["I prefer trains to planes"]
    guests(rt, False)
    assert "Saved 3" in reply(await say(rt, "load my about-me file"))


def test_unreadable_guest_setting_counts_as_guests():
    assert about_me.guests_present(None)


async def test_a_tainted_turn_waits_for_a_card_and_no_model_is_offered_the_tool(tmp_path, desk):
    desk.write_text(FILE)
    rt, _ = make_adv_rt(tmp_path)
    evs = [
        e async for e in rt.assistant.run_turn("c", "load my about-me file", source="voice", tts_recent=True)
    ]
    assert [e for e in evs if e.type == "approval_required"] and await texts(rt) == []
    spec = rt.assistant.registry.get(about_me.TOOL).spec
    assert spec.model_callable is False and spec.tier == RiskTier.LOW


async def test_without_general_consent_the_facts_stay_out_of_the_prompt(tmp_path, desk):
    desk.write_text(FILE)
    rt, model = make_adv_rt(tmp_path, "Start with sales [c1].", setup=("startup",))
    await say(rt, "load my about-me file")
    await say(rt, "should I spend more time on my pottery studio or on sales?", cid="d")
    assert "Quillfern" not in model.prompt_text()


async def test_no_file_and_a_link_are_said_plainly(tmp_path, desk):
    rt, _ = make_adv_rt(tmp_path)
    assert "found no" in reply(await say(rt, "load my about-me file"))
    (tmp_path / "x.md").write_text(FILE)
    desk.symlink_to(tmp_path / "x.md")
    assert "could not open" in reply(await say(rt, "load my about-me file"))
    assert await texts(rt) == []
