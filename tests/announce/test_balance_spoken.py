# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
"""Balance in the spoken morning briefing: off by default, private areas behind their own switch, framework respected."""

from __future__ import annotations

import pytest
from tests.core.balance_fakes import FakePlanner, week_json

from personal_assistant.announce import grammar
from personal_assistant.announce.models import SysState

from .fakes import World, at

pytestmark = pytest.mark.anyio
WARN = {
    "text": "Several things are stacking up this week.",
    "signals": ["exercise", "relationship", "deadline"],
}


def world(tmp_path, t=None):
    w = World(tmp_path, at(9, 0) if t is None else t)
    w.planner = FakePlanner(week_json(early_warning=WARN))
    w.rt.env.balance = w.planner.adapter()
    return w


async def ask(w):
    return await w.svc.handle_intent(grammar.parse("briefing", window=False), "c1")


async def test_default_off_nothing_spoken_and_planner_not_contacted(tmp_path):
    w = world(tmp_path)
    reply = await ask(w)
    assert "Balance" not in reply and "deep work" not in reply and w.planner.paths == []


async def test_startup_and_rest_only_with_the_first_switch(tmp_path):
    w = world(tmp_path)
    w.svc.update_settings({"speak_balance": True})
    reply = await ask(w)
    assert "Balance this week: deep work blocks 3 of 4" in reply
    for bad in ("relationship", "exercise", "sleep", "stacking"):
        assert bad not in reply.lower()


async def test_private_switch_alone_does_nothing_and_with_both_private_counts_are_spoken_on_headphones(
    tmp_path,
):
    w = world(tmp_path)
    w.svc.update_settings({"speak_balance_private": True})
    assert "Balance" not in await ask(w)
    w.svc.update_settings({"speak_balance": True})
    reply = await ask(w)
    assert "relationship time 1 of 2" in reply
    assert "stacking" not in reply  # the early-warning sentence is written, never spoken


async def test_private_counts_follow_the_names_rule_speakers_and_privacy_mode_get_the_generic_line(tmp_path):
    w = world(tmp_path)
    w.svc.update_settings({"speak_balance": True, "speak_balance_private": True})
    w.sys.state = SysState(headphones=False)
    w.svc._sys_at = None
    await w.svc._refresh_sys(w.svc.settings(), w.clock())
    speaker = await ask(w)
    assert (
        "relationship" not in speaker.lower() and "exercise" not in speaker.lower() and "deep work" in speaker
    )
    w2 = world(tmp_path / "b") if (tmp_path / "b").mkdir() is None else None
    w2.svc.update_settings({"speak_balance": True, "speak_balance_private": True, "privacy_mode": True})
    assert "relationship" not in (await ask(w2)).lower()


async def test_automatic_briefing_still_obeys_quiet_hours_and_budget(tmp_path):
    w = world(tmp_path, at(23, 30))
    w.svc.update_settings({"speak_balance": True, "speak_balance_private": True})
    w.svc.note_interaction()
    await w.tick()
    assert w.said == [] and w.planner.paths == []  # quiet hours: not spoken, not even fetched
    w2 = world(tmp_path / "c") if (tmp_path / "c").mkdir() is None else None
    w2.svc.update_settings({"speak_balance": True, "budget": {"per_day": 0}})
    w2.svc.note_interaction()
    await w2.tick(at(8, 1))
    assert w2.said == []  # interrupt budget exhausted: Balance does not bypass it


async def test_automatic_briefing_speaks_the_balance_line_inside_the_normal_briefing(tmp_path):
    w = world(tmp_path, at(8, 0))
    w.svc.update_settings({"speak_balance": True})
    w.svc.note_interaction()
    await w.tick(at(8, 1))
    assert (
        len(w.said) == 1
        and w.said[0].startswith("Good morning.")
        and "Balance this week: deep work" in w.said[0]
    )


async def test_a_down_planner_never_blocks_or_names_itself_in_the_briefing(tmp_path):
    w = world(tmp_path)
    w.rt.env.balance = FakePlanner(status=404).adapter()
    w.svc.update_settings({"speak_balance": True})
    reply = await ask(w)
    assert "Balance" not in reply and "Nothing urgent" in reply
