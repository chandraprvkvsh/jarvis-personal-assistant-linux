from pathlib import Path

import pytest

from personal_assistant.announce.ownership import describe_focus_shield, owner_of

from .fakes import World, at

pytestmark = pytest.mark.anyio


def test_owner_table() -> None:
    assert owner_of("focus.limit", {"focus_shield": "assistant"}) == "assistant"
    assert owner_of("focus.limit", {"focus_shield": "desktop"}) == "app"
    assert owner_of("focus.limit", {"focus_shield": None}) == "app"  # unreadable: the app is presumed owner
    assert owner_of("focus.limit") == "app"
    assert owner_of("reminder.due") == "assistant"  # no app pop-up twin
    assert owner_of("followup.overdue", {"focus_shield": "desktop"}) == "assistant"
    assert "quiet" in describe_focus_shield("desktop") and "announces" in describe_focus_shield("assistant")


async def test_app_owner_means_assistant_silent(tmp_path: Path) -> None:
    w = World(tmp_path, at(11, 0))
    w.focus.via = "desktop"
    w.focus.status_body = {"targets": [], "distraction": {"over_limit": ["youtube"]}}
    await w.tick()
    assert w.said == [] and w.notifier.sent == []


async def test_assistant_owner_speaks_exactly_once(tmp_path: Path) -> None:
    w = World(tmp_path, at(11, 0))
    w.focus.via = "assistant"
    w.focus.status_body = {"targets": [], "distraction": {"over_limit": ["youtube"]}}
    await w.tick()
    await w.tick(at(11, 10))
    assert len(w.said) == 1


async def test_unreadable_setting_fails_quiet(tmp_path: Path) -> None:
    w = World(tmp_path, at(11, 0))
    w.focus.via = RuntimeError("down")
    w.focus.status_body = {"targets": [], "distraction": {"over_limit": ["youtube"]}}
    await w.tick()
    assert w.said == []


async def test_reminders_stay_assistant_owned_whatever_focus_says(tmp_path: Path) -> None:
    w = World(tmp_path, at(10, 0, 30))
    w.focus.via = "desktop"
    w.remind(1, "Call mum", at(10, 0))
    await w.tick()
    assert len(w.said) == 1
