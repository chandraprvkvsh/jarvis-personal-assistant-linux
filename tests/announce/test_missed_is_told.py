# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
"""A reminder said twice into an empty room, whose notification then fails, is told when the user is back."""

import pytest

from .fakes import World, at

pytestmark = pytest.mark.anyio
KEY = f"momentum.reminder:5:{int(at(10, 0))}"


async def missed_world(tmp_path):
    w = World(tmp_path, at(10, 0, 30))
    w.notifier.ok = False
    w.remind(5, "Change the water filter", at(10, 0))
    for minute in (0, 16, 32):
        await w.tick(at(10, minute, 30))
    assert len(w.said) == 2
    return w


async def test_it_is_kept_and_told_once_when_the_owner_speaks_again(tmp_path):
    w = await missed_world(tmp_path)
    assert w.row(KEY).state == "queued"  # was "notified", though nobody had been told
    for minute in range(33, 50):
        await w.tick(at(10, minute, 30))
    assert len(w.said) == 2, "not said to an empty room again"
    w.clock.to(at(10, 50))
    w.svc.note_interaction()
    await w.tick(at(10, 51))
    assert len(w.said) == 3
    assert "You missed this at 10:00." in w.said[2] and "Change the water filter" in w.said[2]
    for minute in range(52, 59):
        await w.tick(at(10, minute))
    assert len(w.said) == 3 and w.row(KEY).state == "spoken"


async def test_guests_do_not_hear_its_title(tmp_path):
    w = await missed_world(tmp_path)
    w.svc.update_settings({"privacy_mode": True})
    w.clock.to(at(10, 50))
    w.svc.note_interaction()
    await w.tick(at(10, 51))
    assert "You missed this at 10:00." in w.said[2] and "filter" not in w.said[2]


async def test_without_a_word_from_the_owner_it_joins_the_digest_later(tmp_path):
    w = await missed_world(tmp_path)
    await w.tick(at(11, 40))
    assert "You missed this at 10:00." in w.said[-1]


async def test_a_notification_that_works_ends_it(tmp_path):
    w = World(tmp_path, at(10, 0, 30))
    w.remind(5, "Change the water filter", at(10, 0))
    for minute in (0, 16, 32):
        await w.tick(at(10, minute, 30))
    w.svc.note_interaction()
    await w.tick(at(10, 40))
    assert not any("You missed" in x for x in w.said) and w.row(KEY).state == "notified"
