"""A due reminder must not be lost when more than three things are due in one tick.

Before: lines were spoken in probe order and cut after three ("... And 1 more on screen."), the cut item was still
marked spoken and nothing was put on screen. With three approval cards waiting, a due reminder was never heard."""

from __future__ import annotations

from typing import Any

import pytest

from personal_assistant.announce.models import NOTIFIED, SPOKEN

from .fakes import World, at

pytestmark = pytest.mark.anyio


def _cards(w: World, n: int, created: float) -> None:
    for i in range(n):
        w.rt.conn.execute(
            "INSERT INTO actions(id,turn_id,tool,args_json,preview,tier,status,idempotency_key,created_utc)"
            " VALUES(?,?,?,?,?,?,?,?,?)",
            (f"a{i}", "t", "momentum.add_task", "{}", "p", "confirm", "proposed", f"k{i}", int(created)),
        )
    w.rt.conn.commit()


async def test_due_reminder_is_spoken_first_when_three_approval_cards_wait(tmp_path: Any) -> None:
    w = World(tmp_path, at(10, 0, 30))
    _cards(w, 3, at(10, 0))
    w.remind(1, "Water break", at(10, 0, 20))
    await w.tick()
    assert len(w.said) == 1
    assert "Reminder: Water break" in w.said[0]
    assert w.said[0].count("An approval is waiting") == 1  # the same sentence is not read three times
    assert w.row(f"momentum.reminder:1:{int(at(10, 0, 20))}").state == SPOKEN


async def test_items_cut_from_the_spoken_line_go_on_screen_and_are_not_marked_spoken(tmp_path: Any) -> None:
    w = World(tmp_path, at(10, 0, 30))
    for i in range(1, 6):
        w.remind(i, f"Thing {i}", at(10, 0, i))
    await w.tick()
    assert len(w.said) == 1 and "And 2 more on screen." in w.said[0]
    heard = [i for i in range(1, 6) if f"Thing {i}" in w.said[0]]
    assert len(heard) == 3
    for i in range(1, 6):
        row = w.row(f"momentum.reminder:{i}:{int(at(10, 0, i))}")
        assert row.state == (SPOKEN if i in heard else NOTIFIED), i
    assert len(w.notifier.sent) == 2  # "more on screen" is true: one notification per item that was cut
