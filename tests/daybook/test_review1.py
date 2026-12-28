# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Adversarial findings 1, 2, 11 and 12 with the real life log."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import date, timedelta

import pytest
from tests.daybook.helpers import Vit, click, make_rt, needs_daybook, proposals, reply, say

from personal_assistant.agent.daybook.projections import drain

pytestmark = [pytest.mark.anyio, pytest.mark.enable_socket, needs_daybook]


# ---- finding 1
@pytest.mark.parametrize(
    "text", ["scratch the last reminder", "scratch the last task, I already called them"]
)
async def test_a_named_thing_that_is_not_the_last_action_is_left_alone(tmp_path, srv, text):
    rt, _, _, _ = make_rt(tmp_path, srv)
    await say(rt, "log 20 minutes of reading")
    await say(rt, "yes")
    before = srv.live()
    out = reply(await say(rt, text))
    assert len(before) == 1 and srv.live() == before, out
    assert "left it alone" in out and "Done" not in out


@pytest.mark.parametrize(
    "text", ["scratch the last one", "scratch the last log", "scratch the last entry", "undo my last entry"]
)
async def test_the_log_itself_can_still_be_scratched(tmp_path, srv, text):
    rt, _, _, _ = make_rt(tmp_path, srv)
    await say(rt, "log 20 minutes of reading")
    await say(rt, "yes")
    assert "undid" in reply(await say(rt, text)) and srv.live() == []


# ---- finding 2
@pytest.mark.parametrize(
    "text",
    [
        "log 30 minutes of reading, nudge me at 6 to stretch",
        "ran 5 km in 30 minutes, ping me at 6 to stretch",
        "log 30 minutes of reading and buzz me in 20 minutes to stretch",
        "log 30 minutes of reading, don't let me forget to stretch at 6",
        "log 30 minutes of reading, remind me at 6 to stretch",
    ],
)
async def test_a_reminder_after_a_log_is_never_dropped(tmp_path, srv, text):
    rt, _model, _, _ = make_rt(tmp_path, srv)
    out = reply(await say(rt, text))
    tools = [p["tool"] for p in proposals(rt)]
    rem = [json.loads(p["args_json"]) for p in proposals(rt) if p["tool"] == "momentum.add_reminder"]
    assert any(t.startswith("daybook.") for t in tools), (tools, out)
    assert (len(rem) == 1 and "stretch" in rem[0]["title"]) or "stretch" in out, (tools, out)
    assert "stretch" in out, out


async def test_a_group_ping_in_a_log_is_not_a_reminder(tmp_path, srv):
    from personal_assistant.agent.daybook import route

    assert route.classify("log 30 minutes of reading, ping me in the group later") == "log"


# ---- finding 11
async def test_a_worthless_mood_check_shows_the_gentle_check_and_no_card(tmp_path, srv):
    rt, _model, _, _ = make_rt(tmp_path, srv)
    rt.assistant.wellbeing_up = lambda: False  # no probe of a real port
    evs = await say(rt, "mood check: numb worthless, 1 out of 5")
    assert "crisis" in [e.type for e in evs] and proposals(rt) == []


# ---- finding 12
class VitFix(Vit):
    def __init__(self):
        super().__init__()
        self.changed = []

    async def set_activity_minutes(self, row_id, minutes):
        self.changed.append((row_id, minutes))


def _older_copies(srv, n: int) -> None:
    """`n` older written Vitalis copies, cloned from the real one."""
    c = sqlite3.connect(srv.data / "daybook.db")
    c.row_factory = sqlite3.Row
    c.execute("PRAGMA foreign_keys=OFF")
    p = dict(c.execute("SELECT * FROM projections WHERE target='vitalis'").fetchone())
    e = dict(c.execute("SELECT * FROM entries WHERE id=?", (p["entry_id"],)).fetchone())
    ent_u = [r["name"] for r in c.execute("PRAGMA table_info(entries)") if "idem" in r["name"]]
    pro_u = [r["name"] for r in c.execute("PRAGMA table_info(projections)") if "idem" in r["name"]]
    for i in range(n):
        eid = f"{i:08d}-0000-7000-8000-000000000000"
        ne = {
            **e,
            "id": eid,
            "date": (date(2025, 1, 1) + timedelta(days=i)).isoformat(),
            **{k: uuid.uuid4().hex for k in ent_u},
        }
        np = {**p, "id": f"{i:08d}-0000-7000-9000-000000000000", "entry_id": eid, "target_ref": str(1000 + i),
              "created_utc": p["created_utc"] - 86400, **{k: str(uuid.uuid4()) for k in pro_u}}  # fmt: skip
        for table, row in (("entries", ne), ("projections", np)):
            c.execute(
                f"INSERT INTO {table}({','.join(row)}) VALUES({','.join('?' * len(row))})", list(row.values())
            )  # noqa: S608
    c.commit()
    c.close()


async def test_a_corrected_run_is_not_counted_twice_after_many_copies(tmp_path, srv):
    vit = VitFix()
    rt, _model, srv, _ = make_rt(tmp_path, srv, vit=vit)
    await say(rt, "log a 5 km run this morning, took 32 minutes")
    await say(rt, "yes")
    assert (await click(rt)).status == "succeeded" and len(vit.forms) == 1
    _older_copies(srv, 200)  # daybook lists at most 200, oldest first
    await say(rt, "correction: the run was 40 minutes, not 32")
    act = await click(rt)
    await drain(rt.assistant.env)
    assert len(vit.forms) == 1, "a second Vitalis row for the same run"
    assert vit.changed or "Vitalis still shows the old minutes" in str(act), act


async def test_a_distance_correction_promises_no_tap_that_does_not_exist(tmp_path, srv):
    vit = VitFix()
    rt, _model, srv, _ = make_rt(tmp_path, srv, vit=vit)
    await say(rt, "log a 5 km run this morning, took 32 minutes")
    await say(rt, "yes")
    await click(rt)
    out = reply(await say(rt, "sorry, it was 6 km not 5 km"))
    assert "6 km" in out and "waits for one tap" not in out and "change it there" in out, out
    await say(rt, "yes")
    assert proposals(rt) == [] and len(vit.forms) == 1
    assert [e["qty"] for e in srv.live()] == [6.0]
