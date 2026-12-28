# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""A reminder Jarvis itself fired can be snoozed and marked done, even when the Planner's reminder clock never
picked it up.

The acceptance run (day 2, d2.10 - d2.13): no reminder clock ran, so the announcer spoke "take a water break" straight
from the `reminders` table (announcement key `momentum.reminder:r3:<due>`, no `reminder_instances` row). "snooze it for
ten minutes" was answered "... has not been picked up by the Planner's reminder service yet, so it cannot be snoozed",
nothing was snoozed, it never fired again, and "done, I drank the water" was taken as a water log.

Now the snooze and done tools accept the reminder itself (`reminder_id`): the Planner creates the occurrence exactly as
its clock would (`POST /reminders/{id}/pickup`) and the usual instance routes move or end it. Same tools, same tiers.
"""

from __future__ import annotations

import sqlite3
import time
from typing import Any
from urllib.parse import parse_qs
from uuid import uuid4

import httpx
import pytest
from pydantic import ValidationError

from personal_assistant.adapters.base import SourceCfg
from personal_assistant.adapters.momentum import MomentumAdapter
from personal_assistant.agent import router
from personal_assistant.config import user_tz
from personal_assistant.tools.base import Ctx, ToolEnv
from personal_assistant.tools.definitions import build_registry

from .test_adapters import build_db

pytestmark = pytest.mark.anyio
REG = build_registry()
URL = "http://127.0.0.1:8765"


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


class Planner:
    """The Planner's form handlers as the real app answers them (planner/tests/web/test_web_reminder_pickup.py)."""

    def __init__(self, db, *, pickup_route: bool = True) -> None:
        self.db, self.pickup_route = db, pickup_route
        self.posts: list[str] = []

    def __call__(self, req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, headers={"set-cookie": "momentum_csrf=t; HttpOnly"})
        form = {k: v[0] for k, v in parse_qs(req.content.decode()).items()}
        path = req.url.path
        self.posts.append(path)
        c = sqlite3.connect(self.db, isolation_level=None)
        parts = path.strip("/").split("/")
        if len(parts) == 3 and parts[0] == "reminders" and parts[2] == "pickup" and self.pickup_route:
            rem = c.execute(
                "SELECT id, fire_local FROM reminders WHERE id=? AND active=1", (parts[1],)
            ).fetchone()
            if rem is None:
                return httpx.Response(303, headers={"location": "/reminders?flash=no"})
            c.execute(
                "INSERT OR IGNORE INTO reminder_instances(reminder_id,occurrence_key,due_local,tz,due_utc) "
                "VALUES(?,?,?,?,?)",
                (rem[0], "once", rem[1], "UTC", int(time.time()) - 60),
            )
            row = c.execute(
                "SELECT id FROM reminder_instances WHERE reminder_id=? AND status IN('pending','claimed','delivered',"
                "'snoozed')",
                (rem[0],),
            ).fetchone()
            if row is None:
                return httpx.Response(303, headers={"location": "/reminders?flash=handled"})
            return httpx.Response(
                303, headers={"location": "/reminders", "x-reminder-instance-id": str(row[0])}
            )
        if len(parts) == 3 and parts[0] == "instances" and parts[2] == "snooze":
            add = {"10m": 600, "1h": 3600}.get(form.get("option", ""), 600)
            c.execute(
                "UPDATE reminder_instances SET status='pending', due_utc=?, snooze_count=snooze_count+1 WHERE id=?",
                (int(time.time()) + add, parts[1]),
            )
            return httpx.Response(303, headers={"location": "/"})
        if len(parts) == 3 and parts[0] == "instances" and parts[2] == "ack":
            c.execute("UPDATE reminder_instances SET status='acknowledged' WHERE id=?", (parts[1],))
            return httpx.Response(303, headers={"location": "/"})
        return httpx.Response(404)


def make(home, **kw):
    db = home / "momentum.db"
    conn = build_db("momentum", db)
    conn.execute(
        "INSERT INTO reminders(id,title,fire_local,tz,class,active,created_utc) VALUES(3,'take a water break',?,?,?,1,?)",
        (
            time.strftime("%Y-%m-%dT%H:%M", time.localtime(time.time() - 60)),
            "UTC",
            "explicit",
            int(time.time()) - 900,
        ),
    )
    conn.close()
    app = Planner(db, **kw)
    a = MomentumAdapter(SourceCfg("momentum", URL, db), tz=str(user_tz()), transport=httpx.MockTransport(app))
    return a, app, db


def _instances(db) -> list[tuple[Any, ...]]:
    return (
        sqlite3.connect(db)
        .execute("SELECT reminder_id, status, snooze_count FROM reminder_instances")
        .fetchall()
    )


async def run(name, a, **args):
    tool = REG.get(name)
    ctx = Ctx(turn_id=uuid4(), idempotency_key="k", tainted=False, env=ToolEnv(momentum=a))
    return await tool.run(tool.spec.args_model(**args), ctx)


# ---- the tools and the adapter
async def test_snooze_by_reminder_id_picks_it_up_in_the_planner_and_really_moves_it(home):
    a, app, db = make(home)
    r = await run("momentum.snooze_reminder", a, reminder_id=3, option="10m")
    assert r.ok and r.summary == "Snoozed the reminder.", r.summary
    assert app.posts == ["/reminders/3/pickup", "/instances/1/snooze"]
    assert _instances(db) == [(3, "pending", 1)]
    due = sqlite3.connect(db).execute("SELECT due_utc FROM reminder_instances").fetchone()[0]
    assert 540 <= due - time.time() <= 660  # ten minutes from now: it will fire once more


async def test_done_by_reminder_id_picks_it_up_and_acknowledges_it(home):
    a, app, db = make(home)
    r = await run("momentum.ack_reminder", a, reminder_id=3)
    assert r.ok and r.summary == "Acknowledged the reminder.", r.summary
    assert app.posts == ["/reminders/3/pickup", "/instances/1/ack"]
    assert _instances(db) == [(3, "acknowledged", 0)]
    # handled: the read path no longer lists it, so it can never fire again
    assert [x["title"] for x in await a.reminders()] == []


async def test_an_instance_id_still_goes_straight_to_the_instance_route(home):
    a, app, db = make(home)
    iid = (await a.pick_up(3))["instance_id"]
    app.posts.clear()
    r = await run("momentum.snooze_reminder", a, instance_id=iid, option="1h")
    assert r.ok and app.posts == [f"/instances/{iid}/snooze"]


async def test_an_older_planner_without_the_pickup_route_gives_an_honest_failure_and_writes_nothing(home):
    a, app, db = make(home, pickup_route=False)
    tool = REG.get("momentum.snooze_reminder")
    ctx = Ctx(turn_id=uuid4(), idempotency_key="k", tainted=False, env=ToolEnv(momentum=a))
    try:
        res = await tool.run(tool.spec.args_model(reminder_id=3, option="10m"), ctx)
        said = res.summary if not res.ok else ""
    except Exception as exc:  # the dispatcher turns a SourceUnavailable into a failed result
        said = str(exc)
    assert "reminder clock" in said, said
    assert app.posts == ["/reminders/3/pickup"] and _instances(db) == []


@pytest.mark.parametrize("tool", ["momentum.snooze_reminder", "momentum.ack_reminder"])
def test_the_tools_need_exactly_one_of_instance_id_and_reminder_id(tool):
    model = REG.get(tool).spec.args_model
    with pytest.raises(ValidationError):
        model()
    with pytest.raises(ValidationError):
        model(instance_id=1, reminder_id=3)
    assert model(instance_id=1).instance_id == 1 and model(reminder_id=3).reminder_id == 3
    # stored / shown arguments keep the old shape: no null twin beside the reference that was given
    assert (
        "reminder_id" not in model(instance_id=1).model_dump()
        and model(instance_id=1).model_dump()["instance_id"] == 1
    )
    assert "instance_id" not in model(reminder_id=3).model_dump_json()


def test_the_tiers_did_not_change():
    from personal_assistant.agent.policy import VOICE_CLASS, VoiceClass
    from personal_assistant.contracts.tools import RiskTier

    snooze, ack = REG.get("momentum.snooze_reminder").spec, REG.get("momentum.ack_reminder").spec
    assert snooze.tier == RiskTier.LOW and ack.tier == RiskTier.LOW
    assert (
        VOICE_CLASS["momentum.snooze_reminder"] == VoiceClass.B and "momentum.ack_reminder" not in VOICE_CLASS
    )


# ---- the router
def _unpicked(now: float) -> list[dict[str, object]]:
    return [
        {"id": None, "reminder_id": 3, "title": "take a water break", "due_utc": int(now - 30), "status": "not_delivered"},
        {"id": 9, "reminder_id": 4, "title": "pay rent", "due_utc": int(now + 3600), "status": "pending"},
    ]  # fmt: skip


class Env:
    def __init__(self, rows, announced=None):
        class Mom:
            async def reminders(self_inner):
                return [dict(r) for r in rows]

        self.momentum = Mom()
        if announced is not None:
            self.announced_reminders = lambda: list(announced)


@pytest.mark.parametrize(
    "text", ["snooze it for ten minutes", "snooze that for 10 minutes", "snooze the reminder 10m"]
)
async def test_snooze_it_resolves_an_unpicked_fired_reminder_by_its_reminder_id(text):
    res = await router.resolve(router.route(text), Env(_unpicked(time.time())))
    assert isinstance(res, router.Match), res
    assert res.tool == "momentum.snooze_reminder" and res.args == {"option": "10m", "reminder_id": 3}
    assert res.extra["title"] == "take a water break"


async def test_done_with_that_reminder_resolves_an_unpicked_fired_reminder_by_its_reminder_id():
    res = await router.resolve(router.route("done with that reminder"), Env(_unpicked(time.time())))
    assert (
        isinstance(res, router.Match)
        and res.tool == "momentum.ack_reminder"
        and res.args == {"reminder_id": 3}
    )


async def test_a_named_snooze_of_an_unpicked_reminder_works_too():
    res = await router.resolve(router.route("snooze the water break for 1 hour"), Env(_unpicked(time.time())))
    assert isinstance(res, router.Match) and res.args == {"option": "1h", "reminder_id": 3}


async def test_that_reminder_is_the_one_jarvis_just_announced_even_when_the_wall_clock_says_it_is_not_due():
    """The announcer's clock is the one that fired it (in the acceptance sandbox it runs ahead of the wall clock; on a
    real machine a reminder is often said late, after a meeting or quiet hours). What Jarvis said is what "it" means."""
    now = time.time()
    rows = [
        {"id": 9, "reminder_id": 4, "title": "pay rent", "due_utc": int(now + 60), "status": "pending"},
        {
            "id": 12,
            "reminder_id": 3,
            "title": "take a water break",
            "due_utc": int(now + 500),
            "status": "pending",
        },
    ]
    said = [{"instance_id": 12, "reminder_id": 3, "due_utc": int(now + 500)}]
    res = await router.resolve(router.route("snooze it for ten minutes"), Env(rows, said))
    assert isinstance(res, router.Match) and res.args == {"option": "10m", "instance_id": 12}
    res = await router.resolve(router.route("dismiss that reminder"), Env(rows, said))
    assert isinstance(res, router.Match) and res.args == {"instance_id": 12}
    # an announcement whose reminder has since moved (snoozed again) or gone is not "that reminder" any more
    stale = [{"instance_id": 12, "reminder_id": 3, "due_utc": int(now - 900)}]
    res = await router.resolve(router.route("dismiss that reminder"), Env(rows, stale))
    assert isinstance(res, router.Reply) and "No reminder has fired" in res.text


# ---- "done, I drank the water" right after "take a water break"
@pytest.mark.parametrize(
    "text", ["done, I drank the water", "Done. I drank the water.", "done I had my water break"]
)
async def test_done_plus_what_the_fired_reminder_was_about_acknowledges_it(text):
    m = router.route(text)
    assert isinstance(m, router.Match) and m.tool == "momentum.ack_reminder" and m.extra.get("soft"), m
    res = await router.resolve(m, Env(_unpicked(time.time())))
    assert isinstance(res, router.Match) and res.args == {"reminder_id": 3}, res
    assert res.extra["title"] == "take a water break"


async def test_done_plus_something_else_is_left_to_the_other_paths():
    now = time.time()
    m = router.route("done, I drank the water")
    bank = [
        {"id": 2, "reminder_id": 2, "title": "call the bank", "due_utc": int(now - 60), "status": "delivered"}
    ]
    assert await router.resolve(m, Env(bank)) is None  # a reminder fired, but this is not about it
    assert await router.resolve(m, Env([])) is None  # nothing fired: a water log, as before
    upcoming = [
        {
            "id": 5,
            "reminder_id": 5,
            "title": "water the plants",
            "due_utc": int(now + 3600),
            "status": "pending",
        }
    ]
    assert await router.resolve(m, Env(upcoming)) is None  # not fired yet


@pytest.mark.parametrize(
    "text",
    [
        "done with the invoice task",
        "done",
        "done with that reminder",
        "i drank 500 ml of water",
        "done for today",
    ],
)
def test_the_new_rule_does_not_take_other_sentences(text):
    m = router.route(text)
    assert not (isinstance(m, router.Match) and m.extra.get("soft") and m.kind == "reminder_done"), m
