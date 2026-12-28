"""An approved "move X to Thursday" changes the task's due date in the Planner.

Before, `momentum.set_task_date` only sent a capture sentence that became a Planner PROPOSAL, so after the user's yes the
due date was still unchanged. Now the Planner's direct `/tasks/{id}/due` route writes it (see
planner/tests/web/test_web_task_due.py); an older Planner without the route (404) still gets the capture sentence.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta

import httpx
import pytest

from personal_assistant.config import user_tz

from .test_momentum_reminder_d2 import Planner, run
from .test_momentum_reminder_d2 import home as home  # noqa: F401 - the autouse HOME fixture
from .test_momentum_reminder_d2 import make as _make

pytestmark = pytest.mark.anyio


class DuePlanner(Planner):
    def __init__(self, db, *, due_route: bool = True, **kw) -> None:
        super().__init__(db, **kw)
        self.due_route = due_route

    def __call__(self, req: httpx.Request) -> httpx.Response:
        if req.method == "POST" and req.url.path.endswith("/due") and self.due_route:
            from urllib.parse import parse_qs

            form = {k: v[0] for k, v in parse_qs(req.content.decode()).items()}
            self.posts.append((req.url.path, form))
            tid = int(req.url.path.split("/")[2])
            c = sqlite3.connect(self.db, isolation_level=None)
            c.execute("UPDATE tasks SET due_date=? WHERE id=?", (form["due_date"], tid))
            return httpx.Response(303, headers={"location": "/", "x-task-due": form["due_date"]})
        return super().__call__(req)


def make(home, **kw):
    a, _app, db = _make(home)
    app = DuePlanner(db, **kw)
    from personal_assistant.adapters.base import SourceCfg
    from personal_assistant.adapters.momentum import MomentumAdapter

    from .test_momentum_reminder_d2 import URL

    a = MomentumAdapter(SourceCfg("momentum", URL, db), transport=httpx.MockTransport(app))
    c = sqlite3.connect(db, isolation_level=None)
    tid = c.execute("SELECT id FROM tasks WHERE status='active' ORDER BY id LIMIT 1").fetchone()
    if tid is None:
        tid = (
            c.execute(
                "INSERT INTO tasks(title,next_action,created_utc,updated_utc) VALUES('Pricing page review','open it',0,0)"
            ).lastrowid,
        )
    return a, app, db, int(tid[0])


def day(n: int) -> str:
    return (datetime.now(user_tz()) + timedelta(days=n)).date().isoformat()


async def test_approved_move_sets_the_due_date_directly(home):
    a, app, db, tid = make(home)
    r = await run("momentum.set_task_date", a, task_id=tid, due_date=day(2))
    assert r.ok, r.summary
    assert app.posts[0][0] == f"/tasks/{tid}/due"
    assert sqlite3.connect(db).execute("SELECT due_date FROM tasks WHERE id=?", (tid,)).fetchone()[0] == day(
        2
    )
    assert "proposal" not in r.summary.lower() and day(2) in r.summary


async def test_older_planner_falls_back_to_a_capture_proposal(home):
    a, app, _db, tid = make(home, due_route=False)
    r = await run("momentum.set_task_date", a, task_id=tid, due_date=day(2))
    assert r.ok and [p[0] for p in app.posts] == [f"/tasks/{tid}/due", "/capture"]
    assert "proposal" in r.summary.lower()
