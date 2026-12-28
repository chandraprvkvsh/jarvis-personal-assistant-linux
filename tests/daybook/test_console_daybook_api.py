# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""/api/v1/console/daybook: session, Origin and CSRF, input checks, kill switch, what an undo reports and records. The
life logger is a fake here; the last tests use the real one (its own temp data folder) when its checkout is present."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from tests.daybook.helpers import FG, Vit, daybook_adapter, make_rt, needs_daybook, uid

from personal_assistant.adapters.base import SourceCfg, SourceUnavailable
from personal_assistant.adapters.daybook import ENTRIES_MAX, DaybookAdapter
from personal_assistant.agent.daybook.projections import drain
from personal_assistant.app import create_app
from personal_assistant.contracts.fakes import fake_services
from personal_assistant.data.db import connect, migrate
from personal_assistant.security import auth

pytestmark = pytest.mark.enable_socket
ORIGIN = "http://127.0.0.1:8780"
GOOD = {"Origin": ORIGIN, "X-CSRF-Token": "csrfval"}
URL = "/api/v1/console/daybook"
RUN = {
    "id": "e1",
    "batch_id": "b1",
    "type": "exercise.run",
    "date": "2026-12-16",
    "qty": 5,
    "unit": "km",
    "status": "live",
}


class LL:
    """The adapter's calls the endpoints use; `fail` is raised by every one of them."""

    def __init__(self, projections=(), status="committed"):
        self.projections, self.status, self.fail, self.undos = list(projections), status, None, []

    def _check(self):
        if self.fail:
            raise self.fail

    async def entries_page(self, a, b, types=None):
        self._check()
        return [RUN, {"type": "nonsense"}], False

    async def heatmap(self, rows, weeks):
        self._check()
        return {"rows": rows, "weeks": weeks}

    async def get_batch(self, bid):
        self._check()
        state = "deleted" if self.undos else "live"
        return {
            "id": bid,
            "status": self.status,
            "entries": [{**RUN, "status": state}],
            "projections": self.projections,
        }

    async def undo(self, bid, key):
        self.undos.append((bid, key))
        return {"status": "undone", "entries": [], "projections": []}

    async def outbox(self, state="pending", target=None, limit=50):
        return []


@pytest.fixture
def site(tmp_path, monkeypatch):
    monkeypatch.setenv("PA_PORT", "8780")
    app = create_app(fake_services(), auth=True)
    conn = connect(tmp_path / "audit.db")
    migrate(conn)
    ll = LL()
    app.state.runtime = SimpleNamespace(assistant=SimpleNamespace(env=SimpleNamespace(daybook=ll)), conn=conn)
    c = TestClient(app, base_url=ORIGIN)
    c.ll, c.conn, c.app_ = ll, conn, app
    yield c
    c.close()
    conn.close()


def login(c):
    assert c.get(f"/auth?t={auth.create_login_token()}", follow_redirects=False).status_code == 303
    c.cookies.set("pa_csrf", "csrfval")


def undo(c, bid="b1", **kw):
    return c.post(f"{URL}/undo", json={"batch_id": bid, "confirm": True}, headers=GOOD, **kw)


def test_every_route_needs_the_session(site):
    assert site.get(f"{URL}/entries").status_code == 401
    assert site.get(f"{URL}/heatmap").status_code == 401
    assert undo(site).status_code == 401 and not site.ll.undos


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Origin": ORIGIN},
        {"Origin": ORIGIN, "X-CSRF-Token": "nope"},
        {**GOOD, "Origin": "http://evil.example"},
    ],
)
def test_undo_needs_origin_and_csrf(site, headers):
    login(site)
    r = site.post(f"{URL}/undo", json={"batch_id": "b1", "confirm": True}, headers=headers)
    assert r.status_code == 403 and not site.ll.undos


@pytest.mark.parametrize(
    "path",
    [
        "entries?from=yesterday", "entries?from=2026-13-01", "entries?from=2026-12-16&to=2026-12-15",
        "entries?from=2024-01-01&to=2026-01-01", "heatmap?weeks=0", "heatmap?weeks=54", "heatmap?types=../x",
        "heatmap?types=" + ",".join(["mood"] * 11),
    ],
)  # fmt: skip
def test_bad_queries_are_422(site, path):
    login(site)
    assert site.get(f"{URL}/{path}").status_code == 422


def test_entries_and_heatmap(site):
    login(site)
    body = site.get(f"{URL}/entries").json()
    assert [(e["id"], e["batch_id"]) for e in body["entries"]] == [("e1", "b1")] and body[
        "truncated"
    ] is False
    assert "5 km" in body["entries"][0]["words"]
    ten = ["mood"] * 10
    assert site.get(f"{URL}/heatmap?weeks=2&types={','.join(ten)}").json() == {"rows": ten, "weeks": 2}


@pytest.mark.parametrize(
    "raw",
    [
        b"[]",
        b"{",
        b"{}",
        b'{"batch_id": "b1"}',
        b'{"batch_id": "b1", "confirm": 1}',
        b'{"batch_id": "../x", "confirm": true}',
    ],
)
def test_bad_undo_bodies_are_422(site, raw):
    login(site)
    assert site.post(f"{URL}/undo", content=raw, headers=GOOD).status_code == 422 and not site.ll.undos


def test_oversized_undo_body_is_413(site):
    login(site)
    assert site.post(f"{URL}/undo", content=b" " * 5000, headers=GOOD).status_code == 413


def test_kill_switch_refuses_undo(site):
    login(site)
    assert site.post("/api/v1/kill", json={"on": True}, headers=GOOD).status_code == 200
    assert undo(site).status_code == 423 and not site.ll.undos


def test_undo_fails_closed_when_settings_cannot_be_read(site, monkeypatch):
    login(site)

    async def broken():
        raise OSError("disk")

    monkeypatch.setattr(site.app_.state.services.settings, "get", broken)
    assert undo(site).status_code == 503 and not site.ll.undos


def test_no_life_logger_is_404(site):
    login(site)
    site.app_.state.runtime.assistant.env.daybook = None
    assert site.get(f"{URL}/entries").status_code == 404 and undo(site).status_code == 404


def test_failures_are_503_and_logged_without_content(site, caplog):
    login(site)
    with caplog.at_level(logging.WARNING, logger="personal_assistant.console.daybook_api"):
        site.ll.fail = SourceUnavailable("the app is not reachable")
        assert site.get(f"{URL}/entries").status_code == 503
        assert "entries failed: the app is not reachable" in caplog.text
        site.ll.fail = ValueError("ran 5 km")
        assert site.get(f"{URL}/heatmap").status_code == 503 and undo(site).status_code == 503
    assert "heatmap failed: ValueError" in caplog.text and "undo failed: ValueError" in caplog.text
    assert "ran 5 km" not in caplog.text


def test_undo_names_each_copy_and_is_audited(site):
    login(site)
    site.ll.projections = [
        {"entry_id": "e1", "target": "focus_shield", "state": "undone"},
        {"entry_id": "e1", "target": "vitalis", "state": "stale_at_target"},
        {"entry_id": "e1", "target": "planner_balance", "state": "undo_pending"},
        {"entry_id": "e1", "target": "business_hub", "state": "skipped"},
        {"entry_id": "e1", "target": "<b>", "state": "undone"},
    ]
    copies = [
        {"app": "focus_shield", "state": "undone"},
        {"app": "vitalis", "state": "left"},
        {"app": "planner_balance", "state": "waiting"},
    ]
    r = undo(site)
    assert r.status_code == 200
    assert r.json() == {
        "undone": 1,
        "copies_undone": 1,
        "copies_left": 1,
        "copies_waiting": 1,
        "copies": copies,
    }
    assert site.ll.undos == [("b1", "console-undo-b1")]
    row = site.conn.execute("SELECT actor, detail_json FROM audit_log WHERE event='daybook.undo'").fetchone()
    detail = json.loads(row["detail_json"])
    assert row["actor"] == "user"
    assert detail == {"batch_id": "b1", "undone": 1, "copies_left": 1, "left_in": "vitalis"}


def test_already_undone_is_said_not_called_unreachable(site):
    login(site)
    site.ll.status = "undone"
    r = undo(site)
    assert r.status_code == 409 and r.json()["error"] == "that was already undone" and not site.ll.undos


@pytest.mark.anyio
async def test_a_cut_list_keeps_the_newest_and_says_so(tmp_path):
    token = tmp_path / "token"
    token.write_text("t")
    token.chmod(0o600)
    rows = [{**RUN, "id": f"e{i}"} for i in range(ENTRIES_MAX + 1)]
    cfg = SourceCfg.default("daybook")
    cfg.write_token_file = token
    ll = DaybookAdapter(
        cfg, transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"entries": rows}))
    )
    got, cut = await ll.entries_page("2026-12-16", "2026-12-16")
    assert cut and len(got) == ENTRIES_MAX and got[-1]["id"] == f"e{ENTRIES_MAX}"
    rows.pop()
    assert (await ll.entries_page("2026-12-16", "2026-12-16"))[1] is False


# ---- the real daybook


class VitRows(Vit):
    """Vitalis with editable activity rows."""

    def __init__(self):
        super().__init__()
        self.minutes = {}

    async def set_activity_minutes(self, ref, minutes):
        self.minutes[ref] = minutes


async def _logged(ll, text):
    now = "2026-12-16T12:00:00+05:30"
    got = await ll.extract(text, now, "Asia/Kolkata", "typed")
    b = await ll.create_batch(
        got["drafts"], now=now, tz="Asia/Kolkata", utterance=None, channel="typed", key=uid()
    )
    await ll.commit(b["id"], "click", uid())
    return b["id"]


@needs_daybook
@pytest.mark.anyio
async def test_real_undo_then_again(tmp_path, srv):
    from personal_assistant.console.daybook_api import _Refused, _undo

    ll = daybook_adapter(srv)
    rt, *_ = make_rt(tmp_path, srv, fg=FG(), vit=VitRows())
    bid = await _logged(ll, "gym for an hour")
    live = await ll.entries("2026-12-01", "2026-12-31")
    assert [e["batch_id"] for e in live] == [bid]
    await _undo(rt.assistant.env, ll, bid)
    assert await ll.entries("2026-12-01", "2026-12-31") == []
    with pytest.raises(_Refused):
        await _undo(rt.assistant.env, ll, bid)


@needs_daybook
@pytest.mark.anyio
async def test_real_undo_of_a_correction_reuses_the_vitalis_row(tmp_path, srv):
    from personal_assistant.agent.daybook.projections import correct_vitalis_copy, vitalis_copy
    from personal_assistant.console.daybook_api import _undo

    ll, vit = daybook_adapter(srv), VitRows()
    rt, *_ = make_rt(tmp_path, srv, fg=FG(), vit=vit)
    env = rt.assistant.env
    await _logged(ll, "ran for 32 minutes")
    await drain(env)
    assert len(vit.forms) == 1
    old = (await ll.entries("2026-12-01", "2026-12-31"))[0]
    ref = await vitalis_copy(ll, old["id"])
    fix = await ll.supersede(old["id"], {"qty": 40}, "click", uid(), now="2026-12-16T12:05:00+05:30")
    assert await correct_vitalis_copy(env, ref, fix)
    _res, moved = await _undo(env, ll, fix["id"])
    await drain(env)
    assert moved and len(vit.forms) == 1 and vit.minutes[int(ref)] == 32
