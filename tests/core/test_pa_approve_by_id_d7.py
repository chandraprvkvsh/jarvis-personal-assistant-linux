# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""`pa approve` only approved the action under a live voice challenge, so in another terminal (another
process) it always said "nothing approved: nothing_pending" while the screen showed pending items. Now
`pa approve --list` lists what is waiting (id, tool, preview) and `pa approve <id>` (or a unique id prefix) approves it
over the local API, the same as a click. State is the server's DB, so it works across processes."""

from __future__ import annotations

from uuid import uuid4

import pytest

from personal_assistant import paths
from personal_assistant.app import create_app
from personal_assistant.contracts.tools import RiskTier
from personal_assistant.notify import approve_cli
from personal_assistant.tools.base import ToolEnv

from .helpers import FakeModel, make_runtime, text_chunks

ORIGIN = "http://127.0.0.1:8780"


@pytest.fixture
def server(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setattr(paths, "state_dir", lambda: tmp_path / "state")
    rt = make_runtime(tmp_path, FakeModel(text_chunks("hi")), ToolEnv())
    app = create_app(rt.services, runtime=rt, auth=True)
    c = TestClient(app, base_url=ORIGIN)
    return rt, c._transport


def _propose(rt, preview="Note: buy milk"):
    return rt.store.create(
        uuid4(), "c1", "notes.quick_note", {"text": "buy milk"}, preview, RiskTier.CONFIRM, "proposed"
    )


def test_list_shows_pending_items_from_the_server(server):
    rt, tr = server
    a = _propose(rt)
    out = approve_cli.list_pending(transport=tr)
    assert out["ok"] is True
    assert [(i["id"], i["tool"]) for i in out["items"]] == [(str(a.id), "notes.quick_note")]


def test_approve_by_id_prefix_decides_it(server):
    rt, tr = server
    a = _propose(rt)
    out = approve_cli.decide_by_id(str(a.id)[:8], reject=False, transport=tr)
    assert out["ok"] is True, out
    assert rt.store.get(a.id).status != "proposed"


def test_reject_by_id(server):
    rt, tr = server
    a = _propose(rt)
    assert approve_cli.decide_by_id(str(a.id), reject=True, transport=tr)["ok"] is True
    assert rt.store.get(a.id).status == "rejected"


def test_unknown_or_ambiguous_prefix_approves_nothing(server):
    rt, tr = server
    a, b = _propose(rt), _propose(rt, "Note: two")
    assert approve_cli.decide_by_id("zzzz", reject=False, transport=tr)["ok"] is False
    assert approve_cli.decide_by_id("", reject=False, transport=tr)["ok"] is False
    assert {rt.store.get(a.id).status, rt.store.get(b.id).status} == {"proposed"}


def test_second_approve_of_the_same_id_is_refused(server):
    rt, tr = server
    a = _propose(rt)
    assert approve_cli.decide_by_id(str(a.id), reject=False, transport=tr)["ok"] is True
    assert approve_cli.decide_by_id(str(a.id), reject=False, transport=tr)["ok"] is False
