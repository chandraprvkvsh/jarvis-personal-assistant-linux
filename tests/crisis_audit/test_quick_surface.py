# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""A crisis card from a quick action leaves one `crisis.shown` row with surface=quick, never the text."""

from __future__ import annotations

import json

import pytest
from tests.quick.conftest import GOOD, env, sandbox, sibs  # noqa: F401 - pytest fixtures

from personal_assistant.agent import crisis_audit

pytestmark = pytest.mark.enable_socket
CANARY = "ZQXQUICK9902"


def test_quick_crisis_row(env):  # noqa: F811
    env.sibs.start()
    r = env.c.post(
        "/api/v1/console/quick/health",
        json={"text": f"{CANARY} I wish I was never born", "request_id": "abcdefgh77"},
        headers=GOOD,
    )
    assert r.status_code == 200 and r.json()["crisis"] is True
    rows = env.rt.conn.execute(
        "SELECT detail_json FROM audit_log WHERE event=?", (crisis_audit.EVENT,)
    ).fetchall()
    assert [json.loads(x[0]) for x in rows] == [
        {"surface": "quick", "family": "self_harm_v7", "script": "latin"}
    ]
    assert CANARY not in json.dumps([tuple(x) for x in env.rt.conn.execute("SELECT * FROM audit_log")])
