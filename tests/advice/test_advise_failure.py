"""An exception inside the advice path keeps its calm reply, and leaves a log line and an audit row (class name only)."""

import json
import logging

import pytest

from personal_assistant.agent import advise

from .advice_helpers import kinds, make_adv_rt, say

pytestmark = pytest.mark.anyio


async def test_failed_advice_is_logged_and_audited_without_its_message(tmp_path, monkeypatch, caplog):
    async def boom(*a, **k):
        raise KeyError("CANARY_PRIVATE")

    monkeypatch.setattr(advise, "advise", boom)
    rt, _ = make_adv_rt(tmp_path, "unused")
    with caplog.at_level(logging.WARNING):
        evs = await say(rt, "should I plan deep work for tomorrow morning?")
    assert [e.code for e in evs if e.type == "error"] == ["advice_failed"] and kinds(evs)[-1] == "turn_done"
    row = rt.conn.execute("SELECT outcome, detail_json FROM audit_log WHERE event='advise'").fetchone()
    assert row["outcome"] == "error" and json.loads(row["detail_json"]) == {"reason": "KeyError"}
    assert "advice failed: KeyError at test_advise_failure.py:" in caplog.text
    assert "CANARY_PRIVATE" not in caplog.text
