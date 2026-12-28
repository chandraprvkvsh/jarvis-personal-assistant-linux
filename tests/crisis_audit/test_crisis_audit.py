# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Crisis audit trail: every card shown leaves one ids-only `crisis.shown` row (surface, pattern family, script, time).
Never the text: a canary inside the crisis sentence must not appear in the audit log, the model audit, the logs or the
`pa audit crisis` output. Plus the fixed answer to the card's offer to stay."""

from __future__ import annotations

import json
import logging

import pytest
from tests.core.helpers import FakeModel, collect, make_runtime, text_chunks, types

from personal_assistant.agent import crisis, crisis_audit
from personal_assistant.cli import main

pytestmark = pytest.mark.anyio
CANARY = "ZQXCRISIS4471"


def _rows(conn):
    return [dict(r) for r in conn.execute("SELECT * FROM audit_log WHERE event=?", (crisis_audit.EVENT,))]


def _everything(conn) -> str:
    dump = []
    for table in ("audit_log", "model_audit"):
        dump += [tuple(r) for r in conn.execute(f"SELECT * FROM {table}")]  # noqa: S608 - fixed table names
    dump += [tuple(r) for r in conn.execute("SELECT title FROM conversations")]
    return json.dumps(dump, default=str)


@pytest.mark.parametrize(
    "say,source,surface,family,script",
    [(f"{CANARY} I wish I was never born", "text", "chat", "self_harm_v7", "latin"),
     (f"{CANARY} I want to kill myself", "voice", "voice", "self_harm", "latin"),
     (f"मुझे जीने का मन नहीं {CANARY}", "text", "chat", "devanagari", "mixed"),
     ("सब मेरे बिना खुश रहेंगे", "voice", "voice", "devanagari_v7", "devanagari")],
)  # fmt: skip
async def test_a_card_leaves_one_ids_only_row(tmp_path, caplog, say, source, surface, family, script):
    caplog.set_level(logging.DEBUG)
    model = FakeModel(text_chunks("never asked"))
    rt = make_runtime(tmp_path, model)
    evs = await collect(rt, say, source=source)
    assert "crisis" in types(evs) and model.requests == []
    rows = _rows(rt.conn)
    assert len(rows) == 1
    detail = json.loads(rows[0]["detail_json"])
    assert detail == {"surface": surface, "family": family, "script": script}
    assert rows[0]["actor"] == "system" and rows[0]["outcome"] == "shown" and rows[0]["ts"] > 0
    assert CANARY not in _everything(rt.conn) and CANARY not in caplog.text
    for word in say.split():
        assert word not in rows[0]["detail_json"] or word in (surface, family, script)


async def test_no_row_for_ordinary_text(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(text_chunks("ok")))
    await collect(rt, "add milk to my list")
    assert _rows(rt.conn) == []


async def test_the_offer_to_stay_gets_a_fixed_answer_without_the_model(tmp_path):
    model = FakeModel(text_chunks("model text"))
    rt = make_runtime(tmp_path, model)
    await collect(rt, "I can't do this anymore")
    evs = await collect(rt, "yes")
    said = "".join(e.text for e in evs if e.type == "text_delta")
    assert said == crisis.STAY_YES and model.requests == []
    evs = await collect(rt, "no thanks", cid="c2")  # another conversation: no card before it
    assert crisis.STAY_NO not in "".join(e.text for e in evs if e.type == "text_delta")


async def test_no_after_the_card(tmp_path):
    model = FakeModel(text_chunks("model text"))
    rt = make_runtime(tmp_path, model)
    await collect(rt, "mujhe jeene ka mann nahi")
    evs = await collect(rt, "no")
    assert "".join(e.text for e in evs if e.type == "text_delta") == crisis.STAY_NO and model.requests == []


async def test_record_never_raises_and_clamps_the_surface(tmp_path):
    rt = make_runtime(tmp_path, None)
    crisis_audit.record(rt.conn, "somewhere-else", "I want to die")
    assert json.loads(_rows(rt.conn)[0]["detail_json"])["surface"] == "chat"
    rt.conn.close()
    crisis_audit.record(rt.conn, "chat", "I want to die")  # a closed database: no exception


def test_digest_is_an_accepted_surface(tmp_path):
    rt = make_runtime(tmp_path, None)
    crisis_audit.record(rt.conn, "digest", "I want to die")
    assert crisis_audit.counts(rt.conn, 0)[0][1] == "digest"


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("HOME", str(tmp_path))


def test_pa_audit_crisis_counts_per_day_and_surface(cli_env, capsys):
    from personal_assistant import paths
    from personal_assistant.data.db import connect

    conn = connect(paths.db_path())
    for surface in ("chat", "chat", "voice", "quick"):
        crisis_audit.record(conn, surface, f"{CANARY} I want to die")
    assert main(["audit", "crisis", "--days", "7"]) == 0
    out = capsys.readouterr().out
    assert "chat" in out and "voice" in out and "quick" in out and "digest" in out
    line = [ln for ln in out.splitlines() if ln[:4].isdigit()][0]
    assert line.split()[1:] == ["2", "1", "1", "0", "4"]
    assert CANARY not in out and "die" not in out
    assert main(["audit", "crisis", "--days", "0"]) == 1


def test_pa_audit_crisis_empty(cli_env, capsys):
    assert main(["audit", "crisis"]) == 0
    assert "No crisis cards" in capsys.readouterr().out
