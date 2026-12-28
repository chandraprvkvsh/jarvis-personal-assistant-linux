"""Turn-path latency: the per-conversation indexes, the summary check that loads no message, and the crisis card's single
health request. Each must give the same answer as before, only sooner."""

from __future__ import annotations

import httpx
import pytest

from personal_assistant.adapters import health
from personal_assistant.adapters.base import SourceCfg
from personal_assistant.agent.summary import Summarizer
from personal_assistant.data import db

CFG = SourceCfg("wellbeing", "http://127.0.0.1:8767")


def _conv(conn, cid, contents, *, summary=None, upto=None):
    conn.execute(
        "INSERT INTO conversations(id,title,summary,summary_upto,created_utc,updated_utc) VALUES(?,?,?,?,1,1)",
        (cid, "t", summary, upto),
    )
    for i, text in enumerate(contents):
        conn.execute(
            "INSERT INTO messages(conversation_id,role,content,created_utc) VALUES(?,?,?,1)",
            (cid, "assistant" if i % 2 else "user", text),
        )


def _exact(s: Summarizer, cid: str) -> bool:
    prior, older = s._pending(cid)
    return bool(older) and (len(prior) + sum(len(r["content"]) for r in older)) // 4 > s.threshold


def test_an_older_database_gets_the_indexes_and_the_turn_queries_use_them(tmp_path, monkeypatch):
    path = tmp_path / "a.db"
    with monkeypatch.context() as m:
        m.setattr(db, "MIGRATIONS", [x for x in db.MIGRATIONS if x.number <= 17])
        m.setattr(db, "LATEST", 17)
        old = db.connect(path)
        _conv(old, "a", ["one", "two"])
        old.close()
    conn = db.connect(path)
    assert [r[0] for r in conn.execute("SELECT content FROM messages ORDER BY id")] == ["one", "two"]
    for table in ("messages", "actions"):
        plan = conn.execute(f"EXPLAIN QUERY PLAN SELECT * FROM {table} WHERE conversation_id='a'").fetchall()
        assert f"USING INDEX {table}_conv" in plan[0]["detail"]


@pytest.mark.parametrize("unit", ["a", "\u0928", "\U0001f600", "a\x00b"])
@pytest.mark.parametrize("size", [1, 39, 40, 41, 43, 44, 45, 200])
@pytest.mark.parametrize("summary", [None, "\u0928\u092e" * 10])
def test_the_summary_check_answers_as_the_exact_count_does(unit, size, summary):
    conn = db.connect(":memory:")
    _conv(conn, "other", ["x" * 5000] * 6)
    _conv(conn, "c", [unit * size, unit * 3, "r1", "r2"], summary=summary)
    s = Summarizer(conn, None, threshold_tokens=10, keep=2)
    assert s.needed("c") is _exact(s, "c")
    first = conn.execute("SELECT MIN(id) FROM messages WHERE conversation_id='c'").fetchone()[0]
    conn.execute("UPDATE conversations SET summary_upto=? WHERE id='c'", (first,))
    assert s.needed("c") is _exact(s, "c")


def test_a_short_conversation_is_not_loaded(monkeypatch):
    conn = db.connect(":memory:")
    _conv(conn, "c", ["hello"] * 30)
    s = Summarizer(conn, None)
    monkeypatch.setattr(s, "_pending", lambda cid: pytest.fail("loaded the messages"))
    assert s.needed("c") is False


ANSWERS = [
    httpx.Response(200, json={"status": "ok"}),
    httpx.Response(200, json={"ok": True}),
    httpx.Response(503, json={"status": "degraded"}),
    httpx.Response(404),
    httpx.Response(200, text="<html>"),
    None,  # hung
]


@pytest.mark.parametrize("answer", ANSWERS)
def test_without_the_page_fallback_ok_means_the_same_and_one_request_is_sent(answer: httpx.Response | None):
    seen: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req.url.path)
        if req.url.path == "/":
            return httpx.Response(200)
        if answer is None:
            raise httpx.ReadTimeout("hung")
        return answer

    t = httpx.MockTransport(handler)
    full = health.probe(CFG, t)
    seen.clear()
    assert (health.probe(CFG, t, root=False).state == "ok") is (full.state == "ok")
    assert seen == ["/api/health"]


@pytest.mark.anyio
async def test_the_crisis_card_check_sends_one_request(monkeypatch):
    from personal_assistant.agent.loop import Assistant

    calls = []

    def probe(cfg, transport=None, *, root=True):
        calls.append((cfg.name, root))
        return health.Health("ok", "health")

    monkeypatch.setattr(health, "probe", probe)

    class Host:
        wellbeing_up = None

    assert await Assistant._wellbeing_ok(Host()) is True
    assert calls == [("wellbeing", False)]
