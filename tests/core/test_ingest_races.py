"""Worker-thread writes (scan, index, activity) must not race each other or the event loop's own transactions."""

import asyncio
import contextlib
import threading
from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pytest

from personal_assistant.data import db as dbmod
from personal_assistant.data import ingest
from personal_assistant.data.embed import SemanticIndex
from personal_assistant.data.ingest import IngestServiceImpl
from personal_assistant.rituals import activity

pytestmark = pytest.mark.anyio
WAIT = 5.0


@pytest.fixture
def notes(tmp_path):
    d = tmp_path / "notes"
    d.mkdir()
    (d / "a.md").write_text("# One\nzebra pricing\n# Two\nquokka launch\n")
    return d


def _chunks(conn):
    return [r[0] for r in conn.execute("SELECT ord FROM chunks ORDER BY ord")]


@pytest.mark.parametrize("separate_connections", [False, True])
async def test_two_scans_at_once_do_not_duplicate_chunks(tmp_path, notes, monkeypatch, separate_connections):
    conn = dbmod.connect(tmp_path / "a.db")
    one = IngestServiceImpl(conn)
    two = IngestServiceImpl(dbmod.connect(tmp_path / "a.db")) if separate_connections else one
    src = await one.add_source(str(notes))
    meet = threading.Barrier(2)
    real = ingest.chunk_text

    def together(text, kind):
        with contextlib.suppress(threading.BrokenBarrierError):
            meet.wait(1.0)
        return real(text, kind)

    monkeypatch.setattr(ingest, "chunk_text", together)
    await asyncio.gather(one.scan(src.id), two.scan(src.id))
    assert _chunks(conn) == [0, 1]


async def test_a_rollback_on_the_event_loop_does_not_undo_a_scan(tmp_path, notes, monkeypatch):
    conn = dbmod.connect(tmp_path / "a.db")
    svc = IngestServiceImpl(conn)
    src = await svc.add_source(str(notes))
    entered, go = threading.Event(), threading.Event()
    real = ingest.chunk_text

    def held(text, kind):
        entered.set()
        go.wait(WAIT)
        return real(text, kind)

    monkeypatch.setattr(ingest, "chunk_text", held)
    task = asyncio.create_task(svc.scan(src.id))
    assert await asyncio.to_thread(entered.wait, WAIT)
    conn.execute("BEGIN IMMEDIATE")
    go.set()
    await asyncio.sleep(0.3)
    conn.execute("ROLLBACK")
    st = await task
    assert st.documents == 1 and _chunks(conn) == [0, 1]


async def test_an_interrupted_document_is_scanned_again(tmp_path, notes, monkeypatch):
    conn = dbmod.connect(tmp_path / "a.db")
    svc = IngestServiceImpl(conn)
    src = await svc.add_source(str(notes))

    def broken(text, kind):
        raise RuntimeError("stopped")

    with monkeypatch.context() as m:
        m.setattr(ingest, "chunk_text", broken)
        with pytest.raises(RuntimeError):
            await svc.scan(src.id)
    await svc.scan(src.id)
    assert _chunks(conn) == [0, 1]


class _HookedEmbedder:
    model = "fake"

    def __init__(self, hook):
        self.hook = hook

    def embed(self, texts):
        hook, self.hook = self.hook, lambda: None
        hook()
        return np.array([[1.0, float(len(t))] for t in texts], dtype=np.float32)


@pytest.mark.parametrize("change", ["removed", "rewritten"])
async def test_notes_changed_while_indexing_get_no_stale_vector(tmp_path, notes, change):
    conn = dbmod.connect(tmp_path / "a.db")
    svc = IngestServiceImpl(conn)
    src = await svc.add_source(str(notes))
    await svc.scan(src.id)

    def hook():
        if change == "removed":
            (notes / "a.md").unlink()
        else:  # SQLite hands the freed chunk ids to the new text
            (notes / "a.md").write_text("# One\nsomething else entirely\n# Two\nand more words here\n")
        svc.ingestor.scan(src.id)

    idx = SemanticIndex(conn, factory=lambda: _HookedEmbedder(hook))
    idx.set_enabled(True)
    assert await idx.index_async() == 0
    assert conn.execute("SELECT COUNT(*) FROM chunk_vectors").fetchone()[0] == 0
    assert await idx.index_async() == len(_chunks(conn))


async def test_activity_is_recorded_on_the_event_loop_thread(monkeypatch):
    fetched, wrote = [], []

    def activity_days(now, days):
        fetched.append(threading.get_ident())
        return []

    source = SimpleNamespace(client=SimpleNamespace(activity_days=activity_days))
    monkeypatch.setattr(activity.ActivityWatchSource, "from_env", staticmethod(lambda: source))
    monkeypatch.setattr(
        activity, "to_recovery_inputs", lambda _d: [{"day": "2026-01-02", "last_hour": 22, "count": 5}]
    )
    svc = SimpleNamespace(
        tz=UTC,
        _sent=lambda _k: False,
        _mark=lambda _k, _d: None,
        recovery=SimpleNamespace(record_activity=lambda *_a: wrote.append(threading.get_ident())),
    )
    res = await activity.refresh_daily(svc, datetime(2026, 1, 3, tzinfo=UTC))
    assert res["state"] == "ok"
    assert wrote == [threading.get_ident()] and fetched != wrote
