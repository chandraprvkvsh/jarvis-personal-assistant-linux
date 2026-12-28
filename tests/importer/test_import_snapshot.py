# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
"""The source side: a live app's database is copied without SQLite ever opening, locking or writing it."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest
from tests.importer import synth

from personal_assistant.importer import snapshot

WRITER = textwrap.dedent(
    """
    import sqlite3, sys
    c = sqlite3.connect(sys.argv[1], isolation_level=None)
    c.execute("PRAGMA journal_mode=WAL"); c.execute("PRAGMA wal_autocheckpoint=0")
    c.execute("CREATE TABLE IF NOT EXISTS t(id INTEGER PRIMARY KEY, v TEXT)")
    for i in range(200):
        c.execute("INSERT INTO t(v) VALUES(?)", ("committed %d" % i,))
    c.execute("BEGIN IMMEDIATE")            # the live app holds the write lock ...
    c.execute("INSERT INTO t(v) VALUES('uncommitted')")
    print("ready", flush=True)
    sys.stdin.readline()                    # ... until the test says go
    c.execute("COMMIT")
    print("committed", flush=True)
    """
)


def _writer(db: Path) -> subprocess.Popen[str]:
    p = subprocess.Popen(
        [sys.executable, "-c", WRITER, str(db)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True
    )
    assert p.stdout is not None and p.stdout.readline().strip() == "ready"
    return p


def test_wal_source_with_open_writer_is_read_not_touched(tmp_path, monkeypatch):
    live = tmp_path / "live"
    live.mkdir()
    db = live / "app.db"
    w = _writer(db)
    try:
        assert (live / "app.db-wal").stat().st_size > 0  # the committed rows live only in the WAL
        before = synth.tree_hashes(live)
        stats_before = {p.name: p.stat().st_mtime_ns for p in live.iterdir()}
        opened: list[str] = []
        real_connect = sqlite3.connect

        def spy(target, *a, **k):
            opened.append(str(target))
            return real_connect(target, *a, **k)

        monkeypatch.setattr(sqlite3, "connect", spy)
        t0 = time.monotonic()
        snap = snapshot.take(db, tmp_path / "work")
        took = time.monotonic() - t0
        monkeypatch.setattr(sqlite3, "connect", real_connect)
        conn = snapshot.open_ro(snap)
        rows = [r[0] for r in conn.execute("SELECT v FROM t ORDER BY id")]
        assert len(rows) == 200 and rows[-1] == "committed 199" and "uncommitted" not in rows
        assert took < 5  # never waited on the writer's lock
        assert not any(str(live) in o for o in opened), (
            opened
        )  # SQLite never opened a file in the live folder
        with pytest.raises(sqlite3.OperationalError):
            conn.execute("INSERT INTO t(v) VALUES('x')")  # the snapshot is opened read-only
        conn.close()
        assert synth.tree_hashes(live) == before  # db, -wal and -shm byte-identical
        assert {p.name: p.stat().st_mtime_ns for p in live.iterdir()} == stats_before
    finally:
        assert w.stdin is not None and w.stdout is not None
        w.stdin.write("go\n")
        w.stdin.flush()
        assert w.stdout.readline().strip() == "committed"  # the live app was never blocked
        w.wait(10)
    assert real_connect(db).execute("SELECT count(*) FROM t").fetchone()[0] == 201


def test_damaged_source_is_refused(tmp_path):
    db = tmp_path / "live" / "app.db"
    conn = synth.make_db("focus-shield", db, wal=False)
    synth.fill_focus_shield(conn, 3)
    conn.close()
    data = bytearray(db.read_bytes())
    for off in range(4096 * 3, min(len(data), 4096 * 6)):
        data[off] = 0xA5  # trash a few b-tree pages
    db.write_bytes(bytes(data))
    with pytest.raises(snapshot.SnapshotError):
        snapshot.take(db, tmp_path / "work")


def test_symlinked_or_odd_source_is_refused(tmp_path):
    real = tmp_path / "real.db"
    synth.make_db("focus-shield", real).close()
    link = tmp_path / "live" / "app.db"
    link.parent.mkdir()
    os.symlink(real, link)
    with pytest.raises(snapshot.SnapshotError):
        snapshot.take(link, tmp_path / "work")
    with pytest.raises(snapshot.SnapshotError):
        snapshot.take(tmp_path, tmp_path / "work2")  # a directory
