"""Review L5: rows of the unkeyed digest scheme must never answer a retry with a false 409. Migration 14 clears them once
(tested from a real database), and rows without the "k1:" scheme tag are ignored, not compared."""

import time

import pytest

from personal_assistant.console import quick as q
from personal_assistant.data import db


def _v13(path):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(db, "MIGRATIONS", [m for m in db.MIGRATIONS if m.number <= 13])
        mp.setattr(db, "LATEST", 13)
        old = db.connect(path)
    assert old.execute("PRAGMA user_version").fetchone()[0] == 13
    return old


def test_migration_14_clears_old_rows_once_and_is_idempotent(tmp_path):
    p = tmp_path / "a.db"
    old = _v13(p)
    now = int(time.time())
    old.execute(
        "INSERT INTO quick_idempotency(kind,request_id,digest,result_json,created_utc) VALUES('task','r1',?, '{}', ?)",
        ("a" * 64, now),
    )
    old.execute("INSERT INTO settings(key,value_json,updated_utc) VALUES('keepme','1',1)")
    old.close()
    new = db.connect(p)
    assert new.execute("PRAGMA user_version").fetchone()[0] == db.LATEST >= 14
    assert new.execute("SELECT COUNT(*) FROM quick_idempotency").fetchone()[0] == 0
    assert new.execute("SELECT value_json FROM settings WHERE key='keepme'").fetchone()[0] == "1"
    names = [r[0] for r in new.execute("SELECT name FROM schema_migrations WHERE number=14")]
    assert names == ["quick_idempotency_keyed_reset"]
    new.execute(
        "INSERT INTO quick_idempotency(kind,request_id,digest,result_json,created_utc) VALUES('task','r2','k1:x','{}',?)",
        (now,),
    )
    assert db.migrate(new) == db.LATEST  # idempotent: a second run clears nothing
    new.close()
    again = db.connect(p)
    assert again.execute("SELECT COUNT(*) FROM quick_idempotency").fetchone()[0] == 1


def test_an_untagged_row_is_ignored_not_a_409(tmp_path):
    conn = db.connect(tmp_path / "b.db")
    conn.execute(
        "INSERT INTO quick_idempotency(kind,request_id,digest,result_json,created_utc) VALUES('task','r1',?,'{}',?)",
        ("b" * 64, int(time.time())),
    )
    idem = q.Idempotency(conn=conn)
    assert idem.get(("task", "r1"), "c" * 64) is None  # an older scheme's row: no false 409


def test_a_tagged_row_still_replays_and_still_refuses_another_body(tmp_path):
    conn = db.connect(tmp_path / "c.db")
    q.Idempotency(conn=conn).put(("task", "r1"), "d" * 64, {"ok": True, "task_id": 5})
    stored = conn.execute("SELECT digest FROM quick_idempotency").fetchone()[0]
    assert stored == q.DIGEST_SCHEME + "d" * 64
    fresh = q.Idempotency(conn=conn)  # a restart: memory is empty, the database answers
    assert fresh.get(("task", "r1"), "d" * 64) is not None
    with pytest.raises(q.QuickError) as e:
        q.Idempotency(conn=conn).get(("task", "r1"), "e" * 64)
    assert e.value.status == 409
