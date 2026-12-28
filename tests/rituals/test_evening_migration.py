# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""`rit_evenings` is a real numbered migration (15), not a lazily created table, and the user's evening answers
are covered by forget-person, export, retention (purge) and whole-database backups like the other ritual tables."""

from __future__ import annotations

import sqlite3

from personal_assistant.data import db
from personal_assistant.rituals.evening import _DDL

COLS = {"day", "question", "text", "category", "created_utc"}


def _at(version: int) -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    for m in db.MIGRATIONS[:version]:
        for stmt in db._split(m.sql):
            conn.execute(stmt)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS schema_migrations(number INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_utc INTEGER NOT NULL)"
    )
    for m in db.MIGRATIONS[:version]:
        conn.execute("INSERT INTO schema_migrations VALUES(?,?,1)", (m.number, m.name))
    conn.execute(f"PRAGMA user_version={version}")
    return conn


def _cols(conn) -> set[str]:
    return {r[1] for r in conn.execute("PRAGMA table_info(rit_evenings)")}


def test_migration_15_is_rit_evenings():
    by_number = {m.number: m for m in db.MIGRATIONS}
    assert by_number[15].name == "rit_evenings"
    assert db.LATEST >= 15
    db.check_migrations(db.MIGRATIONS)


def test_fresh_database_has_the_table_before_any_write():
    conn = db.connect(":memory:")
    assert _cols(conn) == COLS  # created by the migration, not on first write


def test_upgrade_from_v14_without_the_lazy_table():
    conn = _at(14)
    assert not _cols(conn)
    db.migrate(conn)
    db.migrate(conn)  # idempotent
    assert _cols(conn) == COLS
    assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == db.LATEST
    assert (
        conn.execute("SELECT name FROM schema_migrations WHERE number=15").fetchone()["name"]
        == "rit_evenings"
    )


def test_upgrade_from_v14_keeps_rows_of_the_old_lazy_table():
    conn = _at(14)
    conn.execute(_DDL.strip().rstrip(";"))  # what created on first write
    conn.execute(
        "INSERT INTO rit_evenings(day,question,text,category,created_utc) VALUES('2026-12-20','well','kept it',"
        "'general',1)"
    )
    db.migrate(conn)
    db.migrate(conn)
    assert _cols(conn) == COLS
    assert conn.execute("SELECT text FROM rit_evenings").fetchone()[0] == "kept it"
    assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def test_migration_sql_runs_twice():
    conn = db.connect(":memory:")
    sql = next(m.sql for m in db.MIGRATIONS if m.number == 15)
    for _ in range(2):
        for stmt in db._split(sql):
            conn.execute(stmt)


def test_forget_person_deletes_evening_answers_that_name_them(svc):
    svc.evening.answer("well", "Long call with ASHA about the move")
    svc.evening.answer("letgo", "the argument with Ásha", category="relationship")
    svc.evening.answer("open", "pricing page for the launch")
    counts = svc.rel.forget_person("Asha")
    assert counts["evenings"] == 2
    left = [r[0] for r in svc.conn.execute("SELECT text FROM rit_evenings")]
    assert left == ["pricing page for the launch"]


def test_export_includes_evening_answers_that_name_them(svc):
    svc.rel.add_pref("Asha", "likes", "tea")
    svc.evening.answer("well", "Long call with Asha")
    svc.evening.answer("open", "pricing page")
    out = svc.rel.export("Asha")
    assert [e["text"] for e in out["evenings"]] == ["Long call with Asha"]
    assert set(out["evenings"][0]) == {"day", "question", "text", "category"}


def test_retention_purge_deletes_old_evenings_only(svc, clock):
    svc.evening.answer("well", "old day")
    clock.advance(days=40)
    svc.evening.answer("well", "new day")
    assert svc.evening.purge(30) == 1
    assert [r[0] for r in svc.conn.execute("SELECT text FROM rit_evenings")] == ["new day"]
    assert svc.evening.purge(0) == 0  # 0 = keep everything


def test_whole_database_backup_carries_the_table(svc, tmp_path):
    svc.evening.answer("well", "backed up")
    dest = sqlite3.connect(tmp_path / "copy.db")
    svc.conn.backup(dest)  # the online backup API, as a backup tool uses it
    assert dest.execute("SELECT text FROM rit_evenings").fetchone()[0] == "backed up"


def test_cli_purge_needs_days(tmp_path, monkeypatch, capsys):
    import argparse

    from personal_assistant.rituals import cli as rituals_cli

    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("HOME", str(tmp_path))

    def main(argv):
        parser = argparse.ArgumentParser(prog="pa")
        rituals_cli.register(parser.add_subparsers(dest="command", required=True))
        args = parser.parse_args(argv)
        return int(args.func(args))

    assert main(["rituals", "evening", "purge"]) == 1
    assert main(["rituals", "evening", "answer", "well", "today"]) == 0
    capsys.readouterr()
    assert main(["rituals", "evening", "purge", "--days", "30"]) == 0
    assert "deleted 0 answer(s)" in capsys.readouterr().out
