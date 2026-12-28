# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
import sqlite3

from personal_assistant.data import db


def _at_version_11() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", isolation_level=None)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    for m in db.MIGRATIONS[:11]:
        for stmt in db._split(m.sql):
            conn.execute(stmt)
    conn.execute("PRAGMA user_version=11")
    return conn


def _tables(conn) -> set[str]:
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def test_migration_12_is_rituals_and_numbering_is_valid():
    by_number = {m.number: m for m in db.MIGRATIONS}
    assert by_number[12].name == "rituals"
    db.check_migrations(db.MIGRATIONS)


def test_upgrade_from_version_11_creates_tables_and_is_idempotent():
    conn = _at_version_11()
    assert "rel_people" not in _tables(conn)
    db.migrate(conn)
    assert int(conn.execute("PRAGMA user_version").fetchone()[0]) == db.LATEST
    for t in ("rit_week_reviews", "rit_week_answers", "rit_premortems", "rit_decisions", "rit_activity",
              "rit_sent", "rel_people", "rel_dates", "rel_prefs", "rel_appreciations", "rel_moments", "rel_ifthen"):  # fmt: skip
        assert t in _tables(conn), t
    before = _tables(conn)
    db.migrate(conn)  # second run: nothing changes, nothing raises
    assert _tables(conn) == before
    row = conn.execute("SELECT name FROM schema_migrations WHERE number=12").fetchone()
    assert row["name"] == "rituals"


def test_migration_sql_itself_can_run_twice():
    conn = db.connect(":memory:")
    sql = next(m.sql for m in db.MIGRATIONS if m.number == 12)
    for _ in range(2):
        for stmt in db._split(sql):
            conn.execute(stmt)


def test_existing_data_survives_the_upgrade():
    conn = _at_version_11()
    conn.execute("INSERT INTO settings(key,value_json,updated_utc) VALUES('keep','{}',1)")
    db.migrate(conn)
    assert conn.execute("SELECT 1 FROM settings WHERE key='keep'").fetchone() is not None


def test_relationship_tables_cascade_on_person_delete():
    conn = db.connect(":memory:")
    conn.execute("INSERT INTO rel_people(name,created_utc) VALUES('Mum',1)")
    conn.execute("INSERT INTO rel_prefs(person_id,kind,text,created_utc) VALUES(1,'likes','tea',1)")
    conn.execute("DELETE FROM rel_people WHERE id=1")
    assert conn.execute("SELECT COUNT(*) FROM rel_prefs").fetchone()[0] == 0
