"""Assistant SQLite database: WAL, `PRAGMA user_version` migrations, append-only audit log."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

from personal_assistant.data.schema_announcements import SCHEMA_ANNOUNCEMENTS
from personal_assistant.data.schema_approvals import SCHEMA_APPROVALS
from personal_assistant.data.schema_rituals import SCHEMA_DECISIONS_OPTIONAL, SCHEMA_RITUALS

SCHEMA_V1 = """
CREATE TABLE settings(key TEXT PRIMARY KEY, value_json TEXT NOT NULL, updated_utc INTEGER NOT NULL);
CREATE TABLE source_policies(source TEXT PRIMARY KEY, enabled INTEGER NOT NULL, share_with_llm INTEGER NOT NULL);
INSERT INTO source_policies VALUES('momentum',1,1),('business_hub',1,1),('focus_shield',1,1),('notes',1,1),
  ('vitalis',1,0),('wellbeing',1,0),('web',0,0),('desktop',0,0);
CREATE TABLE doc_sources(id INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE, globs TEXT NOT NULL DEFAULT '*.md,*.txt,*.pdf,*.docx',
  enabled INTEGER NOT NULL DEFAULT 1, share_with_llm INTEGER NOT NULL DEFAULT 1, last_scan_utc INTEGER);
CREATE TABLE documents(id INTEGER PRIMARY KEY, source_id INTEGER NOT NULL REFERENCES doc_sources(id) ON DELETE CASCADE,
  relpath TEXT NOT NULL, sha256 TEXT NOT NULL, size INTEGER NOT NULL, mtime INTEGER NOT NULL,
  kind TEXT NOT NULL CHECK(kind IN('md','txt','pdf','docx')), title TEXT,
  status TEXT NOT NULL CHECK(status IN('ok','skipped','error')), error TEXT, ingested_utc INTEGER NOT NULL,
  UNIQUE(source_id, relpath));
CREATE TABLE chunks(id INTEGER PRIMARY KEY, document_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  ord INTEGER NOT NULL, heading TEXT, text TEXT NOT NULL, char_start INTEGER, char_end INTEGER, token_est INTEGER NOT NULL);
CREATE VIRTUAL TABLE chunks_fts USING fts5(text, heading, content='chunks', content_rowid='id',
  tokenize='unicode61 remove_diacritics 2');
CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
  INSERT INTO chunks_fts(rowid, text, heading) VALUES (new.id, new.text, new.heading); END;
CREATE TRIGGER chunks_ad AFTER DELETE ON chunks BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, text, heading) VALUES('delete', old.id, old.text, old.heading); END;
CREATE TRIGGER chunks_au AFTER UPDATE ON chunks BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, text, heading) VALUES('delete', old.id, old.text, old.heading);
  INSERT INTO chunks_fts(rowid, text, heading) VALUES (new.id, new.text, new.heading); END;
CREATE TABLE chunk_vectors(chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
  model TEXT NOT NULL, dim INTEGER NOT NULL, vec BLOB NOT NULL);
CREATE TABLE conversations(id TEXT PRIMARY KEY, title TEXT, summary TEXT, summary_upto INTEGER,
  created_utc INTEGER NOT NULL, updated_utc INTEGER NOT NULL);
CREATE TABLE messages(id INTEGER PRIMARY KEY, conversation_id TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
  role TEXT NOT NULL CHECK(role IN('user','assistant','tool','system_note')), content TEXT NOT NULL, tool_name TEXT,
  tool_call_id TEXT, tainted INTEGER NOT NULL DEFAULT 0,
  source TEXT NOT NULL DEFAULT 'text' CHECK(source IN('text','voice','router')), created_utc INTEGER NOT NULL);
CREATE TABLE memories(id INTEGER PRIMARY KEY, text TEXT NOT NULL CHECK(length(text)<=500),
  kind TEXT NOT NULL CHECK(kind IN('fact','preference')), origin TEXT NOT NULL CHECK(origin IN('user','assistant')),
  pinned INTEGER NOT NULL DEFAULT 0, share_with_llm INTEGER NOT NULL DEFAULT 1,
  created_utc INTEGER NOT NULL, updated_utc INTEGER NOT NULL, deleted_utc INTEGER);
CREATE VIRTUAL TABLE memories_fts USING fts5(text, content='memories', content_rowid='id');
CREATE TRIGGER memories_ai AFTER INSERT ON memories BEGIN
  INSERT INTO memories_fts(rowid, text) VALUES (new.id, new.text); END;
CREATE TRIGGER memories_ad AFTER DELETE ON memories BEGIN
  INSERT INTO memories_fts(memories_fts, rowid, text) VALUES('delete', old.id, old.text); END;
CREATE TRIGGER memories_au AFTER UPDATE ON memories BEGIN
  INSERT INTO memories_fts(memories_fts, rowid, text) VALUES('delete', old.id, old.text);
  INSERT INTO memories_fts(rowid, text) VALUES (new.id, new.text); END;
CREATE TABLE actions(id TEXT PRIMARY KEY, turn_id TEXT NOT NULL, conversation_id TEXT, tool TEXT NOT NULL,
  args_json TEXT NOT NULL, preview TEXT NOT NULL, tier TEXT NOT NULL, status TEXT NOT NULL, result_json TEXT,
  undo_json TEXT, error TEXT, idempotency_key TEXT NOT NULL UNIQUE, created_utc INTEGER NOT NULL,
  decided_utc INTEGER, executed_utc INTEGER);
CREATE TABLE audit_log(id INTEGER PRIMARY KEY, ts INTEGER NOT NULL,
  actor TEXT NOT NULL CHECK(actor IN('user','assistant','system','router')), event TEXT NOT NULL, tool TEXT,
  action_id TEXT, outcome TEXT, detail_json TEXT);
CREATE TRIGGER audit_no_update BEFORE UPDATE ON audit_log BEGIN SELECT RAISE(ABORT,'append-only'); END;
CREATE TRIGGER audit_no_delete BEFORE DELETE ON audit_log BEGIN SELECT RAISE(ABORT,'append-only'); END;
CREATE TABLE ops_cache(source TEXT PRIMARY KEY, payload_json TEXT, ok INTEGER NOT NULL, reason TEXT, fetched_utc INTEGER NOT NULL);
"""

SCHEMA_V2 = """
CREATE TRIGGER audit_no_replace BEFORE INSERT ON audit_log WHEN EXISTS(SELECT 1 FROM audit_log WHERE id=new.id)
BEGIN SELECT RAISE(ABORT,'append-only'); END;
"""

SCHEMA_V3 = """
CREATE TABLE memory_suggestions(id INTEGER PRIMARY KEY, text TEXT NOT NULL CHECK(length(text)<=500),
  kind TEXT NOT NULL CHECK(kind IN('fact','preference')), norm TEXT NOT NULL, source_message_id INTEGER,
  status TEXT NOT NULL DEFAULT 'proposed' CHECK(status IN('proposed','accepted','dismissed')),
  created_utc INTEGER NOT NULL, decided_utc INTEGER);
CREATE UNIQUE INDEX memory_suggestions_norm ON memory_suggestions(norm);
CREATE TABLE message_citations(id INTEGER PRIMARY KEY, message_id INTEGER NOT NULL,
  chunk_id INTEGER NOT NULL, doc TEXT NOT NULL, heading TEXT, snippet TEXT NOT NULL, source TEXT NOT NULL);
CREATE INDEX message_citations_msg ON message_citations(message_id);
"""

SCHEMA_V4 = """
CREATE TABLE briefings(id INTEGER PRIMARY KEY, date TEXT NOT NULL UNIQUE, generated_utc INTEGER NOT NULL,
  summary_json TEXT NOT NULL, summary_source TEXT NOT NULL CHECK(summary_source IN('llm','template')),
  sections_json TEXT NOT NULL, notified_utc INTEGER);
"""

SCHEMA_V5 = """
CREATE TABLE routines(id INTEGER PRIMARY KEY, name TEXT NOT NULL CHECK(length(name)<=80), trigger_json TEXT NOT NULL,
  action_json TEXT NOT NULL, enabled INTEGER NOT NULL DEFAULT 1, last_run_utc INTEGER, last_status TEXT,
  run_count INTEGER NOT NULL DEFAULT 0, created_utc INTEGER NOT NULL);
CREATE TABLE routine_runs(id INTEGER PRIMARY KEY, routine_id INTEGER NOT NULL REFERENCES routines(id) ON DELETE CASCADE,
  ts INTEGER NOT NULL, status TEXT NOT NULL, summary TEXT NOT NULL);
CREATE INDEX routine_runs_ts ON routine_runs(ts);
"""

SCHEMA_V8 = """
ALTER TABLE memories ADD COLUMN category TEXT NOT NULL DEFAULT 'general'
  CHECK(category IN('health','relationship','startup','finance','general'));
ALTER TABLE memories ADD COLUMN text_enc BLOB;
CREATE TABLE model_audit(id INTEGER PRIMARY KEY, ts INTEGER NOT NULL, turn_id TEXT NOT NULL, step INTEGER NOT NULL,
  included_json TEXT NOT NULL, withheld_json TEXT NOT NULL);
CREATE INDEX model_audit_ts ON model_audit(ts);
CREATE TRIGGER model_audit_no_update BEFORE UPDATE ON model_audit BEGIN SELECT RAISE(ABORT,'append-only'); END;
CREATE TRIGGER model_audit_no_delete BEFORE DELETE ON model_audit BEGIN SELECT RAISE(ABORT,'append-only'); END;
"""

SCHEMA_V9 = """
ALTER TABLE actions ADD COLUMN args_enc BLOB;
ALTER TABLE memories ADD COLUMN classified INTEGER NOT NULL DEFAULT 1;
UPDATE memories SET classified=0 WHERE origin='assistant' AND category='general';
ALTER TABLE messages ADD COLUMN categories TEXT;
ALTER TABLE conversations ADD COLUMN summary_cats TEXT;
"""


SCHEMA_V10 = """
CREATE TABLE vault_canary(id INTEGER PRIMARY KEY CHECK(id=1), blob BLOB NOT NULL, created_utc INTEGER NOT NULL);
"""


SCHEMA_V11 = """
CREATE TABLE IF NOT EXISTS message_context(id INTEGER PRIMARY KEY,
  message_id INTEGER NOT NULL REFERENCES messages(id) ON DELETE CASCADE,
  cid TEXT NOT NULL, source TEXT NOT NULL, ref TEXT NOT NULL, category TEXT NOT NULL,
  included INTEGER NOT NULL CHECK(included IN(0,1)));
CREATE INDEX IF NOT EXISTS message_context_msg ON message_context(message_id);
CREATE TRIGGER IF NOT EXISTS message_context_no_update BEFORE UPDATE ON message_context
  BEGIN SELECT RAISE(ABORT,'append-only'); END;
"""


# Quick-action idempotency that survives a restart (D-E5-4): the request id, an HMAC-SHA256 of the parsed body (keyed with
# the per-install `host_hash.key`, see console/quick.py) and the result's
# ids and fixed replies only (never the user's text). Rows older than 24 h are deleted on the next write.
SCHEMA_V13 = """
CREATE TABLE IF NOT EXISTS quick_idempotency(kind TEXT NOT NULL, request_id TEXT NOT NULL, digest TEXT NOT NULL,
  result_json TEXT NOT NULL, created_utc INTEGER NOT NULL, PRIMARY KEY(kind, request_id));
CREATE INDEX IF NOT EXISTS quick_idempotency_created ON quick_idempotency(created_utc);
"""

# Review L5: rows written before the digest was keyed (and before the "k1:" scheme tag, console/quick.py) would answer a
# client retry with a false 409. They are at most 24 h old and hold no owner text: clear them once.
SCHEMA_V14 = """
DELETE FROM quick_idempotency;
"""

# The evening review's answers (rituals/evening.py). created this table lazily on first write; it is now a
# numbered migration so every database has it, the migration check covers it, and backups/exports/forget see one schema.
# IF NOT EXISTS keeps a lazily created table (same columns) and its rows.
SCHEMA_V15 = """
CREATE TABLE IF NOT EXISTS rit_evenings(day TEXT NOT NULL, question TEXT NOT NULL, text TEXT NOT NULL CHECK(length(text)<=1000),
  category TEXT NOT NULL CHECK(category IN('health','relationship','startup','finance','general')),
  created_utc INTEGER NOT NULL, PRIMARY KEY(day, question));
"""


# Every turn reads its own conversation's messages and actions: without these, each read scans the whole table. Only the
# conversation id is indexed (not the status), so rows still come back in rowid order, as they did from a scan.
SCHEMA_V18 = """
CREATE INDEX IF NOT EXISTS messages_conv ON messages(conversation_id);
CREATE INDEX IF NOT EXISTS actions_conv ON actions(conversation_id);
"""


# Memories the model wrote before memory_category existed are released once when their text is
# ordinary. Only `general` rows with classified=0 and plaintext are looked at; a private category, a sealed row (no key
# here) or instruction-like text is left as it was. Running it again changes nothing.
def _release_memories(conn: sqlite3.Connection) -> None:
    from personal_assistant.security.content_category import memory_category

    rows = conn.execute(
        "SELECT id,text FROM memories WHERE classified=0 AND category='general' AND text_enc IS NULL"
    ).fetchall()
    for r in rows:
        if memory_category(str(r[1])) == "general":
            conn.execute(
                "UPDATE memories SET classified=1 WHERE id=? AND classified=0 AND category='general'", (r[0],)
            )


class Migration(NamedTuple):
    number: int  # the PRAGMA user_version this migration brings the database to
    name: str
    sql: str
    # a data step after the SQL, in the same transaction
    fn: Callable[[sqlite3.Connection], None] | None = None


# Every migration has an explicit number and a name. Two branches that both add "number 7" make check_migrations() fail
# at import time (and in tests), so a parallel-branch collision is caught at merge, not on a user's database.
MIGRATIONS: list[Migration] = [
    Migration(1, "base", SCHEMA_V1),
    Migration(2, "audit_no_replace", SCHEMA_V2),
    Migration(3, "memory_suggestions_citations", SCHEMA_V3),
    Migration(4, "briefings", SCHEMA_V4),
    Migration(5, "routines", SCHEMA_V5),
    Migration(6, "announcements", SCHEMA_ANNOUNCEMENTS),
    Migration(7, "approval_challenges", SCHEMA_APPROVALS),
    Migration(8, "context_safety", SCHEMA_V8),
    Migration(9, "review_remediation", SCHEMA_V9),
    Migration(10, "vault_canary", SCHEMA_V10),
    Migration(11, "message_context", SCHEMA_V11),
    Migration(12, "rituals", SCHEMA_RITUALS),
    Migration(13, "quick_idempotency", SCHEMA_V13),
    Migration(14, "quick_idempotency_keyed_reset", SCHEMA_V14),
    Migration(15, "rit_evenings", SCHEMA_V15),
    Migration(16, "memory_release", "", _release_memories),
    Migration(17, "decisions_optional_details", SCHEMA_DECISIONS_OPTIONAL),
    Migration(18, "conversation_indexes", SCHEMA_V18),
]


def check_migrations(migs: Sequence[Migration]) -> None:
    """Numbers must be exactly 1..N in order, names unique."""
    numbers = [m.number for m in migs]
    dupes = sorted({n for n in numbers if numbers.count(n) > 1})
    if dupes:
        raise RuntimeError(f"duplicate migration number(s) {dupes}: renumber one of the parallel branches")
    if numbers != list(range(1, len(migs) + 1)):
        raise RuntimeError(f"migration numbers must be 1..{len(migs)} in order, got {numbers}")
    names = [m.name for m in migs]
    if len(set(names)) != len(names):
        raise RuntimeError("migration names must be unique")


check_migrations(MIGRATIONS)
LATEST = len(MIGRATIONS)


class SchemaTooNew(RuntimeError):
    """The database was written by a newer version of the app. Not retryable: `pa serve` exits with 78 (EX_CONFIG)."""

    exit_code = 78


_AUDIT_ALLOW = {
    "reason",
    "status",
    "code",
    "tier",
    "count",
    "elapsed_s",
    "model_ok",
    "kill_switch",
    "source",
    "path",
    # voice approvals (builder P): ids, counts and enums only, never the code, the transcript or audio
    "challenge_id",
    "class",
    "result",
    "stt_conf",
    "echo_sim",
    "via",
    "mode",
    "attempt",
    "enabled",
    "show_code_on_screen",
    "setting",  # voice settings (pa voice set): the setting's name only, never its value
    "category",  # consent changes: the category name only
    "categories",  # advice setup: category names only
    "host_class",  # advice setup: loopback | lan | https, never the address
    "host_sha8",  # advice setup: 8 hex chars of a hash of the host id, never the address
    "origin",  # propose rows: the loop path that made the proposal (planner|router|remind|log), read by voice approvals
    "family",  # output gate: the local lint rule family (dose_amount|diagnosis|medicine_change|...), never the text
    "surface",  # crisis.shown: chat|voice|quick|digest, never the text
    "script",  # crisis.shown: latin|devanagari|mixed|other (a class of the text, never the text)
    "item_kind",  # content.private / content.reclassify: note|memory, never the text
    "item_id",  # content.private / content.reclassify: the row id, never the text
    # web_search: a keyed hash and the length of the query, never its words; result counts and domains
    "q_hash",
    "q_len",
    "results",
    "domains",
    "ms",
    "search_ms",
    "engines_down",
    "ok",
    "fetched",  # how many result pages were read (safe_fetch), never their URLs or text
    "wiki",  # how many Wikipedia summaries were added
    "translated",  # 1 when a Hinglish query was put into English first (the words are never logged)
    "weather_error",  # why Open-Meteo gave no forecast (unknown_place or an exception class name), never the place
    # where a search turn's time went (integers, ms) and how many queries were sent; never the words
    "plan_ms",
    "read_ms",
    "model_ms",
    "queries",
    # the Log page's undo: which save (a random id), how many entries, which apps still hold a copy
    "batch_id",
    "undone",
    "copies_left",
    "left_in",
}
SENSITIVE_CLASSES = {"health", "mental_health"}


def redact(detail: dict[str, Any] | None) -> str | None:
    """Allowlist redactor: only known-safe keys survive; no tokens, keys, cookies or env values."""
    if not detail:
        return None
    clean = {
        k: (v if isinstance(v, int | float | bool) else str(v)[:200])
        for k, v in detail.items()
        if k in _AUDIT_ALLOW
    }
    return json.dumps(clean, sort_keys=True) if clean else None


def args_hash(args: Any) -> str:
    return hashlib.sha256(json.dumps(args, sort_keys=True, default=str).encode()).hexdigest()


def connect(path: Path | str) -> sqlite3.Connection:
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None, timeout=5)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    if str(path) != ":memory:":
        conn.execute("PRAGMA journal_mode=WAL")
        _copy_before_migration(conn)
    migrate(conn)
    if str(path) != ":memory:":
        from personal_assistant.security.fsperms import tighten_db

        tighten_db(Path(path))
    return conn


@contextmanager
def worker_connection(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    """A connection of its own for a worker thread that writes. On the shared one its statements would join (and be
    rolled back with) whatever transaction the event loop has open. An in-memory database has only the one connection."""
    file = next((r[2] for r in conn.execute("PRAGMA database_list") if r[1] == "main"), "")
    if not file:
        yield conn
        return
    own = sqlite3.connect(file, isolation_level=None, timeout=5)
    try:
        own.row_factory = sqlite3.Row
        own.execute("PRAGMA foreign_keys=ON")
        yield own
    finally:
        own.close()


@contextmanager
def write_tx(conn: sqlite3.Connection) -> Iterator[None]:
    """All or nothing, with the write lock taken first."""
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


def _copy_before_migration(conn: sqlite3.Connection) -> Path | None:
    """There are no down migrations, so an existing database is copied before it is upgraded. The copy may hold memories
    in plain text: it lives with the vault's own copies, so `pa vault purge-backups` removes it and archives skip it."""
    cur = int(conn.execute("PRAGMA user_version").fetchone()[0])
    if not 0 < cur < LATEST:
        return None
    from personal_assistant.security import vault

    dest = vault.default_backup_path(conn, f"schema-{cur}-")
    return vault.backup_database(conn, dest) if dest is not None else None


def migrate(conn: sqlite3.Connection) -> int:
    cur = int(conn.execute("PRAGMA user_version").fetchone()[0])
    if cur > LATEST:
        raise SchemaTooNew(f"database schema {cur} is newer than this app ({LATEST}); update the app")
    for m in MIGRATIONS:
        if m.number <= cur:
            continue
        # IMMEDIATE takes the write lock first, so two processes starting together cannot both apply the same step
        conn.execute("BEGIN IMMEDIATE")
        try:
            if int(conn.execute("PRAGMA user_version").fetchone()[0]) >= m.number:
                conn.execute("ROLLBACK")  # the other process already did it
                continue
            for stmt in _split(m.sql):
                conn.execute(stmt)
            if m.fn is not None:
                m.fn(conn)
            conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations(number INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_utc INTEGER NOT NULL)"
            )
            conn.execute(
                "INSERT OR REPLACE INTO schema_migrations VALUES(?,?,?)", (m.number, m.name, int(time.time()))
            )
            conn.execute(f"PRAGMA user_version={m.number}")
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise
    return LATEST


def _split(script: str) -> list[str]:
    """Split on ';' at statement ends, keeping CREATE TRIGGER ... END; bodies whole."""
    out: list[str] = []
    buf: list[str] = []
    for line in script.splitlines():
        buf.append(line)
        joined = "\n".join(buf).strip()
        if joined.endswith(";") and sqlite3.complete_statement(joined):
            out.append(joined)
            buf = []
    if "".join(buf).strip():
        out.append("\n".join(buf))
    return out


def now() -> int:
    return int(time.time())


def audit(
    conn: sqlite3.Connection,
    actor: str,
    event: str,
    *,
    tool: str | None = None,
    action_id: str | None = None,
    outcome: str | None = None,
    detail: dict[str, Any] | None = None,
) -> None:
    conn.execute(
        "INSERT INTO audit_log(ts,actor,event,tool,action_id,outcome,detail_json) VALUES(?,?,?,?,?,?,?)",
        (now(), actor, event, tool, action_id, outcome, redact(detail)),
    )
