"""The row copier: schema-driven from the TARGET database, so a source written by an older app version maps by column
name (columns the old app never had get the suite's defaults).

Per row: skip if the ledger already holds its source key; decode text strictly; remap every link to the target's new
ids (declared foreign keys, plus the undeclared links listed in apps.py); insert inside a savepoint together with its
ledger row (and any pending fix-up for a link that closes a cycle). Rows are committed in batches, so a crash loses at
most one uncommitted batch and a re-run carries on. A row the suite's own rules refuse (CHECK, NOT NULL, trigger) is
skipped with that rule as the reason; a row whose natural key the suite already has is matched to the suite's row.
Nothing here logs or returns row content.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from personal_assistant.importer.apps import LEDGER_TABLES, AppSpec
from personal_assistant.security import content_category as cc
from personal_assistant.security.consent import decode_cats, encode_cats

BATCH = 100
LEDGER_SQL = """
CREATE TABLE IF NOT EXISTS pa_import_ledger(seq INTEGER PRIMARY KEY, run_id TEXT NOT NULL, app TEXT NOT NULL,
  tbl TEXT NOT NULL, src_key TEXT NOT NULL, dst_rowid INTEGER NOT NULL, adopted INTEGER NOT NULL DEFAULT 0,
  fp TEXT, created_utc INTEGER NOT NULL, UNIQUE(app, tbl, src_key));
CREATE INDEX IF NOT EXISTS pa_import_ledger_run ON pa_import_ledger(run_id);
CREATE TABLE IF NOT EXISTS pa_import_fixups(id INTEGER PRIMARY KEY, run_id TEXT NOT NULL, app TEXT NOT NULL,
  tbl TEXT NOT NULL, dst_rowid INTEGER NOT NULL, col TEXT NOT NULL, parent TEXT NOT NULL, parent_key TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS pa_import_runs(run_id TEXT NOT NULL, app TEXT NOT NULL, started_utc INTEGER NOT NULL,
  finished_utc INTEGER, status TEXT NOT NULL, PRIMARY KEY(run_id, app));
"""
# Linear: a literal prefix, then one character class.
_UNIQUE = re.compile(r"UNIQUE constraint failed: ([A-Za-z0-9_., ]+)")
_SHADOW = ("_data", "_idx", "_content", "_docsize", "_config")
OnCommit = Callable[[str, int], None]


class _Skip(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass
class TableStats:
    source: int = 0
    imported: int = 0
    already: int = 0
    matched: int = 0
    skipped: Counter[str] = field(default_factory=Counter)
    links_cleared: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "imported": self.imported,
            "already": self.already,
            "matched": self.matched,
            "skipped": dict(sorted(self.skipped.items())),
            "links_cleared": self.links_cleared,
        }


@dataclass(frozen=True)
class Col:
    name: str
    notnull: bool
    pk: int


@dataclass(frozen=True)
class Ref:
    kind: str  # fk | soft | poly | gone (parent table not imported)
    parent: str = ""
    to: str | None = None
    type_col: str = ""
    by_type: tuple[tuple[str, str], ...] = ()
    deferred: bool = False


@dataclass
class Table:
    name: str
    cols: dict[str, Col]
    int_pk: str | None
    pk: list[str]
    refs: dict[str, Ref] = field(default_factory=dict)


def q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def ensure_ledger(dst: sqlite3.Connection) -> None:
    for stmt in LEDGER_SQL.split(";"):
        if stmt.strip():
            dst.execute(stmt)


def user_tables(conn: sqlite3.Connection) -> list[str]:
    """Ordinary tables: no sqlite_* tables, no virtual (FTS) tables or their shadow tables, no ledger tables."""
    rows = conn.execute(
        "SELECT name, sql FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    names = [(_s(r[0]), _s(r[1] or "")) for r in rows]
    virtual = {n for n, sql in names if sql.upper().startswith("CREATE VIRTUAL")}
    out = []
    for n, _ in names:
        if n in virtual or n in LEDGER_TABLES or any(n == v + s for v in virtual for s in _SHADOW):
            continue
        out.append(n)
    return sorted(out)


def _s(v: Any) -> str:
    return v.decode() if isinstance(v, bytes) else str(v)


def describe(conn: sqlite3.Connection, name: str) -> Table:
    cols: dict[str, Col] = {}
    types: dict[str, str] = {}
    for r in conn.execute(f"PRAGMA table_info({q(name)})"):
        cols[_s(r[1])] = Col(_s(r[1]), bool(r[3]), int(r[5]))
        types[_s(r[1])] = _s(r[2] or "").upper()
    pk = [c.name for c in sorted(cols.values(), key=lambda c: c.pk) if c.pk]
    int_pk = pk[0] if len(pk) == 1 and types[pk[0]] == "INTEGER" else None
    return Table(name, cols, int_pk, pk)


def fk_list(conn: sqlite3.Connection, name: str) -> list[tuple[str, str, str | None]]:
    """(from column, parent table, parent column or None for its primary key)."""
    return [
        (_s(r[3]), _s(r[2]), None if r[4] is None else _s(r[4]))
        for r in conn.execute(f"PRAGMA foreign_key_list({q(name)})")
    ]


class Engine:
    def __init__(
        self,
        spec: AppSpec,
        src: sqlite3.Connection,
        dst: sqlite3.Connection,
        *,
        run_id: str,
        now: int,
        on_commit: OnCommit | None = None,
    ) -> None:
        self.spec, self.src, self.dst, self.run_id, self.now = spec, src, dst, run_id, now
        self.on_commit = on_commit
        src.text_factory = (
            bytes  # every TEXT value is decoded strictly, per value (bad bytes skip one row only)
        )
        self.stats: dict[str, TableStats] = {}
        self.excluded: dict[str, dict[str, Any]] = {}
        self._ledger: dict[str, dict[str, int]] = {}
        self._dstval: dict[tuple[str, str, int], Any] = {}
        self._pending = 0
        self._done = 0
        self.tables: dict[str, Table] = {}
        self.order: list[str] = []
        self.counts_before: dict[str, int] = {}
        self.fk_before = 0
        self.ledger_before = 0
        self.resumed_from: str | None = None

    # ------------------------------------------------------------------------------------------------ plan
    def plan(self) -> None:
        src_tables = set(user_tables(self.src))
        dst_tables = set(user_tables(self.dst))
        for t in sorted(src_tables):
            if t in self.spec.exclude:
                self.excluded[t] = {"rows": self._src_count(t), "reason": self.spec.exclude[t]}
            elif t not in dst_tables:
                self.excluded[t] = {"rows": self._src_count(t), "reason": "not in the suite's schema"}
        names = sorted((src_tables & dst_tables) - set(self.spec.exclude))
        for t in list(names):
            if without_rowid(self.dst, t):
                self.excluded[t] = {
                    "rows": self._src_count(t),
                    "reason": "unsupported table layout (WITHOUT ROWID)",
                }
                names.remove(t)
        for t in names:
            self.tables[t] = describe(self.dst, t)
        for t in names:
            tab = self.tables[t]
            for col, parent, to in fk_list(self.dst, t):
                deferred = (t, col) in self.spec.deferred or parent == t
                if parent not in self.tables:
                    tab.refs[col] = Ref("gone", parent)
                else:
                    tab.refs[col] = Ref("fk", parent, to, deferred=deferred)
            for (tt, col), parent in self.spec.soft_refs.items():
                if tt == t and col in tab.cols:
                    tab.refs[col] = (
                        Ref("soft", parent, None, deferred=(t, col) in self.spec.deferred)
                        if parent in self.tables
                        else Ref("gone", parent)
                    )
            for (tt, col), (type_col, mapping) in self.spec.poly_refs.items():
                if tt == t and col in tab.cols:
                    tab.refs[col] = Ref("poly", type_col=type_col, by_type=tuple(sorted(mapping.items())))
        self.order = self._topo()

    def _parents(self, tab: Table) -> set[str]:
        out: set[str] = set()
        for ref in tab.refs.values():
            if ref.deferred or ref.kind == "gone":
                continue
            if ref.kind == "poly":
                out |= {p for _, p in ref.by_type if p in self.tables}
            else:
                out.add(ref.parent)
        out.discard(tab.name)
        return out

    def _topo(self) -> list[str]:
        deps = {t: self._parents(tab) for t, tab in self.tables.items()}
        out: list[str] = []
        while deps:
            ready = sorted(t for t, d in deps.items() if d <= set(out))
            if not ready:
                raise RuntimeError(
                    f"{self.spec.name}: link cycle among {sorted(deps)}; mark one link as deferred"
                )
            for t in ready:
                out.append(t)
                del deps[t]
        return out

    def _src_count(self, t: str) -> int:
        return int(self.src.execute(f"SELECT count(*) FROM {q(t)}").fetchone()[0])  # noqa: S608

    def _dst_count(self, t: str) -> int:
        return int(self.dst.execute(f"SELECT count(*) FROM {q(t)}").fetchone()[0])  # noqa: S608

    # ------------------------------------------------------------------------------------------------ run
    def run(self) -> None:
        self.plan()
        unfinished = self.dst.execute(
            "SELECT run_id FROM pa_import_runs WHERE app=? AND status='running' AND run_id<>? ORDER BY started_utc DESC",
            (self.spec.name, self.run_id),
        ).fetchone()
        if (
            unfinished is not None
        ):  # a run that was killed: carry on under its id, so one `--undo` covers all of it
            self.resumed_from = self.run_id
            self.run_id = str(unfinished[0])
        self.ledger_before = self._ledger_count()
        self.counts_before = {t: self._dst_count(t) for t in self.order}
        self.fk_before = len(self.dst.execute("PRAGMA foreign_key_check").fetchall())
        self.dst.execute("BEGIN IMMEDIATE")
        try:
            self.dst.execute(
                "INSERT INTO pa_import_runs(run_id, app, started_utc, status) VALUES(?,?,?,'running') "
                "ON CONFLICT(run_id, app) DO NOTHING",
                (self.run_id, self.spec.name, self.now),
            )
            for t in self.order:
                self._copy_table(self.tables[t])
            self._fixups()
            self.dst.execute(
                "UPDATE pa_import_runs SET finished_utc=?, status='done' WHERE run_id=? AND app=?",
                (self.now, self.run_id, self.spec.name),
            )
            self.dst.execute("COMMIT")
        except BaseException:
            if self.dst.in_transaction:
                self.dst.execute("ROLLBACK")
            raise
        if self.on_commit is not None:
            self.on_commit(self.spec.name, self._done)

    def _tick(self) -> None:
        self._pending += 1
        self._done += 1
        if self._pending >= BATCH:
            self.dst.execute("COMMIT")
            self._pending = 0
            if self.on_commit is not None:
                self.on_commit(self.spec.name, self._done)
            self.dst.execute("BEGIN IMMEDIATE")

    def ledger(self, table: str) -> dict[str, int]:
        led = self._ledger.get(table)
        if led is None:
            led = {
                str(k): int(v)
                for k, v in self.dst.execute(
                    "SELECT src_key, dst_rowid FROM pa_import_ledger WHERE app=? AND tbl=?",
                    (self.spec.name, table),
                )
            }
            self._ledger[table] = led
        return led

    def _copy_table(self, tab: Table) -> None:
        st = self.stats.setdefault(tab.name, TableStats())
        src_cols = [c for c in describe(self.src, tab.name).cols]
        cols = [c for c in src_cols if c in tab.cols]
        sel = ", ".join(f"{q(c)}, typeof({q(c)})" for c in cols)
        try:
            cur = self.src.execute(f"SELECT rowid, {sel} FROM {q(tab.name)} ORDER BY rowid")  # noqa: S608
        except sqlite3.OperationalError:  # WITHOUT ROWID
            cur = self.src.execute(f"SELECT NULL, {sel} FROM {q(tab.name)}")  # noqa: S608
        led = self.ledger(tab.name)
        for raw in cur:
            st.source += 1
            try:
                values = self._decode(cols, raw)
            except _Skip as s:
                st.skipped[s.reason] += 1
                continue
            key = self._src_key(tab, values, raw[0])
            if key in led:
                st.already += 1
                continue
            try:
                self._row(tab, key, values, st)
            except _Skip as s:
                st.skipped[s.reason] += 1

    @staticmethod
    def _decode(cols: list[str], raw: tuple[Any, ...]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for i, c in enumerate(cols):
            v, typ = raw[1 + 2 * i], raw[2 + 2 * i]
            if isinstance(v, bytes) and typ == b"text":
                try:
                    v = v.decode("utf-8")
                except UnicodeDecodeError:
                    raise _Skip("invalid text encoding in the old database") from None
            out[c] = v
        return out

    @staticmethod
    def _src_key(tab: Table, values: dict[str, Any], rowid: Any) -> str:
        if tab.int_pk is not None and isinstance(values.get(tab.int_pk), int):
            return str(values[tab.int_pk])
        if tab.pk:
            return json.dumps([values.get(c) for c in tab.pk], ensure_ascii=False, default=_blob)
        return f"rowid:{rowid}"

    def _parent_key(self, parent: str, to: str | None, v: Any) -> str | None:
        ptab = self.tables[parent]
        if ptab.int_pk is not None and to in (None, ptab.int_pk):
            return str(v)
        if ptab.pk == [to] or (to is None and ptab.pk):
            return json.dumps([v], ensure_ascii=False, default=_blob)
        return None

    def _lookup(self, parent: str, to: str | None, v: Any) -> tuple[bool, Any]:
        """(found, the value to store) for a source link value."""
        pkey = self._parent_key(parent, to, v)
        dst_rowid = None if pkey is None else self.ledger(parent).get(pkey)
        if dst_rowid is None:
            return False, None
        ptab = self.tables[parent]
        col = to or (ptab.pk[0] if ptab.pk else None)
        if col is None or col == ptab.int_pk:
            return True, dst_rowid
        ck = (parent, col, dst_rowid)
        if ck not in self._dstval:
            row = self.dst.execute(f"SELECT {q(col)} FROM {q(parent)} WHERE rowid=?", (dst_rowid,)).fetchone()  # noqa: S608
            self._dstval[ck] = None if row is None else row[0]
        return True, self._dstval[ck]

    def _row(self, tab: Table, key: str, values: dict[str, Any], st: TableStats) -> None:
        values = transform(self.spec.name, tab.name, values)
        for t, c in self.spec.clear:
            if t == tab.name and values.get(c) is not None:
                values[c] = None
                st.links_cleared += 1
        fixups: list[tuple[str, str, str]] = []
        for col, ref in tab.refs.items():
            v = values.get(col)
            if v is None:
                continue
            if ref.kind == "gone":
                if tab.cols[col].notnull:
                    raise _Skip(f"links to {ref.parent}, which is not imported")
                values[col] = None
                st.links_cleared += 1
                continue
            parent, to = ref.parent, ref.to
            if ref.kind == "poly":
                parent = dict(ref.by_type).get(str(values.get(ref.type_col)), "")
                to = None
                if parent not in self.tables:
                    values[col] = None
                    st.links_cleared += 1
                    continue
            if ref.deferred:
                pk = self._parent_key(parent, to, v)
                if pk is not None:
                    fixups.append((col, parent, pk))
                values[col] = None
                continue
            found, newv = self._lookup(parent, to, v)
            if found:
                values[col] = newv
            elif ref.kind == "fk":
                raise _Skip(f"parent row not imported ({parent})")
            else:
                values[col] = None
                st.links_cleared += 1
        if tab.int_pk is not None:
            values.pop(tab.int_pk, None)
        decision: tuple[Any, Any] | None = None
        allowed = self.spec.start_status.get(tab.name)
        if allowed is not None and values.get("status") not in allowed:
            decision = (values.get("status"), values.get("decided_utc"))
            values["status"], values["decided_utc"] = "proposed", None
        cols = [c for c in values if c in tab.cols]
        sql = f"INSERT INTO {q(tab.name)}({', '.join(q(c) for c in cols)}) VALUES({', '.join('?' for _ in cols)})"  # noqa: S608
        self.dst.execute("SAVEPOINT r")
        try:
            rowid = int(self.dst.execute(sql, [values[c] for c in cols]).lastrowid or 0)
            if decision is not None:
                self.dst.execute(
                    f"UPDATE {q(tab.name)} SET status=?, decided_utc=? WHERE rowid=?",  # noqa: S608
                    (decision[0], decision[1], rowid),
                )
            self._record(tab.name, key, rowid, adopted=False, fp=fingerprint(self.dst, tab.name, rowid))
            for col, parent, pk in fixups:
                self.dst.execute(
                    "INSERT INTO pa_import_fixups(run_id, app, tbl, dst_rowid, col, parent, parent_key) VALUES(?,?,?,?,?,?,?)",
                    (self.run_id, self.spec.name, tab.name, rowid, col, parent, pk),
                )
            self.dst.execute("RELEASE r")
        except sqlite3.IntegrityError as exc:
            self.dst.execute("ROLLBACK TO r")
            self.dst.execute("RELEASE r")
            self.ledger(tab.name).pop(key, None)
            existing = self._existing(tab, str(exc), values)
            if existing is None:
                raise _Skip(reason(exc)) from None
            self._record(tab.name, key, existing, adopted=True)
            st.matched += 1
            self._tick()
            return
        st.imported += 1
        self._tick()

    def _record(self, table: str, key: str, rowid: int, *, adopted: bool, fp: str | None = None) -> None:
        self.dst.execute(
            "INSERT INTO pa_import_ledger(run_id, app, tbl, src_key, dst_rowid, adopted, fp, created_utc) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (self.run_id, self.spec.name, table, key, rowid, int(adopted), fp, self.now),
        )
        self.ledger(table)[key] = rowid

    def _existing(self, tab: Table, msg: str, values: dict[str, Any]) -> int | None:
        """The suite's row with the same natural key, when the refusal was a UNIQUE conflict on plain columns."""
        m = _UNIQUE.search(msg)
        if not m:
            return None
        cols = [part.strip().split(".")[-1] for part in m.group(1).split(",")]
        if not cols or any(c not in values or values[c] is None for c in cols):
            return None
        where = " AND ".join(f"{q(c)}=?" for c in cols)
        row = self.dst.execute(
            f"SELECT rowid FROM {q(tab.name)} WHERE {where} LIMIT 1",  # noqa: S608
            [values[c] for c in cols],
        ).fetchone()
        return None if row is None else int(row[0])

    def _fixups(self) -> None:
        """Fill the links that closed a cycle. A fix-up whose parent is not imported (yet) stays for a later run."""
        rows = self.dst.execute(
            "SELECT id, tbl, dst_rowid, col, parent, parent_key FROM pa_import_fixups WHERE app=? ORDER BY id",
            (self.spec.name,),
        ).fetchall()
        for fid, tbl, dst_rowid, col, parent, pkey in rows:
            tbl, col, parent = str(tbl), str(col), str(parent)
            tab = self.tables.get(tbl)
            target = self.ledger(parent).get(str(pkey)) if tab is not None and parent in self.tables else None
            if tab is None or target is None:
                self.stats.setdefault(tbl, TableStats()).links_cleared += 1
                continue
            pt = self.tables[parent]
            ref = tab.refs.get(col)
            to = ref.to if ref is not None else None
            val: Any = target
            if to not in (None, pt.int_pk):
                val = self.dst.execute(
                    f"SELECT {q(str(to))} FROM {q(parent)} WHERE rowid=?",  # noqa: S608
                    (target,),
                ).fetchone()[0]
            self.dst.execute(f"UPDATE {q(tbl)} SET {q(col)}=? WHERE rowid=?", (val, dst_rowid))  # noqa: S608
            self.dst.execute(
                "UPDATE pa_import_ledger SET fp=? WHERE app=? AND tbl=? AND dst_rowid=? AND adopted=0",
                (fingerprint(self.dst, tbl, int(dst_rowid)), self.spec.name, tbl, dst_rowid),
            )
            self.dst.execute("DELETE FROM pa_import_fixups WHERE id=?", (fid,))

    # ------------------------------------------------------------------------------------------------ verify
    def _ledger_count(self) -> int:
        return int(
            self.dst.execute(
                "SELECT count(*) FROM pa_import_ledger WHERE run_id=? AND app=? AND adopted=0",
                (self.run_id, self.spec.name),
            ).fetchone()[0]
        )

    def verify(self) -> dict[str, Any]:
        integrity = str(self.dst.execute("PRAGMA quick_check").fetchone()[0])
        fk_after = len(self.dst.execute("PRAGMA foreign_key_check").fetchall())
        mismatched = []
        for t in self.order:
            delta = self._dst_count(t) - self.counts_before.get(t, 0)
            if delta != self.stats.get(t, TableStats()).imported:
                mismatched.append(t)
        ledger_rows = self._ledger_count() - self.ledger_before
        imported = sum(s.imported for s in self.stats.values())
        return {
            "integrity": integrity,
            "foreign_key_violations": max(0, fk_after - self.fk_before),
            "counts_match": not mismatched and ledger_rows == imported,
            "tables_with_other_changes": mismatched,  # a running suite app may have written meanwhile
        }


def without_rowid(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()
    return bool(row and "WITHOUT ROWID" in " ".join(_s(row[0] or "").upper().split()))


def fingerprint(conn: sqlite3.Connection, table: str, rowid: int) -> str | None:
    """A hash of the row as the importer left it. Undo deletes a row only while it still matches: a row edited since,
    or a new row that reused a deleted row's rowid, is left alone. Kept in the same database as the row itself."""
    row = conn.execute(f"SELECT * FROM {q(table)} WHERE rowid=?", (rowid,)).fetchone()  # noqa: S608
    if row is None:
        return None
    return hashlib.sha256(json.dumps(list(row), ensure_ascii=False, default=_blob).encode()).hexdigest()


def _blob(v: Any) -> str:
    return v.hex() if isinstance(v, bytes) else str(v)


def reason(exc: BaseException) -> str:
    """A fixed, content-free reason: SQLite's constraint messages name the rule, never the values."""
    msg = " ".join(str(exc).split()).lower()
    return "suite rule: " + (msg[:120] if msg else type(exc).__name__)


# ---------------------------------------------------------------------------------------------------- categories
_CATEGORY_TEXT = {
    "rit_week_answers": "text",
    "rit_premortems": "decision",
    "rit_decisions": "decision",
    "rit_evenings": "text",
}


def transform(app: str, table: str, values: dict[str, Any]) -> dict[str, Any]:
    """Per-row rules that are not plain copies. Only the assistant has some: categories are kept (never downgraded)
    and text that has none is classified with security/content_category.py, exactly like new text in the suite."""
    if app != "personal-assistant":
        if (
            app == "momentum"
            and table == "proposals"
            and values.get("status") == "proposed"
            and values.get("target_id")
        ):
            raise _Skip("open proposal tied to a row of the old app: decide it there first")
        return values
    if table == "memories":
        if values.get("text_enc") is not None:
            raise _Skip(
                "sealed by the old install's vault key (unseal it there first; keys are never copied)"
            )
        values.pop("text_enc", None)
        # injection audit F5: the old install's word for "the user wrote this" is not proof. Until the user edits or
        # shares it on the Memory page, a turn that uses it asks before it writes.
        values["origin"] = "assistant"
        text = str(values.get("text") or "")
        if "category" in values:
            old = str(values["category"] or "general")
            new = cc.upgrade(old, text)
            values["category"] = new
            if new != old:
                values["classified"] = 1
        else:
            values["category"] = cc.classify(text) or "general"
            values["classified"] = 0 if cc.memory_category(text) is None else 1
    elif table == "messages":
        cats = decode_cats(values.get("categories")) if values.get("categories") else []
        found = cc.classify(str(values.get("content") or ""))
        values["categories"] = encode_cats([*cats, *([found] if found else [])])
    elif table in _CATEGORY_TEXT:
        values["category"] = cc.upgrade(
            str(values.get("category") or "general"), str(values.get(_CATEGORY_TEXT[table]) or "")
        )
    return values


# ---------------------------------------------------------------------------------------------------- undo
@dataclass(frozen=True)
class _Link:
    child: str
    col: str
    parent: str
    to: str | None
    type_col: str = ""
    type_val: str = ""


def _links(dst: sqlite3.Connection, spec: AppSpec) -> dict[str, list[_Link]]:
    """Every link INTO a table: declared foreign keys plus the undeclared and type-dependent links from apps.py."""
    tables = set(user_tables(dst))
    out: dict[str, list[_Link]] = {}
    for t in tables:
        for col, parent, to in fk_list(dst, t):
            out.setdefault(parent, []).append(_Link(t, col, parent, to))
    for (t, col), parent in spec.soft_refs.items():
        if t in tables and parent in tables:
            out.setdefault(parent, []).append(_Link(t, col, parent, None))
    for (t, col), (type_col, mapping) in spec.poly_refs.items():
        if t in tables:
            for type_val, parent in mapping.items():
                if parent in tables:
                    out.setdefault(parent, []).append(_Link(t, col, parent, None, type_col, type_val))
    return out


def _dependents(dst: sqlite3.Connection, tbl: str, rowid: int, links: list[_Link]) -> set[tuple[str, int]]:
    """(table, rowid) of every row that links to (tbl, rowid)."""
    out: set[tuple[str, int]] = set()
    for ln in links:
        to_col = ln.to
        if to_col is None:
            d = describe(dst, tbl)
            to_col = d.int_pk or (d.pk[0] if d.pk else None)
        if to_col is None:
            continue
        row = dst.execute(f"SELECT {q(to_col)} FROM {q(tbl)} WHERE rowid=?", (rowid,)).fetchone()  # noqa: S608
        if row is None or row[0] is None:
            continue
        sql = f"SELECT rowid FROM {q(ln.child)} WHERE {q(ln.col)}=?"  # noqa: S608
        args: list[Any] = [row[0]]
        if ln.type_col:
            sql += f" AND {q(ln.type_col)}=?"
            args.append(ln.type_val)
        out |= {(ln.child, int(r[0])) for r in dst.execute(sql, args)}
    return out


def undo(dst: sqlite3.Connection, spec: AppSpec, run_id: str) -> dict[str, Any]:
    """Delete the rows this run inserted. A row is kept (and stays in the ledger) when it changed since the import (or
    its rowid now holds another row), when anything outside the set being deleted links to it (declared, undeclared
    or type-dependent links), or when the suite forbids deleting it. Rows matched to the suite's own rows are never
    touched. The set is settled before anything is deleted, so no suite row is cascaded or left dangling."""
    app = spec.name
    rows = dst.execute(
        "SELECT seq, tbl, dst_rowid, adopted, fp FROM pa_import_ledger WHERE run_id=? AND app=? ORDER BY seq DESC",
        (run_id, app),
    ).fetchall()
    links = _links(dst, spec)
    kept: Counter[str] = Counter()
    why: Counter[str] = Counter()
    gone: list[int] = []
    cand: dict[tuple[str, int], int] = {}  # (table, rowid) -> ledger seq
    for seq, tbl, rowid, adopted, fp in rows:
        if adopted:
            gone.append(int(seq))
            continue
        now_fp = fingerprint(dst, str(tbl), int(rowid))
        if now_fp is None:
            gone.append(int(seq))  # already deleted in the suite
        elif fp is None or now_fp != fp:
            kept[str(tbl)] += 1
            why["changed since the import"] += 1
        else:
            cand[(str(tbl), int(rowid))] = int(seq)
    for _attempt in range(50):
        changed = True
        while changed:  # settle: drop every candidate something outside the set still links to
            changed = False
            for key in list(cand):
                if not _dependents(dst, key[0], key[1], links.get(key[0], [])) <= set(cand):
                    del cand[key]
                    kept[key[0]] += 1
                    why["newer rows in the suite link to it"] += 1
                    changed = True
        blocked = _delete_set(dst, cand, gone, run_id, app, done=not kept)
        if blocked is None:
            break
        del cand[blocked]
        kept[blocked[0]] += 1
        why["the suite does not allow deleting it"] += 1
    else:  # pragma: no cover - a pathological schema
        raise RuntimeError("undo could not settle; nothing was deleted")
    return {"removed": len(cand), "kept": dict(sorted(kept.items())), "kept_why": dict(sorted(why.items()))}


def _delete_set(
    dst: sqlite3.Connection,
    cand: dict[tuple[str, int], int],
    gone: list[int],
    run_id: str,
    app: str,
    *,
    done: bool,
) -> tuple[str, int] | None:
    """Delete the settled set in one transaction. Returns the row whose delete the suite refused (nothing committed)."""
    dst.execute("BEGIN IMMEDIATE")
    try:
        dst.execute("PRAGMA defer_foreign_keys=ON")  # links inside the set are checked once, at COMMIT
        for (tbl, rowid), seq in sorted(cand.items(), key=lambda kv: -kv[1]):
            try:
                dst.execute(f"DELETE FROM {q(tbl)} WHERE rowid=?", (rowid,))  # noqa: S608
            except sqlite3.IntegrityError:
                dst.execute("ROLLBACK")
                return (tbl, rowid)
            dst.execute("DELETE FROM pa_import_ledger WHERE seq=?", (seq,))
            # another run that matched its source row to this row must not keep pointing at it
            dst.execute(
                "DELETE FROM pa_import_ledger WHERE adopted=1 AND app=? AND tbl=? AND dst_rowid=?",
                (app, tbl, rowid),
            )
        for seq in gone:
            dst.execute("DELETE FROM pa_import_ledger WHERE seq=?", (seq,))
        dst.execute("DELETE FROM pa_import_fixups WHERE run_id=? AND app=?", (run_id, app))
        dst.execute(
            "UPDATE pa_import_runs SET status=? WHERE run_id=? AND app=?",
            ("undone" if done else "partly undone", run_id, app),
        )
        dst.execute("COMMIT")
    except BaseException:
        if dst.in_transaction:
            dst.execute("ROLLBACK")
        raise
    return None
