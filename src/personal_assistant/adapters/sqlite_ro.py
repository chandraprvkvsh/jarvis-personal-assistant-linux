"""Read-only access to a sibling app's SQLite database, with per-metric degradation.

Rules: open only `file:<path>?mode=ro` plus `PRAGMA query_only=1`; never `immutable=1`; never write;
only fixed SELECTs on allowlisted tables and columns; always check columns with `PRAGMA table_info` first. A problem
makes the affected metric "unavailable" with a reason; it never raises into the page.
"""

from __future__ import annotations

import sqlite3
import urllib.parse
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

__all__ = ["Metric", "SourceDb", "SourceStatus", "Unavailable", "guarded", "open_ro"]

BUSY_MS = 1500


class Unavailable(Exception):
    """A source or metric cannot be read. The message is shown to the user and must not hold secrets."""


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    value: int | None
    target: int | None
    source: str
    reason: str | None = None
    days: tuple[str, ...] = ()
    """Distinct local dates behind a count (used to merge vitalis gym days with manually logged ones)."""

    @property
    def available(self) -> bool:
        return self.value is not None

    @property
    def status(self) -> str:
        if not self.available:
            return f"unavailable: {self.reason or 'unknown'}"
        return f"ok (partial: {self.reason})" if self.reason else "ok"


@dataclass(frozen=True)
class SourceStatus:
    name: str
    ok: bool
    reason: str | None = None
    user_version: int | None = None
    expected_version: int | None = None
    path: str | None = None

    @property
    def warning(self) -> str | None:
        if (
            self.user_version is not None
            and self.expected_version is not None
            and self.user_version != self.expected_version
        ):
            return f"{self.name} schema version is {self.user_version}, expected {self.expected_version}"
        return None


def check_path(path: Path | None, home: Path | None = None) -> Path:
    """A source path must be a regular file (not a symlink) that resolves under $HOME."""
    if path is None:
        raise Unavailable("no database path configured")
    base = (home or Path.home()).resolve()
    if path.is_symlink():
        raise Unavailable("database path is a symlink; refusing")
    try:
        real = path.resolve(strict=True)
    except OSError:
        raise Unavailable("database file not found") from None
    if not real.is_file():
        raise Unavailable("database path is not a regular file")
    if not real.is_relative_to(base):
        raise Unavailable("database path is outside the home directory")
    return real


def open_ro(path: Path | None, home: Path | None = None) -> sqlite3.Connection:
    real = check_path(path, home)
    uri = "file:" + urllib.parse.quote(str(real)) + "?mode=ro"
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=BUSY_MS / 1000, isolation_level=None)
        conn.execute(f"PRAGMA busy_timeout={BUSY_MS}")
        conn.execute("PRAGMA query_only=1")
        conn.execute("SELECT 1 FROM sqlite_master LIMIT 1")
    except sqlite3.Error as exc:
        raise Unavailable(f"cannot open read-only: {_short(exc)}") from None
    conn.row_factory = sqlite3.Row
    return conn


def _short(exc: Exception) -> str:
    return str(exc).splitlines()[0][:120] if str(exc) else type(exc).__name__


class SourceDb:
    """An open read-only connection plus an allowlist of tables and columns this app may touch."""

    def __init__(self, conn: sqlite3.Connection, allowed: Mapping[str, frozenset[str]]) -> None:
        self.conn = conn
        self.allowed = allowed

    @property
    def user_version(self) -> int:
        return int(self.conn.execute("PRAGMA user_version").fetchone()[0])

    def require(self, table: str, columns: set[str] | frozenset[str]) -> None:
        """Raise Unavailable unless `table` exists with every column. Only allowlisted names are accepted."""
        permitted = self.allowed.get(table)
        if permitted is None or not columns <= permitted:
            raise Unavailable(f"internal: {table} columns are not allowlisted")
        have = {str(r["name"]) for r in self.conn.execute(f"PRAGMA table_info({table})")}  # noqa: S608
        if not have:
            raise Unavailable(f"table {table} is missing")
        missing = sorted(columns - have)
        if missing:
            raise Unavailable(f"{table} has no column {', '.join(missing)}")

    def rows(self, sql: str, params: tuple[object, ...] = ()) -> list[sqlite3.Row]:
        try:
            return self.conn.execute(sql, params).fetchall()
        except sqlite3.Error as exc:
            raise Unavailable(f"query failed: {_short(exc)}") from None

    def close(self) -> None:
        self.conn.close()


def guarded(key: str, label: str, source: str, target: int | None, fn: Callable[[], int]) -> Metric:
    """Run one metric; any source problem becomes an unavailable metric."""
    try:
        return Metric(key, label, fn(), target, source)
    except Unavailable as exc:
        return Metric(key, label, None, target, source, str(exc))
    except (sqlite3.Error, ValueError, KeyError, TypeError) as exc:
        return Metric(key, label, None, target, source, f"unreadable: {type(exc).__name__}")
