"""Ingest pipeline and full-text search over notes.

No symlink following; files must resolve under the configured root; > 20 MB skipped; unchanged files skipped.
pdf/docx are extracted in a child process (60 s timeout, 1 GB RLIMIT_AS where supported, nice 19).
Embeddings (fastembed) are NOT built yet: search is BM25 only (plan allows this as the default).
"""

from __future__ import annotations

import asyncio
import fnmatch
import hashlib
import os
import re
import resource
import sqlite3
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

from personal_assistant.contracts.services import DocSource, IngestStatus
from personal_assistant.data.db import audit, now, worker_connection, write_tx
from personal_assistant.memory.store import fts_query

MAX_FILE = 20 * 1024 * 1024
CHUNK_CHARS = 3200  # about 800 tokens
OVERLAP_CHARS = 400  # about 100 tokens
KINDS = {".md": "md", ".txt": "txt", ".pdf": "pdf", ".docx": "docx"}
BM25_THRESHOLD = -1.5  # FTS5 bm25 is negative; lower is better. UNVERIFIED tuning.


def _limits() -> None:
    os.nice(19)
    try:
        resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    except (ValueError, OSError):  # macOS may not honour RLIMIT_AS; the timeout is the guard there
        pass


def extract_text(kind: str, path: Path, timeout: float = 60.0) -> str:
    proc = subprocess.run(  # noqa: S603 - fixed argument list
        [sys.executable, "-I", str(Path(__file__).with_name("extract.py")), kind, str(path)],
        capture_output=True,
        timeout=timeout,
        preexec_fn=_limits,
        check=False,
        env={"PATH": os.environ.get("PATH", "")},
    )
    if proc.returncode != 0:
        raise ValueError("extraction failed")
    return proc.stdout.decode("utf-8", errors="replace")


_HEADING = re.compile(r"^(#{1,6})\s+(.+)$", re.M)


def chunk_text(text: str, kind: str) -> list[tuple[str | None, str, int, int]]:
    """Return (heading, text, start, end). Splits along markdown headings, then by size with overlap."""
    sections: list[tuple[str | None, int, int]] = []
    if kind == "md":
        marks = list(_HEADING.finditer(text))
        if marks:
            if marks[0].start() > 0:
                sections.append((None, 0, marks[0].start()))
            for i, m in enumerate(marks):
                end = marks[i + 1].start() if i + 1 < len(marks) else len(text)
                sections.append((m.group(2).strip(), m.start(), end))
    if not sections:
        sections = [(None, 0, len(text))]
    out: list[tuple[str | None, str, int, int]] = []
    for heading, s, e in sections:
        pos = s
        while pos < e:
            end = min(e, pos + CHUNK_CHARS)
            piece = text[pos:end].strip()
            if piece:
                out.append((heading, piece, pos, end))
            if end >= e:
                break
            pos = end - OVERLAP_CHARS
    return out


_SYSTEM_DIRS = (
    "/etc",
    "/proc",
    "/sys",
    "/dev",
    "/root",
    "/boot",
    "/run",
    "/var/lib",
    "/var/log",
    "/var/run",
    "/var/spool",
    "/usr",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/srv/ssh",
)
_CREDENTIAL_DIRS = (
    ".ssh",
    ".gnupg",
    ".aws",
    ".kube",
    ".docker",
    ".azure",
    ".config/gcloud",
    ".password-store",
    ".netrc.d",
)


def forbidden_source(real: Path) -> str | None:
    """A reason when `real` (already resolved) is a system or credential location that must not be indexed, else None."""
    if real == Path(real.anchor):
        return "system folder"
    for d in _SYSTEM_DIRS:
        if real == Path(d) or Path(d) in real.parents:
            return "system folder"
    home = Path.home().resolve()
    for d in _CREDENTIAL_DIRS:
        base = home / d
        if real == base or base in real.parents:
            return "credential folder"
    return None


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Ingestor:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self._scan_lock = threading.Lock()

    def _source(self, sid: int) -> sqlite3.Row:
        r: sqlite3.Row | None = self.conn.execute("SELECT * FROM doc_sources WHERE id=?", (sid,)).fetchone()
        if r is None:
            raise KeyError(sid)
        return r

    def _files(self, root: Path, globs: list[str]) -> list[Path]:
        found: list[Path] = []
        real_root = root.resolve()
        for dirpath, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = [d for d in dirs if not d.startswith(".") and not (Path(dirpath) / d).is_symlink()]
            for f in files:
                p = Path(dirpath) / f
                if (
                    p.is_symlink()
                    or not any(fnmatch.fnmatch(f, g) for g in globs)
                    or p.suffix.lower() not in KINDS
                ):
                    continue
                try:
                    if not p.resolve().is_relative_to(real_root):
                        continue
                except OSError:
                    continue
                found.append(p)
        return sorted(found)

    def scan(self, sid: int) -> IngestStatus:
        """Runs in a worker thread, on its own connection. One scan at a time; each document is written whole or not at
        all, so a scan in another process (`pa ingest`) cannot leave doubled or missing chunks either."""
        with self._scan_lock, worker_connection(self.conn) as conn:
            self._scan(conn, sid)
        return self.status(sid)

    def _scan(self, conn: sqlite3.Connection, sid: int) -> None:
        src = self._source(sid)
        root = Path(src["path"])
        if not root.is_dir():
            raise ValueError("folder not found")
        globs = [g.strip() for g in src["globs"].split(",") if g.strip()]
        seen: set[str] = set()
        skipped = errors = 0
        for p in self._files(root, globs):
            rel = str(p.relative_to(root))
            seen.add(rel)
            st = p.stat()
            kind = KINDS[p.suffix.lower()]
            if st.st_size > MAX_FILE:
                self._doc(conn, sid, rel, "", st, kind, "skipped", "file over 20 MB")
                skipped += 1
                continue
            sha = _sha(p)
            old = conn.execute(
                "SELECT sha256, mtime FROM documents WHERE source_id=? AND relpath=?", (sid, rel)
            ).fetchone()
            if old and old["sha256"] == sha and old["mtime"] == int(st.st_mtime):
                continue
            try:
                text = (
                    extract_text(kind, p)
                    if kind in {"pdf", "docx"}
                    else p.read_bytes().decode("utf-8", errors="replace")
                )
            except (ValueError, subprocess.TimeoutExpired, OSError):
                self._doc(conn, sid, rel, sha, st, kind, "error", "extraction failed or timed out")
                errors += 1
                continue
            if not text.strip():
                msg = "no text (OCR not supported)" if kind == "pdf" else "empty file"
                self._doc(conn, sid, rel, sha, st, kind, "skipped", msg)
                skipped += 1
                continue
            title = next((m.group(2) for m in _HEADING.finditer(text)), None) if kind == "md" else None
            pieces = chunk_text(text, kind)
            with write_tx(conn):
                did = self._doc(conn, sid, rel, sha, st, kind, "ok", None, title or p.stem)
                conn.execute("DELETE FROM chunks WHERE document_id=?", (did,))
                conn.executemany(
                    "INSERT INTO chunks(document_id,ord,heading,text,char_start,char_end,token_est) VALUES(?,?,?,?,?,?,?)",
                    [(did, i, h, t, a, b, max(1, len(t) // 4)) for i, (h, t, a, b) in enumerate(pieces)],
                )
        with write_tx(conn):
            for r in conn.execute("SELECT id, relpath FROM documents WHERE source_id=?", (sid,)).fetchall():
                if r["relpath"] not in seen:
                    conn.execute("DELETE FROM documents WHERE id=?", (r["id"],))
            conn.execute("UPDATE doc_sources SET last_scan_utc=? WHERE id=?", (now(), sid))
            audit(conn, "user", "ingest.scan", outcome="ok", detail={"count": len(seen)})

    def _doc(
        self,
        conn: sqlite3.Connection,
        sid: int,
        rel: str,
        sha: str,
        st: os.stat_result,
        kind: str,
        status: str,
        error: str | None,
        title: str | None = None,
    ) -> int:
        conn.execute(
            "INSERT INTO documents(source_id,relpath,sha256,size,mtime,kind,title,status,error,ingested_utc) VALUES(?,?,?,?,?,?,?,?,?,?) "
            "ON CONFLICT(source_id,relpath) DO UPDATE SET sha256=excluded.sha256,size=excluded.size,mtime=excluded.mtime,"
            "kind=excluded.kind,title=excluded.title,status=excluded.status,error=excluded.error,ingested_utc=excluded.ingested_utc",
            (sid, rel, sha, st.st_size, int(st.st_mtime), kind, title, status, error, now()),
        )
        return int(
            conn.execute("SELECT id FROM documents WHERE source_id=? AND relpath=?", (sid, rel)).fetchone()[
                "id"
            ]
        )

    def status(self, sid: int | None = None) -> IngestStatus:
        w, args = ("WHERE d.source_id=?", (sid,)) if sid is not None else ("", ())
        docs = self.conn.execute(
            f"SELECT COUNT(*) FROM documents d {w} {'AND' if w else 'WHERE'} d.status='ok'", args
        ).fetchone()[0]  # noqa: S608
        chunks = self.conn.execute(
            f"SELECT COUNT(*) FROM chunks c JOIN documents d ON d.id=c.document_id {w}", args
        ).fetchone()[0]  # noqa: S608
        skipped = self.conn.execute(
            f"SELECT COUNT(*) FROM documents d {w} {'AND' if w else 'WHERE'} d.status='skipped'", args
        ).fetchone()[0]  # noqa: S608
        errs = self.conn.execute(
            f"SELECT COUNT(*) FROM documents d {w} {'AND' if w else 'WHERE'} d.status='error'", args
        ).fetchone()[0]  # noqa: S608
        last = (
            self.conn.execute("SELECT last_scan_utc FROM doc_sources WHERE id=?", (sid,)).fetchone()
            if sid is not None
            else None
        )
        return IngestStatus(
            source_id=sid,
            documents=docs,
            chunks=chunks,
            skipped=skipped,
            errors=errs,
            last_scan_utc=last[0] if last else None,
        )


class NotesSearch:
    """BM25 search over enabled sources; `passages` honours share_with_llm and a relevance threshold."""

    def __init__(self, conn: sqlite3.Connection, semantic: Any = None) -> None:
        self.conn = conn
        self.semantic = semantic  # data.embed.SemanticIndex (opt-in) or None

    def _by_ids(self, ids: list[int]) -> dict[int, dict[str, Any]]:
        if not ids:
            return {}
        marks = ",".join("?" * len(ids))
        rows = self.conn.execute(
            "SELECT c.id AS chunk_id, d.relpath AS relpath, s.path AS source, c.heading AS heading, c.text AS text "
            "FROM chunks c JOIN documents d ON d.id=c.document_id JOIN doc_sources s ON s.id=d.source_id "
            f"WHERE c.id IN ({marks})",  # noqa: S608 - only placeholders are interpolated
            ids,
        ).fetchall()
        return {r["chunk_id"]: dict(r) for r in rows}

    def ranked(self, query: str, limit: int, shared_only: bool) -> tuple[str, list[dict[str, Any]]]:
        """(mode, hits) with RRF scores; mode is "hybrid" when embeddings are on and working, else "bm25"."""
        from personal_assistant.data.embed import POOL, rrf

        bm = [h["chunk_id"] for h in self._query(query, POOL, shared_only)]
        vec: list[int] = []
        mode = "bm25"
        if self.semantic is not None and self.semantic.embedder() is not None:
            vec = self.semantic.vector_hits(query, POOL, shared_only)
            mode = "hybrid"
        fused = rrf([bm, vec] if vec else [bm])[:limit]
        rows = self._by_ids([cid for cid, _ in fused])
        return mode, [{**rows[cid], "score": round(sc, 5)} for cid, sc in fused if cid in rows]

    def _query(self, query: str, limit: int, shared_only: bool) -> list[dict[str, Any]]:
        q = fts_query(query)
        if not q:
            return []
        extra = " AND s.share_with_llm=1" if shared_only else ""
        rows = self.conn.execute(
            "SELECT c.id AS chunk_id, d.relpath AS relpath, s.path AS source, c.heading AS heading, c.text AS text, bm25(chunks_fts) AS score "
            "FROM chunks_fts JOIN chunks c ON c.id=chunks_fts.rowid JOIN documents d ON d.id=c.document_id "
            f"JOIN doc_sources s ON s.id=d.source_id WHERE chunks_fts MATCH ? AND s.enabled=1{extra} ORDER BY score LIMIT ?",  # noqa: S608
            (q, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    async def search(self, query: str, limit: int = 5, shared_only: bool = False) -> list[dict[str, Any]]:
        if self.semantic is not None and self.semantic.enabled():
            import asyncio

            _mode, hits = await asyncio.to_thread(self.ranked, query, limit, shared_only)
            return [{**h, "text": h["text"][:600]} for h in hits]
        return [{**h, "text": h["text"][:600]} for h in self._query(query, limit, shared_only=shared_only)]

    async def passages(self, text: str, limit: int = 5, budget_chars: int = 6000) -> list[dict[str, Any]]:
        out, used = [], 0
        for h in self._query(text, limit, shared_only=True):
            if h["score"] > BM25_THRESHOLD or used + len(h["text"]) > budget_chars:
                continue
            used += len(h["text"])
            out.append(h)
        return out

    async def read(self, chunk_id: int, shared_only: bool = False) -> dict[str, Any] | None:
        r = self.conn.execute(
            "SELECT c.id AS chunk_id, d.relpath AS relpath, s.path AS source, c.heading AS heading, c.text AS text FROM chunks c "
            "JOIN documents d ON d.id=c.document_id JOIN doc_sources s ON s.id=d.source_id WHERE c.id=? AND s.enabled=1"
            + (" AND s.share_with_llm=1" if shared_only else ""),
            (chunk_id,),
        ).fetchone()
        return dict(r) if r else None


def _src(r: sqlite3.Row) -> DocSource:
    return DocSource(
        id=r["id"],
        path=r["path"],
        globs=r["globs"],
        enabled=bool(r["enabled"]),
        share_with_llm=bool(r["share_with_llm"]),
        last_scan_utc=r["last_scan_utc"],
    )


class IngestServiceImpl:
    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self.ingestor = Ingestor(conn)

    async def list_sources(self) -> list[DocSource]:
        return [_src(r) for r in self.conn.execute("SELECT * FROM doc_sources ORDER BY id")]

    async def add_source(self, path: str, *, globs: str | None = None) -> DocSource:
        p = Path(path).expanduser()
        if p.is_symlink():
            raise ValueError("path must be an existing folder (not a symlink)")
        real = p.resolve()
        why = forbidden_source(real)
        if why:
            raise ValueError(f"that folder is not allowed as a notes source ({why})")
        if not p.is_dir():
            raise ValueError("path must be an existing folder (not a symlink)")
        # a new source is NOT shared with the model until the user turns it on (PATCH share_with_llm)
        self.conn.execute(
            "INSERT OR IGNORE INTO doc_sources(path, globs, share_with_llm) VALUES(?,?,0)",
            (str(real), globs or "*.md,*.txt,*.pdf,*.docx"),
        )
        audit(self.conn, "user", "ingest.add_source", outcome="ok")
        return _src(self.conn.execute("SELECT * FROM doc_sources WHERE path=?", (str(real),)).fetchone())

    async def update_source(
        self, source_id: int, *, enabled: bool | None = None, share_with_llm: bool | None = None
    ) -> DocSource:
        r = self.conn.execute("SELECT * FROM doc_sources WHERE id=?", (source_id,)).fetchone()
        if r is None:
            raise KeyError(source_id)
        from personal_assistant.memory.private_notes import is_private_source

        if share_with_llm and is_private_source(str(r["path"])):  # private notes never reach a model
            raise ValueError("private health and relationship notes are never shared with the model")
        self.conn.execute(
            "UPDATE doc_sources SET enabled=?, share_with_llm=? WHERE id=?",
            (
                int(enabled) if enabled is not None else r["enabled"],
                int(share_with_llm) if share_with_llm is not None else r["share_with_llm"],
                source_id,
            ),
        )
        return _src(self.conn.execute("SELECT * FROM doc_sources WHERE id=?", (source_id,)).fetchone())

    async def scan(self, source_id: int) -> IngestStatus:
        return await asyncio.to_thread(self._scan_thread, source_id)

    def _scan_thread(self, source_id: int) -> IngestStatus:
        return self.ingestor.scan(source_id)

    async def status(self) -> list[IngestStatus]:
        return [
            self.ingestor.status(r["id"]) for r in self.conn.execute("SELECT id FROM doc_sources ORDER BY id")
        ]
