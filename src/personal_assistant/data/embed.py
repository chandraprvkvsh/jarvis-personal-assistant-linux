"""Opt-in semantic search: fastembed embeddings stored in `chunk_vectors`, cosine in NumPy, fused with BM25 by RRF.

Nothing here runs unless the user enables it. A missing fastembed package, a missing model or any runtime error
leaves search working on BM25 alone (status() says why). Indexing runs on demand (`pa embed`, POST /api/v1/search/index)
on 2 threads, never in a background loop (thermal budget).

The model is the pinned `bge-small-en` entry of models.toml: only `pa embed --index` (or `pa models fetch bge-small-en`)
downloads it, and it is loaded from that folder only while every file matches its sha256. fastembed downloads nothing.
"""

from __future__ import annotations

import asyncio
import importlib.util
import sqlite3
from collections.abc import Callable
from typing import Any, Protocol

import httpx
import numpy as np

from personal_assistant.data.db import worker_connection, write_tx
from personal_assistant.voice import models as mm

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
MODEL_PINS = {DEFAULT_MODEL: "bge-small-en"}  # fastembed name -> models.toml entry
RRF_K = 60
POOL = 30
BATCH = 16


class Embedder(Protocol):
    model: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


def pinned_spec(model: str = DEFAULT_MODEL) -> mm.ModelSpec:
    """The models.toml entry for `model`. A model with no pin is refused."""
    spec = mm.load_manifest().get(MODEL_PINS.get(model, ""))
    if spec is None or not spec.pinned:
        raise mm.ModelError(f"embedding model {model!r} is not pinned in models.toml")
    return spec


def fetch_model(progress: Callable[[str], None] | None = None) -> None:
    """Download the pinned model if it is missing or bad. Raises RuntimeError with a plain reason."""
    if importlib.util.find_spec("fastembed") is None:
        raise RuntimeError("fastembed is not installed (pip install 'personal-assistant[embed]')")
    try:
        mm.fetch(pinned_spec(), progress=progress)
    except (httpx.HTTPError, OSError) as exc:
        raise RuntimeError(f"embedding model download failed: {type(exc).__name__}") from exc


class FastEmbedder:
    """fastembed wrapper; construction raises RuntimeError with a plain reason when it cannot work."""

    def __init__(self, model: str = DEFAULT_MODEL) -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise RuntimeError(
                "fastembed is not installed (pip install 'personal-assistant[embed]')"
            ) from exc
        folder = mm.path_for(pinned_spec(model))  # ModelError (a RuntimeError) names the fetch command
        try:
            self._m = TextEmbedding(model_name=model, threads=2, specific_model_path=str(folder))
        except Exception as exc:  # onnx failure
            raise RuntimeError(f"embedding model unavailable: {type(exc).__name__}") from exc
        self.model = model

    def embed(self, texts: list[str]) -> np.ndarray:
        arr: np.ndarray = np.asarray(list(self._m.embed(texts)), dtype=np.float32)
        return arr


def _unit(m: np.ndarray) -> np.ndarray:
    m = np.atleast_2d(m).astype(np.float32)
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    out: np.ndarray = m / n
    return out


class SemanticIndex:
    def __init__(self, conn: sqlite3.Connection, factory: Any = FastEmbedder) -> None:
        self.conn = conn
        self.factory = factory
        self._emb: Embedder | None = None
        self.reason: str | None = None

    # ---- settings
    def enabled(self) -> bool:
        r = self.conn.execute("SELECT value_json FROM settings WHERE key='semantic_enabled'").fetchone()
        return bool(r and r["value_json"] == "true")

    def set_enabled(self, on: bool) -> None:
        self.conn.execute(
            "INSERT INTO settings(key,value_json,updated_utc) VALUES('semantic_enabled',?,strftime('%s','now')) "
            "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json, updated_utc=excluded.updated_utc",
            ("true" if on else "false",),
        )
        if not on:
            self._emb = None

    def embedder(self) -> Embedder | None:
        """The embedder when enabled and loadable, else None (with `reason`)."""
        if not self.enabled():
            self.reason = "semantic search is off"
            return None
        if self._emb is None:
            try:
                self._emb = self.factory()
                self.reason = None
            except Exception as exc:
                self.reason = str(exc)[:160]
                return None
        return self._emb

    def status(self) -> dict[str, Any]:
        emb = self.embedder() if self.enabled() else None
        total = int(self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])
        done = int(self.conn.execute("SELECT COUNT(*) FROM chunk_vectors").fetchone()[0])
        return {
            "enabled": self.enabled(),
            "available": emb is not None,
            "model": getattr(emb, "model", None),
            "indexed": done,
            "chunks": total,
            "reason": self.reason,
        }

    # ---- indexing
    def index_pending(self, limit: int = 2000) -> int:
        emb = self.embedder()
        if emb is None:
            return 0
        with worker_connection(self.conn) as conn:
            return self._index(conn, emb, limit)

    def _index(self, conn: sqlite3.Connection, emb: Embedder, limit: int) -> int:
        rows = conn.execute(
            "SELECT c.id, COALESCE(c.heading,'') || '\n' || c.text AS t FROM chunks c "
            "LEFT JOIN chunk_vectors v ON v.chunk_id=c.id AND v.model=? WHERE v.chunk_id IS NULL LIMIT ?",
            (emb.model, limit),
        ).fetchall()
        n = 0
        for i in range(0, len(rows), BATCH):
            batch = rows[i : i + BATCH]
            vecs = _unit(emb.embed([r["t"][:2000] for r in batch]))
            with write_tx(conn):
                for r, v in zip(batch, vecs, strict=True):
                    # a scan may have removed the chunk, or given its id to new text, while the model was running
                    n += conn.execute(
                        "INSERT OR REPLACE INTO chunk_vectors(chunk_id,model,dim,vec) SELECT id,?,?,? FROM chunks "
                        "WHERE id=? AND COALESCE(heading,'') || '\n' || text = ?",
                        (emb.model, int(v.shape[0]), v.astype(np.float32).tobytes(), r["id"], r["t"]),
                    ).rowcount
        return n

    async def index_async(self, limit: int = 2000) -> int:
        return await asyncio.to_thread(self.index_pending, limit)

    # ---- search
    def vector_hits(self, query: str, pool: int, shared_only: bool) -> list[int]:
        emb = self.embedder()
        if emb is None:
            return []
        try:
            q = _unit(emb.embed([query]))[0]
        except Exception as exc:
            self.reason = f"embedding failed: {type(exc).__name__}"
            return []
        rows = self.conn.execute(
            "SELECT v.chunk_id, v.vec, v.dim FROM chunk_vectors v JOIN chunks c ON c.id=v.chunk_id "
            "JOIN documents d ON d.id=c.document_id JOIN doc_sources s ON s.id=d.source_id "
            "WHERE v.model=? AND s.enabled=1" + (" AND s.share_with_llm=1" if shared_only else ""),
            (emb.model,),
        ).fetchall()
        if not rows:
            return []
        mat = np.vstack([np.frombuffer(r["vec"], dtype=np.float32) for r in rows if r["dim"] == q.shape[0]])
        ids = [r["chunk_id"] for r in rows if r["dim"] == q.shape[0]]
        sims = mat @ q
        order = np.argsort(-sims)[:pool]
        return [int(ids[i]) for i in order if sims[i] > 0.15]


def rrf(lists: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal rank fusion over ranked id lists. Returns [(id, score)] best first."""
    score: dict[int, float] = {}
    for lst in lists:
        for rank, cid in enumerate(lst):
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + rank + 1)
    return sorted(score.items(), key=lambda kv: -kv[1])
