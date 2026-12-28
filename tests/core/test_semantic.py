import hashlib
import importlib.machinery
import sys
import types
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from personal_assistant.app import create_app
from personal_assistant.data.embed import FastEmbedder, fetch_model, pinned_spec, rrf
from personal_assistant.data.ingest import IngestServiceImpl
from personal_assistant.voice import models as mm

from .helpers import FakeModel, make_runtime, text_chunks
from .test_api_auth import ORIGIN, login

pytestmark = pytest.mark.anyio

SYN = {
    "car": "vehicle",
    "automobile": "vehicle",
    "vehicle": "vehicle",
    "cost": "price",
    "price": "price",
    "fee": "price",
}


class FakeEmbedder:
    """Bag of concept-hashes: synonyms land in the same dimension, so semantic hits differ from keyword hits."""

    model = "fake-8"

    def embed(self, texts):
        out = np.zeros((len(texts), 64), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                w = w.strip(".,?!")
                c = SYN.get(w, w)
                out[i, int(hashlib.md5(c.encode()).hexdigest(), 16) % 64] += 1.0  # noqa: S324
        return out


async def _setup(tmp_path, factory=FakeEmbedder):
    d = tmp_path / "n"
    d.mkdir()
    for i in range(6):
        (d / f"filler{i}.md").write_text(
            f"# Filler {i}\nHiring plans and office travel schedule item {i} for the team.\n"
        )
    (d / "fleet.md").write_text("# Fleet\nThe automobile purchase fee was approved by finance.\n")
    (d / "kw.md").write_text("# Keyword\nA car appears here only in passing next to the word garden.\n")
    rt = make_runtime(tmp_path, FakeModel(text_chunks("hi")))
    rt.semantic.factory = factory
    ing = IngestServiceImpl(rt.conn)
    await ing.scan((await ing.add_source(str(d))).id)
    return rt


def test_rrf_orders_by_agreement():
    out = rrf([[1, 2, 3], [3, 1, 4]])
    assert [i for i, _ in out][:2] == [1, 3] and {i for i, _ in out} == {1, 2, 3, 4}


async def test_bm25_only_when_off(tmp_path):
    rt = await _setup(tmp_path)
    mode, hits = rt.env.notes.ranked("car", 5, False)
    assert mode == "bm25" and hits and hits[0]["relpath"] == "kw.md"
    assert rt.semantic.status()["enabled"] is False


async def test_hybrid_finds_synonym_match(tmp_path):
    rt = await _setup(tmp_path)
    rt.semantic.set_enabled(True)
    assert rt.semantic.index_pending() >= 8
    assert rt.semantic.status()["indexed"] == rt.semantic.status()["chunks"]
    mode, hits = rt.env.notes.ranked("car price", 5, False)
    assert mode == "hybrid"
    docs = [h["relpath"] for h in hits]
    assert "fleet.md" in docs  # no shared keyword, found by meaning
    again = rt.semantic.index_pending()
    assert again == 0  # idempotent


async def test_unavailable_embedder_falls_back_gracefully(tmp_path):
    def broken():
        raise RuntimeError("fastembed is not installed")

    rt = await _setup(tmp_path, factory=broken)
    rt.semantic.set_enabled(True)
    st = rt.semantic.status()
    assert st["enabled"] and not st["available"] and "not installed" in st["reason"]
    mode, hits = rt.env.notes.ranked("car", 5, False)
    assert mode == "bm25" and hits
    assert rt.semantic.index_pending() == 0
    assert await rt.env.notes.search("car", limit=3)  # tool path still works


def test_fastembed_missing_is_a_plain_runtime_error():
    try:
        import fastembed  # noqa: F401
    except ImportError:
        with pytest.raises(RuntimeError, match="not installed"):
            FastEmbedder()


async def test_share_flag_respected_for_model_search(tmp_path):
    rt = await _setup(tmp_path)
    rt.semantic.set_enabled(True)
    rt.semantic.index_pending()
    rt.conn.execute("UPDATE doc_sources SET share_with_llm=0")
    mode, hits = rt.env.notes.ranked("car price", 5, True)
    assert hits == []
    _, mine = rt.env.notes.ranked("car price", 5, False)
    assert mine


async def test_search_api_shape_and_toggle(tmp_path):
    rt = await _setup(tmp_path)
    app = create_app(rt.services, runtime=rt, auth=True)
    c = TestClient(app, base_url=ORIGIN)
    login(c)
    hdr = {"Origin": ORIGIN, "X-CSRF-Token": "csrfval"}
    r = c.get("/api/v1/search", params={"q": "automobile fee"})
    body = r.json()
    assert r.status_code == 200 and body["mode"] == "bm25"
    first = body["results"][0]
    assert set(first) == {"doc", "heading", "snippet", "score", "source", "chunk_id"}
    assert first["doc"] == "fleet.md" and first["source"] == "n"
    assert c.get("/api/v1/search", params={"q": " "}).status_code == 422
    assert c.get("/api/v1/search/status").json()["enabled"] is False
    assert c.post("/api/v1/search/index", headers=hdr).status_code == 409
    assert c.post("/api/v1/search/semantic", json={"enabled": True}, headers=hdr).json()["enabled"] is True
    assert c.post("/api/v1/search/index", headers=hdr).status_code == 202
    assert c.get("/api/v1/search", params={"q": "car price"}).json()["mode"] == "hybrid"
    assert c.get("/api/v1/search", params={"q": "x"}).status_code == 200
    assert c.post("/api/v1/search/semantic", json={"enabled": False}).status_code == 403  # csrf


class _FakeTextEmbedding:
    calls: list[dict[str, Any]] = []

    def __init__(self, **kwargs):
        self.calls.append(kwargs)


def _fake_fastembed(monkeypatch, tmp_path):
    fake = types.ModuleType("fastembed")
    fake.TextEmbedding = _FakeTextEmbedding
    fake.__spec__ = importlib.machinery.ModuleSpec("fastembed", None)
    monkeypatch.setitem(sys.modules, "fastembed", fake)
    monkeypatch.setattr(_FakeTextEmbedding, "calls", [])
    monkeypatch.setattr(mm.paths, "models_dir", lambda: tmp_path)
    data = b"model"
    spec = mm.ModelSpec(
        name="bge-small-en",
        purpose="embed-extra",
        source="hf",
        repo="o/r",
        revision="a" * 40,
        files=(mm.FileSpec("model_optimized.onnx", hashlib.sha256(data).hexdigest(), len(data)),),
    )
    monkeypatch.setattr(mm, "load_manifest", lambda: {spec.name: spec})
    return spec, data


def test_embedding_model_is_pinned_and_not_in_the_default_fetch():
    spec = pinned_spec()
    assert spec.pinned and len(spec.revision) == 40 and spec.purpose.endswith("-extra")
    with pytest.raises(mm.ModelError, match="not pinned"):
        pinned_spec("someone/else")


def test_embedder_refuses_a_missing_or_changed_model(monkeypatch, tmp_path):
    spec, _ = _fake_fastembed(monkeypatch, tmp_path)
    with pytest.raises(RuntimeError, match="pa models fetch bge-small-en"):
        FastEmbedder()
    folder = mm.model_dir(spec)
    folder.mkdir(parents=True)
    (folder / "model_optimized.onnx").write_bytes(b"MODEL")  # same size, other bytes
    with pytest.raises(RuntimeError, match="mismatch"):
        FastEmbedder()
    assert _FakeTextEmbedding.calls == []


def test_embedder_loads_only_the_verified_folder(monkeypatch, tmp_path):
    spec, data = _fake_fastembed(monkeypatch, tmp_path)
    folder = mm.model_dir(spec)
    folder.mkdir(parents=True)
    (folder / "model_optimized.onnx").write_bytes(data)
    FastEmbedder()
    assert _FakeTextEmbedding.calls[0]["specific_model_path"] == str(folder)


def test_fetch_model_reports_a_failed_download_plainly(monkeypatch, tmp_path):
    _fake_fastembed(monkeypatch, tmp_path)

    def down(*a, **k):
        raise httpx.ConnectError("no route")

    monkeypatch.setattr(mm, "fetch", down)
    with pytest.raises(RuntimeError, match="download failed: ConnectError"):
        fetch_model()
