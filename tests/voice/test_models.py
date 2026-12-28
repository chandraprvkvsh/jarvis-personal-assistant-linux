from __future__ import annotations

import hashlib
import json
from pathlib import Path

import httpx
import pytest

from personal_assistant.voice import models as mm

REPO = Path(__file__).resolve().parents[2]


def mk_spec(content: bytes, *, pinned: bool = True, source: str = "hf") -> mm.ModelSpec:
    sha = hashlib.sha256(content).hexdigest() if pinned else ""
    return mm.ModelSpec(
        name="m", purpose="stt", source=source, repo="o/r", revision="a" * 40,
        files=(mm.FileSpec("model.bin", sha, len(content)),),
    )  # fmt: skip


def client(handler: httpx.MockTransport) -> httpx.Client:
    return httpx.Client(transport=handler)


def test_real_manifest_parses_and_pins_are_well_formed() -> None:
    man = mm.load_manifest(REPO / "models.toml")
    assert {"whisper-small-en", "whisper-base-en", "kokoro-int8", "silero-vad"} <= set(man)
    for spec in man.values():
        assert len(spec.revision) in (40, 16) or spec.source == "github-release"
        for f in spec.files:
            assert f.sha256 == "" or (len(f.sha256) == 64 and set(f.sha256) <= set("0123456789abcdef"))
            assert f.size > 0
    assert man["whisper-small-en"].files[1].name == "model.bin"
    assert man["whisper-small-en"].url(man["whisper-small-en"].files[1]).startswith("https://huggingface.co/")


def test_unsafe_file_names_rejected(tmp_path: Path) -> None:
    p = tmp_path / "m.toml"
    p.write_text(
        '[models.x]\npurpose="stt"\nsource="hf"\nrepo="a/b"\nrevision="r"\nfiles=[{name="../evil",sha256="",size=1}]\n'
    )
    with pytest.raises(mm.ModelError):
        mm.load_manifest(p)


def test_fetch_verifies_and_second_call_uses_no_network(tmp_path: Path) -> None:
    data = b"x" * 1000
    spec = mk_spec(data)
    calls: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(str(req.url))
        return httpx.Response(200, content=data)

    res = mm.fetch(spec, root=tmp_path, client=client(httpx.MockTransport(handler)))
    assert res.status == "verified" and len(calls) == 1
    assert calls[0] == f"https://huggingface.co/o/r/resolve/{'a' * 40}/model.bin"

    def boom(req: httpx.Request) -> httpx.Response:
        raise AssertionError("network used")

    assert mm.fetch(spec, root=tmp_path, client=client(httpx.MockTransport(boom))).status == "verified"


def test_hash_mismatch_removes_file(tmp_path: Path) -> None:
    spec = mk_spec(b"good" * 10)
    transport = httpx.MockTransport(lambda r: httpx.Response(200, content=b"evil" * 10))
    with pytest.raises(mm.ModelError, match="mismatch"):
        mm.fetch(spec, root=tmp_path, client=client(transport))
    assert not (mm.model_dir(spec, tmp_path) / "model.bin").exists()


def test_unpinned_records_observed_hash_and_detects_change(tmp_path: Path) -> None:
    data = b"abc" * 100
    spec = mk_spec(data, pinned=False)
    res = mm.fetch(
        spec, root=tmp_path, client=client(httpx.MockTransport(lambda r: httpx.Response(200, content=data)))
    )
    assert res.status == "unpinned"
    d = mm.model_dir(spec, tmp_path)
    assert json.loads((d / "observed.json").read_text())["model.bin"] == hashlib.sha256(data).hexdigest()
    (d / "model.bin").write_bytes(b"z" * len(data))
    assert mm.verify(spec, tmp_path).status == "mismatch"


def test_redirect_to_other_host_refused(tmp_path: Path) -> None:
    spec = mk_spec(b"data")
    transport = httpx.MockTransport(
        lambda r: httpx.Response(302, headers={"location": "https://evil.example/x"})
    )
    with pytest.raises(mm.ModelError, match="refusing"):
        mm.fetch(spec, root=tmp_path, client=client(transport))


def test_redirect_to_allowed_cdn_followed(tmp_path: Path) -> None:
    data = b"cdn" * 50
    spec = mk_spec(data)

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.host == "huggingface.co":
            return httpx.Response(302, headers={"location": "https://cas-bridge.xethub.hf.co/blob"})
        return httpx.Response(200, content=data)

    assert mm.fetch(spec, root=tmp_path, client=client(httpx.MockTransport(handler))).status == "verified"


def test_http_scheme_and_oversize_refused(tmp_path: Path) -> None:
    assert not mm._host_ok("http://huggingface.co/x")
    assert not mm._host_ok("https://huggingface.co.evil.example/x")
    spec = mk_spec(b"s" * 10)
    transport = httpx.MockTransport(lambda r: httpx.Response(200, content=b"s" * 1000))
    with pytest.raises(mm.ModelError, match="size"):
        mm.fetch(spec, root=tmp_path, client=client(transport))


def test_path_for_requires_verified(tmp_path: Path) -> None:
    spec = mk_spec(b"q" * 5)
    with pytest.raises(mm.ModelError, match="pa models fetch"):
        mm.path_for(spec, root=tmp_path)


def test_verify_online_hf_cross_check(tmp_path: Path) -> None:
    data = b"w" * 64
    spec = mk_spec(data)
    d = mm.model_dir(spec, tmp_path)
    d.mkdir(parents=True)
    (d / "model.bin").write_bytes(data)
    good = {
        "sha": spec.revision,
        "siblings": [{"rfilename": "model.bin", "size": 64, "lfs": {"sha256": spec.files[0].sha256}}],
    }
    out = mm.verify_online(
        spec, client(httpx.MockTransport(lambda r: httpx.Response(200, json=good))), tmp_path
    )
    assert out == ["ok   model.bin: matches hf lfs sha256"]
    bad = {**good, "siblings": [{"rfilename": "model.bin", "size": 64, "lfs": {"sha256": "0" * 64}}]}
    out = mm.verify_online(
        spec, client(httpx.MockTransport(lambda r: httpx.Response(200, json=bad))), tmp_path
    )
    assert out[0].startswith("FAIL")


def test_git_blob_sha1(tmp_path: Path) -> None:
    p = tmp_path / "f"
    p.write_bytes(b"hello\n")
    assert mm.git_blob_sha1(p) == "ce013625030ba8dba906f756967f9e9ca394464a"  # `git hash-object` of "hello\n"
