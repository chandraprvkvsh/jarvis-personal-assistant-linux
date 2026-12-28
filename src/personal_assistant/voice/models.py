"""Model manager driven by models.toml: fixed revisions, allowed files, sha256, platformdirs cache
.

Downloads use httpx with a host allowlist, https only, no credentials, and each file is hashed while
streaming. A model whose files all verify is used with no network request. Files with an empty
sha256 are UNPINNED: they download, the observed hash is written to `observed.json` beside them, and
`models list` and the doctor show "unpinned". `verify_online` cross-checks pins against the Hugging
Face / GitHub metadata.
"""

from __future__ import annotations

import hashlib
import json
import os
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import httpx

from personal_assistant import paths

ALLOWED_HOST_SUFFIXES = (
    "huggingface.co",
    "hf.co",
    "github.com",
    "githubusercontent.com",
)
API_HOSTS = {"huggingface.co": "https://huggingface.co/api/models/{repo}/revision/{rev}?blobs=true"}
MAX_FILE_BYTES = 3_000_000_000
_SAFE_NAME = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")


class ModelError(RuntimeError):
    pass


@dataclass(frozen=True)
class FileSpec:
    name: str
    sha256: str
    size: int


@dataclass(frozen=True)
class ModelSpec:
    name: str
    purpose: str
    source: str  # hf | github-release | github-raw
    repo: str
    revision: str
    files: tuple[FileSpec, ...]
    subdir: str = ""
    platforms: tuple[str, ...] = ()  # sys.platform values this model is for; empty = all
    license: str = ""  # SPDX-like id when it restricts use (e.g. CC-BY-NC-SA-4.0); shown by `pa models`

    @property
    def pinned(self) -> bool:
        return all(f.sha256 for f in self.files)

    def url(self, f: FileSpec) -> str:
        if self.source == "hf":
            sub = f"{self.subdir}/" if self.subdir else ""
            return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{sub}{f.name}"
        if self.source == "github-release":
            return f"https://github.com/{self.repo}/releases/download/{self.revision}/{f.name}"
        if self.source == "github-raw":
            sub = f"{self.subdir}/" if self.subdir else ""
            return f"https://raw.githubusercontent.com/{self.repo}/{self.revision}/{sub}{f.name}"
        raise ModelError(f"unknown source {self.source!r}")


@dataclass
class VerifyResult:
    name: str
    status: str  # verified | unpinned | missing | mismatch
    problems: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status in ("verified", "unpinned")


def default_manifest_path() -> Path:
    env = os.environ.get("PA_MODELS_TOML")
    if env:
        return Path(env)
    here = Path(__file__).resolve()
    for p in (here.parent.parent / "models.toml", here.parents[3] / "models.toml"):
        if p.is_file():
            return p
    raise ModelError("models.toml not found (set PA_MODELS_TOML)")


def _check_name(name: str) -> None:
    if not name or name.startswith(".") or not set(name) <= _SAFE_NAME:
        raise ModelError(f"unsafe file name in models.toml: {name!r}")


def load_manifest(path: Path | None = None) -> dict[str, ModelSpec]:
    p = path or default_manifest_path()
    data = tomllib.loads(p.read_text(encoding="utf-8"))
    out: dict[str, ModelSpec] = {}
    for key, m in data.get("models", {}).items():
        _check_name(key)
        files = []
        for f in m["files"]:
            _check_name(f["name"])
            files.append(FileSpec(f["name"], f.get("sha256", ""), int(f.get("size", 0))))
        out[key] = ModelSpec(
            name=key,
            purpose=m["purpose"],
            source=m["source"],
            repo=m["repo"],
            revision=m["revision"],
            files=tuple(files),
            subdir=m.get("subdir", ""),
            platforms=tuple(m.get("platforms", ())),
            license=str(m.get("license", "")),
        )
    return out


def model_dir(spec: ModelSpec, root: Path | None = None) -> Path:
    rev = (
        spec.revision if len(spec.revision) <= 20 else spec.revision[:12]
    )  # tags stay whole, commits shorten
    return (root or paths.models_dir()) / spec.name / rev


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()  # noqa: S324 (git object id, not security)


def _observed(d: Path) -> dict[str, str]:
    p = d / "observed.json"
    try:
        return dict(json.loads(p.read_text()))
    except (OSError, ValueError):
        return {}


def verify(spec: ModelSpec, root: Path | None = None) -> VerifyResult:
    d = model_dir(spec, root)
    problems: list[str] = []
    observed = _observed(d)
    for f in spec.files:
        p = d / f.name
        if not p.is_file() or p.is_symlink():
            problems.append(f"{f.name}: missing")
            continue
        if f.size and p.stat().st_size != f.size:
            problems.append(f"{f.name}: size {p.stat().st_size} != {f.size}")
            continue
        got = sha256_file(p)
        if f.sha256:
            if got != f.sha256:
                problems.append(f"{f.name}: sha256 mismatch")
        elif observed.get(f.name) not in (None, got):
            problems.append(f"{f.name}: changed since first download")
    if any("missing" in x for x in problems) and len(problems) == len(spec.files):
        return VerifyResult(spec.name, "missing", problems)
    if problems:
        status = "missing" if all("missing" in x for x in problems) else "mismatch"
        return VerifyResult(spec.name, status, problems)
    return VerifyResult(spec.name, "verified" if spec.pinned else "unpinned")


def _host_ok(url: str) -> bool:
    u = urlparse(url)
    host = u.hostname or ""
    return u.scheme == "https" and any(host == s or host.endswith("." + s) for s in ALLOWED_HOST_SUFFIXES)


def _download(client: httpx.Client, url: str, dest: Path, max_bytes: int) -> str:
    """Stream `url` to `dest` (via .part), following only allowlisted https redirects. Returns the sha256."""
    cur = url
    for _ in range(6):
        if not _host_ok(cur):
            raise ModelError(f"refusing download from {urlparse(cur).hostname!r}")
        with client.stream("GET", cur, follow_redirects=False) as r:
            if r.status_code in (301, 302, 303, 307, 308):
                cur = str(r.headers.get("location", ""))
                if cur.startswith("/"):
                    cur = str(httpx.URL(url).join(cur))
                continue
            if r.status_code != 200:
                raise ModelError(f"download failed: HTTP {r.status_code} for {urlparse(url).path}")
            h = hashlib.sha256()
            total = 0
            part = dest.with_suffix(dest.suffix + ".part")
            with open(part, "wb") as out:
                for chunk in r.iter_bytes(1 << 20):
                    total += len(chunk)
                    if total > max_bytes:
                        raise ModelError("download exceeds the allowed size")
                    h.update(chunk)
                    out.write(chunk)
            os.replace(part, dest)
            return h.hexdigest()
    raise ModelError("too many redirects")


def fetch(
    spec: ModelSpec,
    *,
    root: Path | None = None,
    client: httpx.Client | None = None,
    progress: Callable[[str], None] | None = None,
) -> VerifyResult:
    """Download missing or bad files. No network when the cached files already verify."""
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    res = verify(spec, root)
    if res.ok:
        return res
    d = model_dir(spec, root)
    d.mkdir(parents=True, exist_ok=True)
    own = client is None
    c = client or httpx.Client(timeout=httpx.Timeout(30.0, read=120.0), headers={"User-Agent": "pa-models"})
    observed = _observed(d)
    try:
        for f in spec.files:
            p = d / f.name
            if p.is_file() and not p.is_symlink() and (not f.sha256 or sha256_file(p) == f.sha256):
                if f.sha256 or f.name in observed:
                    continue
            if progress:
                progress(f"downloading {spec.name}/{f.name}")
            limit = min(MAX_FILE_BYTES, f.size * 2 if f.size else MAX_FILE_BYTES)
            got = _download(c, spec.url(f), p, limit)
            if f.sha256 and got != f.sha256:
                p.unlink(missing_ok=True)
                raise ModelError(f"{spec.name}/{f.name}: sha256 mismatch after download; file removed")
            if f.size and p.stat().st_size != f.size:
                p.unlink(missing_ok=True)
                raise ModelError(f"{spec.name}/{f.name}: unexpected size; file removed")
            if not f.sha256:
                observed[f.name] = got
        if observed:
            (d / "observed.json").write_text(json.dumps(observed, indent=1, sort_keys=True))
    finally:
        if own:
            c.close()
    return verify(spec, root)


def path_for(spec: ModelSpec, file: str | None = None, root: Path | None = None) -> Path:
    """Verified local path for a model (folder, or one file). Raises when it is missing or bad."""
    res = verify(spec, root)
    if not res.ok:
        raise ModelError(
            f"model {spec.name} is {res.status}: run `pa models fetch {spec.name}` ({'; '.join(res.problems)})"
        )
    d = model_dir(spec, root)
    return d / file if file else d


def verify_online(spec: ModelSpec, client: httpx.Client | None = None, root: Path | None = None) -> list[str]:
    """Cross-check local files against upstream metadata. Returns findings ('ok', 'WARN', 'FAIL')."""
    d = model_dir(spec, root)
    own = client is None
    c = client or httpx.Client(timeout=30.0, headers={"User-Agent": "pa-models"})
    out: list[str] = []
    try:
        if spec.source == "hf":
            r = c.get(API_HOSTS["huggingface.co"].format(repo=spec.repo, rev=spec.revision))
            r.raise_for_status()
            meta = r.json()
            if meta.get("sha") != spec.revision:
                out.append(f"FAIL revision {spec.revision} resolves to {meta.get('sha')}")
            sib = {s["rfilename"]: s for s in meta.get("siblings", [])}
            prefix = f"{spec.subdir}/" if spec.subdir else ""
            for f in spec.files:
                p, s = d / f.name, sib.get(prefix + f.name)
                if s is None or not p.is_file():
                    out.append(f"FAIL {f.name}: not in upstream metadata or not downloaded")
                    continue
                lfs = (s.get("lfs") or {}).get("sha256")
                if lfs:
                    out.append(_cmp(f.name, "hf lfs sha256", lfs, sha256_file(p)))
                elif s.get("blobId"):
                    out.append(_cmp(f.name, "hf git blob sha1", s["blobId"], git_blob_sha1(p)))
                if s.get("size") is not None and s["size"] != f.size:
                    out.append(f"FAIL {f.name}: size pin {f.size} != upstream {s['size']}")
        elif spec.source == "github-release":
            r = c.get(f"https://api.github.com/repos/{spec.repo}/releases/tags/{spec.revision}")
            r.raise_for_status()
            assets = {a["name"]: a for a in r.json().get("assets", [])}
            for f in spec.files:
                a, p = assets.get(f.name), d / f.name
                digest = (a or {}).get("digest") or ""
                if not a or not p.is_file():
                    out.append(f"FAIL {f.name}: not in upstream release or not downloaded")
                elif digest.startswith("sha256:"):
                    out.append(_cmp(f.name, "github asset digest", digest[7:], sha256_file(p)))
                else:
                    out.append(f"WARN {f.name}: upstream publishes no digest; sha256 recorded locally only")
        elif spec.source == "github-raw":
            for f in spec.files:
                p = d / f.name
                api = f"https://api.github.com/repos/{spec.repo}/contents/{spec.subdir}/{f.name}?ref={spec.revision}"
                r = c.get(api)
                r.raise_for_status()
                if p.is_file():
                    out.append(_cmp(f.name, "github git blob sha1", r.json()["sha"], git_blob_sha1(p)))
                else:
                    out.append(f"FAIL {f.name}: not downloaded")
    finally:
        if own:
            c.close()
    return out


def _cmp(name: str, what: str, want: str, got: str) -> str:
    return f"ok   {name}: matches {what}" if want == got else f"FAIL {name}: {what} {want} != local {got}"
