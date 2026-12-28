"""Orchestration: inventory -> per app: snapshot source -> (dry run: copy of the target | apply: backup the target) ->
copy rows -> verify -> report. Also `undo`."""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import sqlite3
import tempfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

from personal_assistant import paths
from personal_assistant.importer import discover, engine, snapshot
from personal_assistant.importer.apps import APPS, AppSpec, resolve

_STALE_S = 6 * 3600
RUN_ID = re.compile(r"imp-[0-9]{8}T[0-9]{6}Z-[0-9a-f]{6}")


class ImportRefused(Exception):
    """The request itself is refused (nothing was read or written). The message holds no content."""


@dataclass(frozen=True)
class Options:
    source_root: Path
    target_root: Path
    state_dir: Path | None = (
        None  # reports, backups and the private temp copies live under <state_dir>/imports
    )
    apply: bool = False
    only: tuple[str, ...] | None = None


def default_source_root() -> Path:
    """Where the older standalone apps keep their folders: $XDG_DATA_HOME (absolute), else ~/.local/share."""
    xdg = os.environ.get("XDG_DATA_HOME", "").strip()
    return Path(xdg) if xdg and Path(xdg).is_absolute() else Path.home() / ".local" / "share"


def default_target_root() -> Path:
    """The suite's (Jarvis console's) own app folders: <assistant data>/console/sandbox/data/<app>."""
    return paths.base_data_dir() / "console" / "sandbox" / "data"


def _imports_dir(state_dir: Path | None) -> Path:
    d = (state_dir or paths.state_dir()) / "imports"
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(d, 0o700)
    return d


def _same(a: Path, b: Path) -> bool:
    try:
        return os.path.realpath(a) == os.path.realpath(b)
    except OSError:
        return False


def _new_run_id() -> str:
    return f"imp-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{secrets.token_hex(3)}"


def _write_report(imports: Path, name: str, report: dict[str, Any]) -> Path:
    target = imports / f"{name}.json"
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, sort_keys=True)
    os.chmod(target, 0o600)
    return target


def _connect_target(path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(path, isolation_level=None, timeout=10)
    conn.execute("PRAGMA busy_timeout=10000")
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def _create_assistant_db(path: Path) -> None:
    from personal_assistant.data import db

    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    conn = db.connect(path)
    try:
        db.migrate(conn)
    finally:
        conn.close()


def backup_target(folder: Path, out: Path, label: str) -> Path:
    """A SQLite backup-API copy of every database in the folder. Returns the folder that holds the copies."""
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    copies = out / f"{label}-{int(time.time())}"
    copies.mkdir(mode=0o700)
    for db in sorted(folder.glob("*.db")):
        if db.is_symlink() or not db.is_file():
            continue
        src = sqlite3.connect(f"file:{quote(str(db))}?mode=ro", uri=True)
        dst_path = copies / db.name
        os.close(os.open(dst_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600))
        dst = sqlite3.connect(dst_path)
        try:
            src.backup(dst)
        finally:
            src.close()
            dst.close()
    return copies


def run_import(opts: Options, on_commit: engine.OnCommit | None = None) -> dict[str, Any]:
    try:
        specs = resolve(opts.only)
    except ValueError as exc:
        raise ImportRefused(str(exc)) from None
    if _same(opts.source_root, opts.target_root):
        raise ImportRefused(
            "the source and target folders are the same; the target must be the suite's own folders"
        )
    imports = _imports_dir(opts.state_dir)
    for stale in imports.glob(
        "tmp-*"
    ):  # private copies left by a run that was killed (never a running one's)
        if stale.is_dir() and not stale.is_symlink() and time.time() - stale.stat().st_mtime > _STALE_S:
            shutil.rmtree(stale, ignore_errors=True)
    run_id = _new_run_id()
    report: dict[str, Any] = {
        "run_id": run_id,
        "mode": "apply" if opts.apply else "dry-run",
        "source_root": str(opts.source_root),
        "target_root": str(opts.target_root),
        "started_utc": int(time.time()),
        "apps": {},
        "not_imported": {},
    }
    found = {f.app: f for f in discover.inventory(opts.source_root)}
    for name, f in found.items():
        if name not in {a.name for a in APPS}:
            report["not_imported"][name] = f.note
    work = Path(tempfile.mkdtemp(prefix="tmp-", dir=imports))
    try:
        for spec in specs:
            report["apps"][spec.name] = _one(spec, found[spec.name], opts, run_id, work, imports, on_commit)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    report["finished_utc"] = int(time.time())
    report["report_file"] = str(_write_report(imports, run_id, report))
    return report


def _one(
    spec: AppSpec,
    f: discover.Found,
    opts: Options,
    run_id: str,
    work: Path,
    imports: Path,
    on_commit: engine.OnCommit | None,
) -> dict[str, Any]:
    rep: dict[str, Any] = {"label": spec.label, "source": f.as_dict(), "status": "ok", "reason": "", "tables": {},
                           "excluded": {}, "verify": {}, "backup": None}  # fmt: skip
    if not f.importable or f.db is None:
        rep["status"], rep["reason"] = "skipped", f.note
        return rep
    target = opts.target_root / spec.name / spec.db_name
    if _same(f.db, target) or _same(f.folder, target.parent):
        rep["status"], rep["reason"] = "refused", "the target is the live app's own folder"
        return rep
    try:
        snap = snapshot.take(f.db, work / spec.name / "src")
    except snapshot.SnapshotError as exc:
        rep["status"], rep["reason"] = "refused", str(exc)
        return rep
    src = snapshot.open_ro(snap)
    try:
        src_v = int(src.execute("PRAGMA user_version").fetchone()[0])
        rep["source_version"] = src_v
        if target.is_symlink() or target.parent.is_symlink():
            rep["status"], rep["reason"] = "refused", "the target is a symlink; not followed"
            return rep
        if not target.exists() and not spec.create_target:
            rep["status"] = "skipped"
            rep["reason"] = (
                f"the suite's {spec.name} database does not exist yet: start the suite app once (`pa console up`) "
                "so it creates it, then run again"
            )
            return rep
        if opts.apply:
            if not target.exists():
                _create_assistant_db(target)
            rep["backup"] = str(
                backup_target(target.parent, imports / "backups" / run_id / spec.name, "pre-import")
            )
            dst_path = target
        else:
            dst_path = work / spec.name / "dst" / spec.db_name
            if target.exists():
                dst_path = snapshot.take(target, work / spec.name / "dst")
            else:
                _create_assistant_db(dst_path)
        dst = _connect_target(dst_path)
        try:
            dst_v = int(dst.execute("PRAGMA user_version").fetchone()[0])
            rep["target_version"] = dst_v
            if src_v > dst_v:
                rep["status"] = "refused"
                rep["reason"] = (
                    f"the old app's schema is newer (v{src_v}) than the suite's (v{dst_v}); update the suite first"
                )
                return rep
            eng = engine.Engine(spec, src, dst, run_id=run_id, now=int(time.time()), on_commit=on_commit)
            try:
                engine.ensure_ledger(dst)
                eng.run()
            except (
                sqlite3.DatabaseError,
                RuntimeError,
            ) as exc:  # e.g. the suite app held its write lock too long
                rep["status"] = "failed"
                rep["reason"] = (
                    f"stopped ({type(exc).__name__}: {' '.join(str(exc).split())[:80]}); committed batches are kept "
                    "and a re-run carries on without duplicates (counts below include the batch that was rolled back)"
                )
            rep["run_id"] = eng.run_id
            if eng.resumed_from is not None:
                rep["resumed"] = f"carried on the unfinished run {eng.run_id}"
            rep["tables"] = {t: s.as_dict() for t, s in sorted(eng.stats.items())}
            rep["excluded"] = eng.excluded
            if rep["status"] == "ok":
                rep["verify"] = eng.verify()
        finally:
            dst.close()
    finally:
        src.close()
    return rep


def undo(run_id: str, *, target_root: Path, state_dir: Path | None = None) -> dict[str, Any]:
    """Remove the rows a run inserted, app by app, after backing each target folder up."""
    if not RUN_ID.fullmatch(run_id or ""):
        raise ImportRefused("not an import run id (it looks like imp-YYYYMMDDTHHMMSSZ-xxxxxx)")
    imports = _imports_dir(state_dir)
    out: dict[str, Any] = {"run_id": run_id, "mode": "undo", "apps": {}}
    for spec in APPS:
        target = target_root / spec.name / spec.db_name
        if not target.is_file() or target.is_symlink():
            continue
        conn = _connect_target(target)
        try:
            has = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='pa_import_ledger'"
            ).fetchone()
            if (
                not has
                or not conn.execute(
                    "SELECT 1 FROM pa_import_ledger WHERE run_id=? AND app=? LIMIT 1", (run_id, spec.name)
                ).fetchone()
            ):
                continue
            backup = backup_target(
                target.parent, imports / "backups" / f"undo-{run_id}" / spec.name, "pre-undo"
            )
            res = engine.undo(conn, spec, run_id)
            res["backup"] = str(backup)
            res["integrity"] = str(conn.execute("PRAGMA quick_check").fetchone()[0])
            out["apps"][spec.name] = res
        finally:
            conn.close()
    if not out["apps"]:
        raise ImportRefused(f"no rows from {run_id} were found under {target_root}")
    out["report_file"] = str(_write_report(imports, f"undo-{run_id}", out))
    return out
