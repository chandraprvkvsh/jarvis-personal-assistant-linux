"""`pa import`: dry run by default; `--apply` copies; `--undo RUN_ID` removes what a run added."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from personal_assistant.importer import run as imp


def _human_bytes(n: int) -> str:
    size = float(n)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024 or unit == "GiB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{n} B"


def _print_report(rep: dict[str, Any]) -> None:
    dry = rep["mode"] == "dry-run"
    print("DRY RUN: nothing was changed." if dry else f"APPLIED: run {rep['run_id']}")
    print(f"from {rep['source_root']}\n  to {rep['target_root']}")
    for app, a in rep["apps"].items():
        src = a["source"]
        size = (
            f"{_human_bytes(src['database_bytes'])} (+{_human_bytes(src['wal_bytes'])} WAL)"
            if src["database"]
            else "-"
        )
        print(f"\n== {a['label']} [{app}]: {a['status']}  database {size}")
        if a["reason"]:
            print(f"   {a['reason']}")
        secrets_ = [f["name"] for f in src["files"] if f.get("secret")]
        if secrets_:
            print(f"   secret files left alone (never read or copied): {', '.join(secrets_)}")
        for t, c in a["tables"].items():
            skipped = sum(c["skipped"].values())
            line = f"   {t:<28} rows {c['source']:>6}  new {c['imported']:>6}  already {c['already']:>6}"
            line += f"  matched {c['matched']:>4}  skipped {skipped:>4}"
            if c["links_cleared"]:
                line += f"  links cleared {c['links_cleared']}"
            print(line)
            for why, n in c["skipped"].items():
                print(f"      skipped {n}: {why}")
        for t, e in a["excluded"].items():
            print(f"   not imported: {t} ({e['rows']} rows): {e['reason']}")
        if a["verify"]:
            v = a["verify"]
            print(
                f"   check: integrity {v['integrity']}, new broken links {v['foreign_key_violations']}, counts match {v['counts_match']}"
            )
        if a["backup"]:
            print(f"   target backed up first: {a['backup']}")
    for name, why in rep.get("not_imported", {}).items():
        print(f"\n== {name}: not imported: {why}")
    print(f"\nreport (counts only): {rep['report_file']}")
    if dry:
        print(
            "Run again with --apply to copy (the live apps are only read). Undo later with: pa import --undo RUN_ID"
        )
    else:
        ids = sorted({a.get("run_id") or rep["run_id"] for a in rep["apps"].values() if a.get("tables")})
        for rid in ids or [rep["run_id"]]:
            print(f"Undo with: pa import --undo {rid}")


def _run(a: argparse.Namespace) -> int:
    target = Path(a.to).expanduser() if a.to else imp.default_target_root()
    try:
        if a.undo:
            out = imp.undo(a.undo, target_root=target)
            if a.json:
                print(json.dumps(out, indent=1))
            else:
                for app, r in out["apps"].items():
                    print(f"{app}: removed {r['removed']}, kept {sum(r['kept'].values())} {r['kept'] or ''} "
                          f"(backup {r['backup']}, integrity {r['integrity']})")  # fmt: skip
            return 0
        only = tuple(x for x in (a.only or "").split(",") if x.strip()) or None
        source = Path(a.source).expanduser() if a.source else imp.default_source_root()
        rep = imp.run_import(imp.Options(source_root=source, target_root=target, apply=a.apply, only=only))
    except imp.ImportRefused as exc:
        print(f"refused: {exc}")
        return 2
    if a.json:
        print(json.dumps(rep, indent=1))
    else:
        _print_report(rep)
    return 0 if all(x["status"] in ("ok", "skipped") for x in rep["apps"].values()) else 1


def register(sub: Any) -> None:
    p = sub.add_parser(
        "import",
        help="copy data from the older standalone apps into the suite's own folders (dry run unless --apply)",
    )
    p.add_argument("--apply", action="store_true", help="really copy (the target is backed up first)")
    p.add_argument(
        "--only", default=None, help="comma list: momentum,vitalis,business-hub,focus-shield,assistant"
    )
    p.add_argument(
        "--from", dest="source", default=None, help="folder holding the old apps (default ~/.local/share)"
    )
    p.add_argument("--to", default=None, help="the suite's app folders (default: the Jarvis console sandbox)")
    p.add_argument("--undo", default=None, metavar="RUN_ID", help="remove the rows a run added")
    p.add_argument("--json", action="store_true", help="print the report as JSON (counts only, no content)")
    p.set_defaults(func=_run)
