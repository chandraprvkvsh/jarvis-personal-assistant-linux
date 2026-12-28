# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
"""Partial failure: `kill -9` in the middle of an apply, then a plain re-run finishes the job with no duplicates."""

from __future__ import annotations

import signal
import sqlite3
import subprocess
import sys
import textwrap
from pathlib import Path

from tests.importer import synth

from personal_assistant.importer import run as imp

SRC = Path(__file__).resolve().parents[2] / "src"
KILLER = textwrap.dedent(
    """
    import os, signal, sys
    from pathlib import Path
    sys.path.insert(0, sys.argv[1])
    from personal_assistant.importer import run as imp
    seen = []
    def hook(app, n):
        seen.append(n)
        if app == "momentum" and len(seen) >= 3:
            os.kill(os.getpid(), signal.SIGKILL)   # no cleanup, no finally blocks, mid-run
    imp.run_import(imp.Options(source_root=Path(sys.argv[2]), target_root=Path(sys.argv[3]), state_dir=Path(sys.argv[4]),
                               apply=True, only=("momentum",)), on_commit=hook)
    """
)


def test_kill_9_mid_import_then_resume(tmp_path):
    w = synth.build_world(tmp_path / "home")
    state = tmp_path / "state"
    src_hashes = synth.tree_hashes(w["src"]["momentum"].parent)
    p = subprocess.run(
        [sys.executable, "-c", KILLER, str(SRC), str(w["share"]), str(w["target_root"]), str(state)],
        capture_output=True, text=True, timeout=120,
    )  # fmt: skip
    assert p.returncode == -signal.SIGKILL, p.stderr
    dst = w["dst"]["momentum"]
    c = sqlite3.connect(dst)
    assert c.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
    partial = c.execute("SELECT count(*) FROM pa_import_ledger").fetchone()[0]
    assert partial > 0  # some batches were committed before the kill
    pending = c.execute("SELECT count(*) FROM pa_import_fixups").fetchone()[0]
    assert pending == 1  # the proposal -> task link was still waiting for its fix-up when the process died
    killed_run = c.execute("SELECT run_id FROM pa_import_runs WHERE status='running'").fetchone()[0]
    c.close()
    rep = imp.run_import(imp.Options(source_root=w["share"], target_root=w["target_root"], state_dir=state, apply=True,
                                     only=("momentum",)))  # fmt: skip
    a = rep["apps"]["momentum"]
    assert (
        a["status"] == "ok"
        and a["verify"]["integrity"] == "ok"
        and a["verify"]["foreign_key_violations"] == 0
    )
    already = sum(t["already"] for t in a["tables"].values())
    assert already > 0
    assert a["run_id"] == killed_run  # carried on under the killed run's id: one --undo covers everything
    assert sqlite3.connect(dst).execute("SELECT count(*) FROM pa_import_fixups").fetchone()[0] == 0
    # the end state equals a clean one-shot import
    w2 = synth.build_world(tmp_path / "home2")
    imp.run_import(imp.Options(source_root=w2["share"], target_root=w2["target_root"], state_dir=tmp_path / "s2",
                               apply=True, only=("momentum",)))  # fmt: skip
    for table in (
        "tasks",
        "projects",
        "goals",
        "proposals",
        "task_deps",
        "time_blocks",
        "captures",
        "reminders",
    ):
        got = sqlite3.connect(dst).execute(f"SELECT count(*) FROM {table}").fetchone()[0]  # noqa: S608
        want = sqlite3.connect(w2["dst"]["momentum"]).execute(f"SELECT count(*) FROM {table}").fetchone()[0]  # noqa: S608
        assert got == want, table
    cyc = (
        sqlite3.connect(dst)
        .execute("SELECT count(*) FROM proposals WHERE dedupe_of_task_id IS NOT NULL")
        .fetchone()[0]
    )
    assert cyc == 1  # the fix-up that was pending at the kill was finished by the re-run
    assert synth.tree_hashes(w["src"]["momentum"].parent) == src_hashes
