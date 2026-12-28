"""old-data.sh: safe to interrupt and rerun, and never swaps a database that may still be open."""

import os
import shutil
import sqlite3
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from personal_assistant.switchover import databases

STUB = """#!/bin/sh
shift
case "$1" in
  is-active) [ -e "$ST/$2" ] && { echo active; exit 0; }; echo inactive; exit 3;;
  stop) [ -e "$ST/stuck" ] && exit 1; rm -f "$ST/$2";;
  start) : > "$ST/$2";;
esac
"""


def _db(p: Path, v: str) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(p)
    c.execute("CREATE TABLE t(x TEXT)")
    c.execute("INSERT INTO t VALUES(?)", (v,))
    c.commit()
    c.close()


def _val(p: Path) -> str:
    c = sqlite3.connect(p)
    try:
        return str(c.execute("SELECT x FROM t").fetchone()[0])
    finally:
        c.close()


@pytest.fixture
def box(tmp_path):
    live, snap, st, bin_ = (
        tmp_path / "data/momentum/app.db",
        tmp_path / "snap",
        tmp_path / "st",
        tmp_path / "bin",
    )
    copy = snap / "databases/momentum/app.db"
    _db(live, "newer")
    _db(copy, "old")
    st.mkdir()
    bin_.mkdir()
    (bin_ / "sc").write_text(STUB)
    (bin_ / "sc").chmod(0o700)
    saved = [{"app": "momentum", "path": str(live), "copy": str(copy), "version": 1}]
    script = snap / "old-data.sh"
    script.write_text(databases.script(None, snap, saved, {"momentum.service"}))

    def run():
        env = {"PATH": f"{bin_}:{os.environ['PATH']}", "SYSTEMCTL": str(bin_ / "sc"), "ST": str(st)}
        return subprocess.run(["sh", str(script)], env=env, capture_output=True, text=True, timeout=60)

    return SimpleNamespace(live=live, copy=copy, st=st, bin=bin_, run=run, newer=snap / "newer-data/momentum")


def test_swap_then_rerun(box):
    r = box.run()
    assert r.returncode == 0, r.stderr
    assert (_val(box.live), _val(box.newer / "app.db")) == ("old", "newer")
    assert (box.st / "momentum.service").exists()
    again = box.run()
    assert again.returncode == 0 and "already done" in again.stdout
    assert (_val(box.live), _val(box.newer / "app.db")) == ("old", "newer")


def test_a_failed_copy_changes_nothing_and_a_rerun_finishes(box):
    kept = box.copy.with_name("kept")
    shutil.move(box.copy, kept)
    r = box.run()
    assert r.returncode == 1 and "run this script again" in r.stderr
    assert _val(box.live) == "newer" and not (box.st / "momentum.service").exists()
    shutil.move(kept, box.copy)
    assert box.run().returncode == 0
    assert (_val(box.live), _val(box.newer / "app.db")) == ("old", "newer")


@pytest.mark.parametrize("app_ran", [False, True])
def test_interrupted_after_the_live_file_moved(box, app_ran):
    box.newer.mkdir(parents=True)
    shutil.move(box.live, box.newer / "app.db")
    if app_ran:  # the app came up without its data and made a new database
        _db(box.live, "empty")
    r = box.run()
    assert r.returncode == 0, r.stderr
    assert (_val(box.live), _val(box.newer / "app.db")) == ("old", "newer")
    if app_ran:
        assert [_val(p) for p in box.newer.glob("later-*/app.db")] == ["empty"]


def test_a_unit_that_does_not_stop_keeps_its_database(box):
    (box.st / "momentum.service").touch()
    (box.st / "stuck").touch()
    r = box.run()
    assert r.returncode == 1 and "still running" in r.stderr and _val(box.live) == "newer"
    (box.st / "stuck").unlink()
    assert box.run().returncode == 0 and _val(box.live) == "old"
