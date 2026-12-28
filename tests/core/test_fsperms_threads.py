import os
import sqlite3
import stat
import threading
import time
from pathlib import Path

import pytest

from personal_assistant import paths
from personal_assistant.adapters.base import SourceCfg
from personal_assistant.adapters.momentum import MomentumAdapter
from personal_assistant.agent.doctor import check_permissions
from personal_assistant.data import db as dbmod
from personal_assistant.security import fsperms

pytestmark = pytest.mark.anyio
FIX = Path(__file__).parent.parent / "fixtures" / "schemas"


@pytest.fixture(autouse=True)
def xdg(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    for k in ("CONFIG", "DATA", "STATE", "CACHE"):
        monkeypatch.setenv(f"XDG_{k}_HOME", str(tmp_path / k.lower()))
    return tmp_path


def mode(p: Path) -> int:
    return stat.S_IMODE(p.lstat().st_mode)


def test_connect_makes_db_dir_0700_and_files_0600():
    d = paths.data_dir()
    d.mkdir(parents=True)
    os.chmod(d, 0o755)
    conn = dbmod.connect(paths.db_path())
    conn.execute("CREATE TABLE IF NOT EXISTS t(x)")
    conn.execute("INSERT INTO t VALUES(1)")
    dbmod.connect(paths.db_path()).close()  # re-open tightens WAL/SHM that now exist
    assert mode(d) == 0o700
    for suffix in ("", "-wal", "-shm"):
        f = paths.db_path().with_name(paths.db_path().name + suffix)
        if f.exists():
            assert mode(f) == 0o600, f
    conn.close()


def test_audit_flags_loose_modes_and_tighten_all_fixes_them():
    paths.state_dir().mkdir(parents=True)
    os.chmod(paths.state_dir(), 0o755)
    paths.data_dir().mkdir(parents=True)
    paths.db_path().write_text("x")
    os.chmod(paths.db_path(), 0o644)
    probs = fsperms.audit()
    assert any("0755" in p for p in probs) and any("0644" in p for p in probs)
    assert check_permissions()["status"] == "warn"
    fsperms.tighten_all()
    assert fsperms.audit() == []
    assert check_permissions()["status"] == "ok"
    assert mode(paths.state_dir()) == 0o700 and mode(paths.db_path()) == 0o600


def test_symlinks_are_reported_not_followed(tmp_path):
    target = tmp_path / "elsewhere"
    target.mkdir()
    os.chmod(target, 0o755)
    paths.data_dir().parent.mkdir(parents=True, exist_ok=True)
    paths.data_dir().symlink_to(target)
    assert any("symlink" in p for p in fsperms.audit())
    fsperms.tighten_all()
    assert mode(target) == 0o755  # untouched


async def test_adapter_sqlite_reads_run_off_the_event_loop(tmp_path, monkeypatch):
    db = tmp_path / "momentum.db"
    c = sqlite3.connect(db, isolation_level=None)
    for f in sorted((FIX / "momentum").glob("*.sql")):
        c.executescript(f.read_text())
    c.execute("PRAGMA user_version=2")
    t = int(time.time())
    c.execute("INSERT INTO tasks(title,next_action,created_utc,updated_utc) VALUES('a','b',?,?)", (t, t))
    c.close()
    a = MomentumAdapter(SourceCfg("momentum", "http://127.0.0.1:8765", db))
    seen: list[int] = []
    real = a._rows_sync

    def spy(*args, **kw):
        seen.append(threading.get_ident())
        return real(*args, **kw)

    monkeypatch.setattr(a, "_rows_sync", spy)
    assert (await a.tasks())[0]["title"] == "a"
    assert seen and seen[0] != threading.get_ident()
