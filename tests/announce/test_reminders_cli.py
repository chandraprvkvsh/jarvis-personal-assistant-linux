# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
"""`pa reminders list|test|snooze|done` and the `pa doctor` "reminders" row. Sandboxed HOME/XDG; the planner
daemon used by `test` is THIS worktree's planner through a PATH shim, with its capture notifier (the fake notifier)."""

import importlib.util
import json
import sqlite3
import sys
import time
from pathlib import Path

import pytest

from personal_assistant import cli, paths
from personal_assistant.adapters.momentum import MomentumAdapter
from personal_assistant.agent import doctor_system

ROOT = Path(__file__).resolve().parents[2]
FIX = Path(__file__).resolve().parents[1] / "fixtures" / "schemas" / "momentum"


@pytest.fixture
def home(tmp_path, monkeypatch):
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    for k, v in {"XDG_CONFIG_HOME": "config", "XDG_DATA_HOME": "data", "XDG_STATE_HOME": "state"}.items():
        monkeypatch.setenv(k, str(h / v))
    monkeypatch.delenv("PA_CONSOLE_PORT_OFFSET", raising=False)
    monkeypatch.setenv("PA_PORT_MOMENTUM", "28990")
    return h


def _planner_db(now: int) -> Path:
    p = paths.sibling_data_dir("momentum") / "app.db"
    p.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(p, isolation_level=None)
    for f in sorted(FIX.glob("*.sql")):
        c.executescript(f.read_text())
    c.execute("PRAGMA user_version=2")
    for rid, title, due, status in [
        (1, "call the bank", now - 120, "delivered"),
        (2, "pay rent", now + 1800, "pending"),
    ]:
        c.execute("INSERT INTO reminders(id,title,fire_local,tz,class,active,created_utc) VALUES(?,?,?,?,?,?,?)",
                  (rid, title, "2026-12-23T09:00", "Asia/Kolkata", "explicit", 1, now - 86400))  # fmt: skip
        c.execute("INSERT INTO reminder_instances(id,reminder_id,occurrence_key,due_local,tz,due_utc,status) "
                  "VALUES(?,?,?,?,?,?,?)", (rid + 10, rid, "once", "x", "Asia/Kolkata", due, status))  # fmt: skip
    c.execute("INSERT INTO settings(key,value_json,updated_utc) VALUES('daemon_heartbeat_utc',?,?)",
              (json.dumps(now - 7), now))  # fmt: skip
    c.close()
    return p


def test_list_shows_fired_and_next_and_the_clock(home, capsys):
    _planner_db(int(time.time()))
    assert cli.main(["reminders", "list"]) == 0
    out = capsys.readouterr().out
    assert "Fired, not handled" in out and "#11 call the bank" in out
    assert "Next" in out and "#12 pay rent" in out
    assert "reminder daemon: running" in out


def test_done_and_snooze_go_through_the_planner(home, capsys, monkeypatch):
    calls = []

    async def ack(self, iid):
        calls.append(("ack", iid))
        return {"id": iid, "already": False}

    async def snooze(self, iid, opt):
        calls.append(("snooze", iid, opt))
        return {"id": iid}

    monkeypatch.setattr(MomentumAdapter, "ack", ack)
    monkeypatch.setattr(MomentumAdapter, "snooze", snooze)
    assert cli.main(["reminders", "done", "11"]) == 0
    assert cli.main(["reminders", "snooze", "12"]) == 0
    assert cli.main(["reminders", "snooze", "12", "--for", "1h"]) == 0
    assert calls == [("ack", 11), ("snooze", 12, "10m"), ("snooze", 12, "1h")]
    assert cli.main(["reminders", "snooze", "12", "--for", "forever"]) == 2


def _shim(tmp_path: Path) -> Path:
    b = tmp_path / "bin"
    b.mkdir()
    s = b / "momentum"
    s.write_text(f"#!{sys.executable}\nimport sys\nsys.path[:0] = [{str(ROOT / 'planner/src')!r}, "
                 f"{str(ROOT / 'libs/core/src')!r}]\nfrom momentum.cli import main\nsys.exit(main())\n")  # fmt: skip
    s.chmod(0o700)
    return b


@pytest.mark.skipif(importlib.util.find_spec("momentum") is None, reason="Momentum is not installed here")
def test_sandbox_test_fires_one_synthetic_reminder_and_writes_no_real_data(
    home, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("PATH", f"{_shim(tmp_path)}:/usr/bin:/bin")
    cap = tmp_path / "cap.jsonl"
    before = sorted(p.relative_to(home) for p in home.rglob("*"))
    assert cli.main(["reminders", "test", "--capture", str(cap)]) == 0, capsys.readouterr()
    lines = [json.loads(x) for x in cap.read_text().splitlines()]
    assert len(lines) == 1 and "Jarvis reminder test" in lines[0]["title"] + lines[0]["body"], lines
    assert (
        sorted(p.relative_to(home) for p in home.rglob("*")) == before
    )  # nothing written in the user's folders
    assert "sent" in capsys.readouterr().out.lower()


def test_real_test_asks_first_and_does_nothing_on_no(home, monkeypatch, capsys):
    called = []

    async def add(self, title, when_local):
        called.append(title)
        return {"reminder_id": 1, "fire_local": when_local, "via": "direct"}

    monkeypatch.setattr(MomentumAdapter, "add_reminder", add)
    monkeypatch.setattr("builtins.input", lambda prompt="": "n")
    assert cli.main(["reminders", "test", "--real"]) == 1
    assert called == []
    monkeypatch.setattr("builtins.input", lambda prompt="": "y")
    assert cli.main(["reminders", "test", "--real"]) == 0
    assert called == ["Jarvis reminder test"]


def test_doctor_row_reports_daemon_and_notifier(home, monkeypatch):
    _planner_db(int(time.time()))
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/nonexistent")
    row = doctor_system.reminders(which=lambda n: "/usr/bin/notify-send")
    assert row["name"] == "reminders" and row["status"] == "ok", row
    assert "reminder daemon running" in row["detail"] and "DBUS_SESSION_BUS_ADDRESS present" in row["detail"]


def test_doctor_row_warns_without_daemon_or_session_bus(home, monkeypatch):
    monkeypatch.delenv("DBUS_SESSION_BUS_ADDRESS", raising=False)
    row = doctor_system.reminders(which=lambda n: None)
    assert row["status"] == "warn"
    assert (
        "reminder daemon not running" in row["detail"] and "DBUS_SESSION_BUS_ADDRESS missing" in row["detail"]
    )
    assert "pa console up all" in row["detail"]


def test_doctor_lists_the_row():
    import inspect

    assert "reminders()" in inspect.getsource(doctor_system.system_checks)


# ---- a second momentum daemon on the same Planner database (e.g. the user's systemd momentum.service): warn
def _proc(pid, argv, env=None, pgid=None):
    return {"pid": pid, "pgid": pgid or pid, "argv": argv, "env": env or {}}


def test_daemon_on_the_same_database_is_found_by_db_flag_xdg_or_home(home, tmp_path):
    db = _planner_db(int(time.time()))
    h = Path(str(home))
    xdg = {"XDG_DATA_HOME": str(db.parent.parent)}
    procs = [
        _proc(10, ["/usr/bin/momentum", "daemon", "--db", str(db)]),  # explicit --db
        _proc(11, ["python", "-m", "momentum", "daemon"], xdg),  # XDG default
        _proc(12, ["momentum", "daemon"], {"HOME": str(h / "elsewhere")}),  # another data folder: fine
        _proc(13, ["momentum", "serve"], xdg),  # the web app, not a daemon
        _proc(14, ["momentum", "daemon", f"--db={db}"], pgid=500),  # the console clock: fine
        _proc(15, ["vim", "momentum", "daemon"], xdg),  # not momentum itself
    ]
    assert doctor_system.other_reminder_daemons(db, own_pgid=500, procs=procs) == [10, 11]


def test_doctor_row_warns_when_a_second_daemon_uses_the_same_database(home, monkeypatch):
    db = _planner_db(int(time.time()))
    monkeypatch.setenv("DBUS_SESSION_BUS_ADDRESS", "unix:path=/nonexistent")
    one = [_proc(77, ["momentum", "daemon", "--db", str(db)])]
    # ONE clock is the normal case whoever started it (jarvis.service runs it without the console): no warning
    single = doctor_system.reminders(which=lambda n: "/usr/bin/notify-send", procs=one)
    assert single["status"] == "ok" and "momentum daemons" not in single["detail"], single
    row = doctor_system.reminders(
        which=lambda n: "/usr/bin/notify-send", procs=[*one, _proc(78, ["momentum", "daemon", f"--db={db}"])]
    )
    assert row["status"] == "warn", row
    assert "2 momentum daemons (pids 77, 78)" in row["detail"] and "momentum.service" in row["detail"]
    assert "only one of them ticks" in row["detail"]
    clean = doctor_system.reminders(which=lambda n: "/usr/bin/notify-send", procs=[])
    assert clean["status"] == "ok" and "momentum daemons" not in clean["detail"]
