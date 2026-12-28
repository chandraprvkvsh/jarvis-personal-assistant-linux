# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""One-Jarvis switch-over: dry run by default, allow-lists, never deletes, restore is byte-identical."""

from __future__ import annotations

import json
import os
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path

import pytest

from personal_assistant import cli as pa_cli
from personal_assistant.services import catalogue
from personal_assistant.switchover import apply as ap
from personal_assistant.switchover import cli as so_cli
from personal_assistant.switchover.model import CONFIRM_PHRASE, RETIRE_UNITS, Refused, Step
from personal_assistant.switchover.plan import build, one_jarvis, verify
from personal_assistant.switchover.systemctl import Guarded, NoSystemctl

from .conftest import contents, tree, with_add_ons

OLD_LIVE = ["business-hub.service", "focus-shield-web.service", "focus-shield.service", "momentum.service",
            "personal-assistant.service", "vitalis.service"]  # fmt: skip


def go(box, **kw):
    return ap.apply(box.ctx(**kw), confirmed=CONFIRM_PHRASE)


# ------------------------------------------------------------------------------------------------------------ plan
def test_plan_lists_the_old_units_and_launchers_and_writes_nothing(box):
    before, units = tree(box.home), box.sc.units_state()
    p = build(box.ctx())
    assert sorted(p.retire_units) == OLD_LIVE
    moves = sorted(Path(s.target).name + ":" + str(s.detail["kind"]) for s in p.steps if s.kind == "move")
    assert moves == ["jarvis-console.desktop:autostart", "jarvis-console.desktop:desktop",
                     "jarvis-voice.desktop:desktop", "jarvis-voice:bin", "jpa:bin"]  # fmt: skip
    assert [Path(s.target).name for s in p.steps if s.kind == "write"] == [
        "jarvis.service",
        "jarvis",
        "jarvis.desktop",
    ]
    assert [s.target for s in p.steps if s.kind == "enable-unit"] == ["jarvis.service"]
    assert p.blockers == []
    assert tree(box.home) == before and box.sc.units_state() == units
    assert box.sc.changes() == []
    assert not box.root.retired.exists()


def test_plan_reports_duplicates_and_conflicts(box):
    st = box.sc.state()
    st["enabled"]["personal-assistant-voice.service"] = True
    st["active"]["personal-assistant-voice.service"] = True
    st["orphan_ports"] = [28780]
    box.sc.set(**st)
    (box.root.units / "momentum-reminders.service").write_text(
        "[Service]\nExecStart=/old/bin/momentum daemon\n"
    )
    (box.root.units / "twin.service").write_text("[Service]\nExecStart=/x/bin/pa serve --port 8765\n")
    p = build(box.ctx())
    by = {}
    for f in p.conflicts:
        by.setdefault(f.code, []).append(f.text)
    assert any("momentum.service" in t and "momentum" in t for t in by["same-data"])
    notify = " ".join(by["double-notify"])
    assert "focus-shield.service" in notify and "personal-assistant.service" in notify
    assert "momentum.service" not in notify  # the old planner web app does not notify
    assert "personal-assistant-voice.service" in " ".join(by["two-microphones"])
    assert any("8765" in t and "momentum.service" in t and "twin.service" in t for t in by["same-port"])
    assert any("28780" in t and "jarvis-console.service" in t for t in by["orphan-port"])
    unlisted = " ".join(by["unlisted-unit"])
    assert "momentum-reminders.service" in unlisted and "arrive twice" in unlisted
    assert "project-wellbeing.service" in unlisted
    assert any("menu entries" in t for t in by["duplicate-entries"])
    # unlisted units are reported, never planned
    assert {s.target for s in p.steps if s.kind == "disable-unit"} <= set(RETIRE_UNITS)


def test_inventory_never_carries_environment_values(box):
    p = build(box.ctx())
    blob = json.dumps(so_cli.plan_dict(p)) + "\n".join(so_cli.render_plan(p, box.root))
    assert "canary-value-7731" not in blob and "also-private" not in blob and "PRIVATE_SETTING" not in blob
    fc = p.inventory.unit("jarvis-console.service")
    assert fc.port == 28780  # read from the EnvironmentFile's PA_PORT line only
    assert p.inventory.unit("jarvis-console-voice.service").port is None  # a voice daemon holds no port
    assert p.inventory.unit("aw-server.service").exec_start == ""  # unrelated units: name only


# ----------------------------------------------------------------------------------------------------------- apply
def test_apply_needs_the_typed_phrase(box):
    before = tree(box.home)
    for typed in ("", "yes", "y", CONFIRM_PHRASE.upper(), CONFIRM_PHRASE + " please"):
        with pytest.raises(Refused, match="not confirmed"):
            ap.apply(box.ctx(), confirmed=typed)
    assert tree(box.home) == before and box.sc.changes() == [] and not box.root.retired.exists()


def test_apply_leaves_exactly_one_jarvis(box):
    res = go(box)
    assert res.ok and res.changed, res.lines
    assert one_jarvis(res.checks), [(c.name, c.ok, c.detail) for c in res.checks]
    assert {c.name: c.ok for c in res.checks} == {
        "units": True, "jarvis.service": True, "old ports": True, "jarvis port": True, "menu entry": True,
        "launcher": True, "login entry": True, "login start": True, "never-touch": True,
    }  # fmt: skip
    st = box.sc.units_state()
    assert not (set(st["enabled"]) | set(st["active"])) & set(RETIRE_UNITS)
    assert st["enabled"]["jarvis.service"] and st["active"]["jarvis.service"]
    unit = (box.root.units / "jarvis.service").read_text()
    assert f"ExecStart={box.venv / 'pa'} services run" in unit
    launcher = box.root.bin / "jarvis"
    # the app window, like every other menu entry of Jarvis: `pa open` was a tab in the user's own browser
    assert os.access(launcher, os.X_OK)
    assert f'PA_PORT=28610 exec {box.venv / "pa"} app "$@"\n' in launcher.read_text()
    assert f"Exec={launcher}\n" in (box.root.applications / "jarvis.desktop").read_text()
    assert sorted(p.name for p in box.root.applications.glob("*.desktop")) == [
        "jarvis.desktop",
        "kitty.desktop",
        "vocalinux.desktop",
    ]
    assert sorted(p.name for p in box.root.autostart.iterdir()) == ["firefox.desktop", "vocalinux.desktop"]
    assert sorted(p.name for p in box.root.bin.iterdir()) == ["jarvis", "uv", "vocalinux"]
    snap = res.snapshot
    m = json.loads((snap / "manifest.json").read_text())
    assert m["finished"] and all(s["done"] is True for s in m["steps"])
    assert (snap / "restore.sh").stat().st_mode & 0o100
    assert os.readlink(snap / "files" / "bin" / "jpa") == "/fc/bin/jpa"  # a symlink is moved as a symlink
    # old unit FILES stay where they are (disabled, not moved): re-enabling is one command
    assert (box.root.units / "momentum.service").exists()


def test_never_touches_ydotool_or_vocalinux(box):
    before = tree(box.home)
    go(box)
    ap.restore(box.ctx(), dry_run=False)
    go(box)
    calls = box.sc.state()["calls"]
    changing = [c for c in calls if c[0] not in ("is-enabled", "is-active")]
    assert changing and not [
        c for c in changing if any("ydotool" in a or "vocalinux" in a.lower() for a in c)
    ]
    st = box.sc.units_state()
    assert st["enabled"]["ydotool.service"] and st["active"]["ydotool.service"]
    now = tree(box.home)
    for rel in (".local/bin/vocalinux", ".local/share/applications/vocalinux.desktop", ".config/autostart/vocalinux.desktop",
                ".local/share/vocalinux/settings.json"):  # fmt: skip
        assert now[rel] == before[rel]
    g = Guarded(box.sc)
    for verb in (g.disable_now, g.stop, g.enable, g.start, g.disable):
        for unit in ("ydotool.service", "app-vocalinux@" + "autostart.service", "YDOTOOL.service"):
            with pytest.raises(Refused):
                verb(unit)
    # even a caller-supplied allow-list cannot add them (or anything else)
    wide = Guarded(box.sc, frozenset({"ydotool.service", "aw-server.service", "momentum.service"}))
    assert wide.allowed == frozenset({"momentum.service"})
    for p in (
        box.root.bin / "vocalinux",
        box.root.applications / "vocalinux.desktop",
        box.root.autostart / "vocalinux.desktop",
    ):
        with pytest.raises(Refused, match="never-touch"):
            box.root.check_writable(p)


def test_never_deletes_anything(box):
    box.add_jarvis_console_db()
    before_all = contents(box.home)
    data_before = {
        k: v for k, v in tree(box.home).items() if k.startswith(".local/share/") and "/applications" not in k
    }
    res = go(box, accept_unused_data=True)
    assert res.ok
    after_all = contents(box.home)
    for h in set(before_all):
        assert after_all.count(h) >= before_all.count(h)  # every byte that existed still exists somewhere
    data_after = {
        k: v for k, v in tree(box.home).items() if k.startswith(".local/share/") and "/applications" not in k
    }
    assert data_after == data_before  # data folders: not one entry moved, changed or removed
    ap.restore(box.ctx(accept_unused_data=True), dry_run=False)
    final = contents(box.home)
    for h in set(before_all):
        assert final.count(h) >= before_all.count(h)
    # what the tool wrote is kept too (moved into undone/), not removed
    undone = res.snapshot / "undone"
    assert sorted(p.name for p in undone.rglob("*") if p.is_file()) == [
        "jarvis",
        "jarvis.desktop",
        "jarvis.service",
    ]


def test_restore_round_trips_byte_identically(box):
    before, units = tree(box.home), box.sc.units_state()
    res = go(box)
    assert tree(box.home) != before
    dry = ap.restore(box.ctx())
    assert not dry.changed and any("would put back" in ln for ln in dry.lines)
    assert tree(box.home) != before  # the dry run changed nothing
    back = ap.restore(box.ctx(), dry_run=False)
    assert back.ok, back.lines
    assert tree(box.home) == before
    assert box.sc.units_state() == units
    assert (res.snapshot / "restored.json").exists()


def test_restore_sh_round_trips_byte_identically(box):
    before, units = tree(box.home), box.sc.units_state()
    res = go(box)
    r = subprocess.run(["sh", str(res.snapshot / "restore.sh")], env={"PATH": os.environ["PATH"], "SYSTEMCTL": str(box.sc.script())},
                       capture_output=True, text=True, timeout=60)  # fmt: skip
    assert r.returncode == 0, r.stderr
    assert tree(box.home) == before
    assert box.sc.units_state() == units
    again = subprocess.run(["sh", str(res.snapshot / "restore.sh")], env={"PATH": os.environ["PATH"], "SYSTEMCTL": "/bin/false"},
                           capture_output=True, text=True, timeout=60)  # fmt: skip
    assert again.returncode == 0 and "already restored" in again.stdout
    assert ap.restore(box.ctx(), res.snapshot.name, dry_run=False).lines == [
        f"{res.snapshot.name} is already restored: nothing to do"
    ]
    assert tree(box.home) == before


def test_apply_and_restore_are_idempotent(box):
    before = tree(box.home)
    first = go(box)
    after, units = tree(box.home), box.sc.units_state()
    snaps = sorted(p.name for p in box.root.retired.iterdir())
    box.sc.clear_calls()
    assert build(box.ctx()).steps == []
    second = go(box)
    assert not second.changed and second.snapshot is None and second.ok
    assert tree(box.home) == after and box.sc.units_state() == units and box.sc.changes() == []
    assert sorted(p.name for p in box.root.retired.iterdir()) == snaps
    ap.restore(box.ctx(), dry_run=False)
    box.sc.clear_calls()
    with pytest.raises(Refused, match="nothing to restore"):
        ap.restore(box.ctx(), dry_run=False)
    again = ap.restore(box.ctx(), first.snapshot.name, dry_run=False)
    assert not again.changed and box.sc.changes() == [] and tree(box.home) == before
    # and the whole cycle can run again, into a new snapshot
    third = go(box)
    assert third.ok and third.snapshot != first.snapshot and tree(box.home) == after
    ap.restore(box.ctx(), dry_run=False)
    assert tree(box.home) == before


# ------------------------------------------------------------------------------------------------- refusals / guards
def _cat(override: str):
    return with_add_ons(catalogue.parse(catalogue.builtin_path().read_text(), override=override))


@pytest.mark.parametrize(("override", "unit", "data"), [
    ("[service.vitalis]\nenabled = false\n", "vitalis.service", "vitalis"),
    ("[service.planner]\nstart_at_login = false\n", "momentum.service", "momentum"),
    ("[service.work]\nenabled = false\n", "business-hub.service", "business-hub"),
    ("[service.work]\ndata_dir = \"elsewhere\"\n", "focus-shield.service", "focus-shield"),
])  # fmt: skip
def test_refuses_when_a_data_folder_is_not_covered(box, override, unit, data):
    before = tree(box.home)
    ctx = box.ctx(catalogue=_cat(override))
    p = build(ctx)
    assert any(b.code == "uncovered-data" and unit in b.text and data in b.text for b in p.blockers), (
        p.blockers
    )
    with pytest.raises(Refused, match="uncovered-data"):
        ap.apply(ctx, confirmed=CONFIRM_PHRASE)
    assert tree(box.home) == before and box.sc.changes() == [] and not box.root.retired.exists()


def test_keep_leaves_an_uncovered_app_running(box):
    ctx = box.ctx(catalogue=_cat("[service.vitalis]\nenabled = false\n"), keep=frozenset({"vitalis.service"}))
    res = ap.apply(ctx, confirmed=CONFIRM_PHRASE)
    st = box.sc.units_state()
    assert st["active"]["vitalis.service"] and "momentum.service" not in st["active"]
    assert not res.ok  # honest: an old unit still runs, so this is not "exactly one Jarvis"
    assert [c.ok for c in res.checks if c.name == "units"] == [False]


def test_refuses_when_the_replacement_program_is_missing(box):
    (box.venv / "momentum").chmod(0o644)
    with pytest.raises(Refused, match="program-missing"):
        go(box)
    (box.venv / "pa").unlink()
    assert "pa-missing" in [b.code for b in build(box.ctx()).blockers]
    assert box.sc.changes() == []


def test_separate_assistant_database_blocks_until_accepted(box):
    db = box.add_jarvis_console_db()
    # installed but not running: reported, not blocking (its unit is not being retired)
    idle = build(box.ctx())
    assert [f.level for f in idle.conflicts if f.code == "unused-assistant-data"] == [
        "WARN"
    ] and not idle.blockers
    st = box.sc.state()
    st["enabled"]["jarvis-console.service"] = True
    box.sc.set(**st)
    with pytest.raises(Refused, match="unused-assistant-data"):
        go(box)
    res = go(box, accept_unused_data=True)
    assert res.ok and db.read_text() == "fc records\n"
    assert "jarvis-console.service" not in box.sc.units_state()["enabled"]


def test_refuses_when_the_jarvis_port_is_taken_or_systemctl_is_missing(box):
    box.sc.set(orphan_ports=[28610])
    with pytest.raises(Refused, match="port-busy"):
        go(box)
    box.sc.set(orphan_ports=[])
    with pytest.raises(Refused, match="no-systemctl"):
        go(box, systemctl=NoSystemctl())
    assert box.sc.changes() == []


@pytest.mark.parametrize("step", [
    Step("disable-unit", "aw-server.service", {"enabled": "enabled", "active": "active"}),
    Step("disable-unit", "ydotool.service", {"enabled": "enabled", "active": "active"}),
    Step("disable-unit", "jarvis.service", {"enabled": "enabled", "active": "active"}),
    Step("enable-unit", "momentum.service", {"enabled": "disabled", "active": "inactive"}),
    Step("move", "DATA/momentum/momentum.db", {"kind": "bin"}),
    Step("move", "DATA/momentum", {"kind": "bin"}),
    Step("move", "HOME/.local/bin/../share/vitalis/vitalis.db", {"kind": "bin"}),
    Step("move", "HOME/.local/bin/vocalinux", {"kind": "bin"}),
    Step("write", "CONFIG/systemd/user/ydotool.service", {"content": "x", "mode": 0o644}),
    Step("write", "CONFIG/systemd/user/momentum.service", {"content": "x", "mode": 0o644}),
    Step("write", "/etc/passwd", {"content": "x", "mode": 0o644}),
    Step("move", "HOME/.local/bin/uv", {"kind": "bin"}),
    Step("move", "HOME/.local/share/applications/kitty.desktop", {"kind": "desktop"}),
    Step("write", "HOME/.local/bin/uv", {"content": "x", "mode": 0o755}),
    Step("write", "HOME/.config/autostart/jarvis.desktop", {"content": "x", "mode": 0o644}),
    Step("rm", "HOME/.local/bin/uv", {}),
])  # fmt: skip
def test_a_tampered_plan_is_refused_before_any_change(box, step):
    before = tree(box.home)
    ctx = box.ctx()
    p = build(ctx)
    t = (
        step.target.replace("DATA", str(box.root.data))
        .replace("CONFIG", str(box.root.config))
        .replace("HOME", str(box.home))
    )
    p.steps.append(Step(step.kind, t, step.detail))
    with pytest.raises(Refused):
        ap.apply(ctx, confirmed=CONFIRM_PHRASE, plan=p)
    assert tree(box.home) == before and box.sc.changes() == [] and not box.root.retired.exists()


def test_a_tampered_manifest_is_refused_on_restore(box):
    res = go(box)
    after = tree(box.home)
    mf = res.snapshot / "manifest.json"
    good = mf.read_text()
    box.sc.clear_calls()
    for kind, target, detail in (
        ("disable-unit", "ydotool.service", {"enabled": "disabled", "active": "inactive"}),
        ("disable-unit", "aw-server.service", {"enabled": "enabled", "active": "active"}),
        (
            "move",
            str(box.root.data / "momentum" / "momentum.db"),
            {"to": str(res.snapshot / "files" / "bin" / "x")},
        ),
        ("move", str(box.root.bin / "uv2"), {"to": str(box.root.data / "vitalis" / "vitalis.db")}),
        ("write", "/etc/cron.d/x", {}),
        ("write", str(box.root.bin / "uv"), {}),
        ("move", str(box.root.bin / "uv"), {"to": str(res.snapshot / "files" / "bin" / "uv")}),
    ):
        m = json.loads(good)
        m["steps"].append({"kind": kind, "target": target, "detail": detail, "done": True})
        mf.write_text(json.dumps(m))
        with pytest.raises(Refused):
            ap.restore(box.ctx(), dry_run=False)
        assert tree(box.home) == after and box.sc.changes() == []
    m = json.loads(good)
    m["root"]["home"] = "/somewhere/else"
    mf.write_text(json.dumps(m))
    with pytest.raises(Refused, match="was made for"):
        ap.restore(box.ctx(), dry_run=False)


def test_symlinked_entry_folder_is_refused(box, tmp_path):
    real = tmp_path / "elsewhere"
    real.mkdir()
    os.rename(box.root.bin, real / "bin")
    os.symlink(real / "bin", box.root.bin)
    with pytest.raises(Refused, match="symlink"):
        go(box)
    assert box.sc.changes() == []


# -------------------------------------------------------------------------------------------- failures and old files
def test_a_failure_part_way_stops_and_restores_cleanly(box):
    before, units = tree(box.home), box.sc.units_state()
    box.sc.set(fail=["daemon-reload"])
    res = go(box)
    assert not res.ok and any(ln.startswith("STOPPED") for ln in res.lines)
    m = json.loads((res.snapshot / "manifest.json").read_text())
    assert not m["finished"] and m["steps"][-1]["done"] is False
    box.sc.set(fail=[])
    back = ap.restore(box.ctx(), dry_run=False)
    assert back.ok and tree(box.home) == before and box.sc.units_state() == units


def test_restore_sh_after_a_failure_part_way(box):
    before, units = tree(box.home), box.sc.units_state()
    (box.root.applications / "jarvis.desktop").write_text("[Desktop Entry]\nName=Mine\nExec=/usr/bin/true\n")
    before = tree(box.home)
    box.sc.set(fail=["disable"])  # stops at the very first step: nothing was moved or written yet
    res = go(box)
    assert not res.ok
    box.sc.set(fail=[])
    r = subprocess.run(["sh", str(res.snapshot / "restore.sh")], env={"PATH": os.environ["PATH"], "SYSTEMCTL": str(box.sc.script())},
                       capture_output=True, text=True, timeout=60)  # fmt: skip
    assert r.returncode == 0, r.stderr
    assert tree(box.home) == before and box.sc.units_state() == units


def test_an_existing_jarvis_menu_entry_is_set_aside_and_comes_back(box):
    mine = box.root.applications / "jarvis.desktop"
    mine.write_text("[Desktop Entry]\nName=Mine\nExec=/usr/bin/true\n")
    before = tree(box.home)
    res = go(box)
    assert res.ok and "X-Jarvis-Managed-By=pa switchover" in mine.read_text()
    assert (
        (res.snapshot / "replaced" / "applications" / "jarvis.desktop")
        .read_text()
        .startswith("[Desktop Entry]\nName=Mine")
    )
    ap.restore(box.ctx(), dry_run=False)
    assert tree(box.home) == before


def test_the_app_shells_own_menu_entry_and_an_installed_unit_are_kept(box):
    mine = box.root.applications / "jarvis.desktop"
    mine.write_text("[Desktop Entry]\nName=Jarvis\nExec=/x/pa app\nX-Jarvis-Managed-By=pa app\n")
    unit = box.root.units / "jarvis.service"
    unit.write_text(
        "# managed-by: jarvis-console install-linux.sh\n[Service]\nExecStart=/x/pa services run\n\n[Install]\nWantedBy=default.target\n"
    )
    res = go(box)
    assert res.ok and "pa app" in mine.read_text() and "install-linux.sh" in unit.read_text()
    assert not (res.snapshot / "replaced").exists()


def test_restore_keeps_a_newer_file_and_says_so(box):
    res = go(box)
    (box.root.bin / "jarvis-voice").write_text("#!/bin/sh\n# something new the owner put here\n")
    back = ap.restore(box.ctx(), dry_run=False)
    assert not back.ok and any("PROBLEM" in ln and "jarvis-voice" in ln for ln in back.lines)
    assert "something new" in (box.root.bin / "jarvis-voice").read_text()
    assert (res.snapshot / "files" / "bin" / "jarvis-voice").exists()  # the old one is still safe
    assert not (res.snapshot / "restored.json").exists()


def _db(p, version, word):
    p.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(p)) as c, c:
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("CREATE TABLE IF NOT EXISTS t(x)")
        c.execute("INSERT INTO t VALUES(?)", (word,))
        c.execute(f"PRAGMA user_version={version}")


def _words(p):
    with closing(sqlite3.connect(p)) as c:
        return [r[0] for r in c.execute("SELECT x FROM t")], c.execute("PRAGMA user_version").fetchone()[0]


def test_old_databases_are_copied_and_can_come_back_after_a_restore(box):
    """Jarvis upgraded the planner's data (2 -> 3); after a restore the old planner refused it."""
    db = box.root.data / "momentum" / "app.db"
    db.unlink(missing_ok=True)
    _db(db, 2, "before")
    res = go(box)
    assert _words(res.snapshot / "databases" / "momentum" / "app.db") == (["before"], 2)
    _db(db, 3, "added under Jarvis")
    script = ["sh", str(res.snapshot / "old-data.sh")]
    env = {"PATH": os.environ["PATH"], "SYSTEMCTL": str(box.sc.script())}
    early = subprocess.run(script, env=env, capture_output=True, text=True, timeout=60)
    assert early.returncode == 1 and "restore first" in early.stderr and _words(db)[1] == 3
    back = ap.restore(box.ctx(), dry_run=False)
    assert back.ok and any("momentum: its data was upgraded (2 -> 3)" in ln for ln in back.lines)
    assert (
        any("old-data.sh" in ln for ln in back.lines) and _words(db)[1] == 3
    )  # restore itself leaves the data alone
    r = subprocess.run(script, env=env, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert _words(db) == (["before"], 2)
    assert _words(res.snapshot / "newer-data" / "momentum" / "app.db") == (
        ["before", "added under Jarvis"],
        3,
    )
    assert box.sc.units_state()["active"].get("momentum.service")
    again = subprocess.run(script, env=env, capture_output=True, text=True, timeout=60)
    assert again.returncode == 0 and "already done" in again.stdout and _words(db) == (["before"], 2)


def test_restore_says_nothing_about_data_that_was_not_upgraded(box):
    db = box.root.data / "momentum" / "app.db"
    db.unlink(missing_ok=True)
    _db(db, 2, "before")
    go(box)
    assert not any("upgraded" in ln for ln in ap.restore(box.ctx(), dry_run=False).lines)


def test_jarvis_does_not_start_when_a_database_cannot_be_copied(box):
    db = box.root.data / "momentum" / "app.db"
    db.parent.mkdir(parents=True, exist_ok=True)
    db.write_bytes(b"not a database at all, " * 100)
    res = go(box)
    assert not res.ok and any("STOPPED" in ln and "could not be copied" in ln for ln in res.lines)
    assert not box.sc.units_state()["active"].get("jarvis.service")


# --------------------------------------------------------------------------------------------------------------- CLI
def _pa(box, capsys, *args):
    argv = [
        "switchover",
        *args,
        "--root",
        str(box.home),
        "--systemctl",
        str(box.sc.script()),
        "--pa",
        str(box.venv / "pa"),
    ]
    ns = pa_cli.build_parser().parse_args(argv)
    rc = ns.func(ns)
    out = capsys.readouterr()
    return rc, out.out + out.err


def test_cli_is_a_dry_run_unless_apply_and_the_phrase(box, capsys, monkeypatch):
    monkeypatch.setattr(
        "personal_assistant.switchover.cli.make_ctx", lambda a, _m=so_cli.make_ctx: _with_probe(_m(a), box)
    )
    real_load = catalogue.load
    monkeypatch.setattr(catalogue, "load", lambda *a, **k: with_add_ons(real_load(*a, **k)))
    before = tree(box.home)
    rc, out = _pa(box, capsys, "plan")
    assert rc == 0 and "Dry run: nothing was changed" in out and "OLD    momentum.service" in out
    assert "NEVER  ydotool.service" in out and "canary-value-7731" not in out
    rc, out = _pa(box, capsys, "apply")
    assert rc == 0 and "Dry run" in out
    assert tree(box.home) == before and box.sc.changes() == []
    monkeypatch.setattr("builtins.input", lambda prompt="": "yes")
    rc, out = _pa(box, capsys, "apply", "--apply")
    assert rc == 2 and "not confirmed" in out
    assert tree(box.home) == before and box.sc.changes() == []
    rc, out = _pa(box, capsys, "status")
    assert rc == 3 and "Exactly one Jarvis: NO" in out
    monkeypatch.setattr("builtins.input", lambda prompt="": CONFIRM_PHRASE)
    rc, out = _pa(box, capsys, "apply", "--apply")
    assert rc == 0, out
    assert "Exactly one Jarvis: yes" in out
    rc, out = _pa(box, capsys, "status", "--json")
    assert rc == 0 and json.loads(out)["one_jarvis"] is True and len(json.loads(out)["snapshots"]) == 1
    rc, out = _pa(box, capsys, "restore")
    assert rc == 0 and "Dry run" in out and "would put back" in out
    rc, out = _pa(box, capsys, "restore", "--apply")
    assert rc == 0 and "restored" in out
    assert tree(box.home) == before
    rc, out = _pa(box, capsys, "plan", "--keep", "ydotool.service")
    assert rc == 2 and "not an old unit" in out


def _with_probe(ctx, box):
    ctx.probe = box.sc.probe
    ctx.now = box.now
    return ctx


def test_cli_root_without_systemctl_can_never_apply(box, capsys, monkeypatch):
    monkeypatch.setattr("personal_assistant.switchover.inventory.tcp_probe", lambda port: False)
    monkeypatch.setattr("builtins.input", lambda prompt="": CONFIRM_PHRASE)
    before = tree(box.home)
    ns = pa_cli.build_parser().parse_args(
        ["switchover", "apply", "--apply", "--root", str(box.home), "--pa", str(box.venv / "pa")]
    )
    rc = ns.func(ns)
    out = capsys.readouterr()
    assert rc == 2 and "no-systemctl" in out.out and "Refused" in out.err
    assert tree(box.home) == before


def test_verify_before_the_switch_says_no(box):
    checks = verify(box.ctx())
    assert not one_jarvis(checks)
    assert {c.name for c in checks if c.ok is False} >= {
        "units",
        "jarvis.service",
        "old ports",
        "menu entry",
        "launcher",
    }


def test_refuses_a_pa_that_cannot_run_the_services_manager(box):
    """The user's trial install has `pa` but no `pa services`: jarvis.service would crash-loop with the old units
    already stopped. Found on the real machine's read-only plan."""
    (box.venv / "pa").write_text('#!/bin/sh\n[ "$1" = services ] && exit 2\nexit 0\n')
    before = tree(box.home)
    p = build(box.ctx())
    assert [b.code for b in p.blockers] == ["pa-too-old"]
    with pytest.raises(Refused):
        go(box)
    assert box.sc.changes() == [] and tree(box.home) == before
    (box.venv / "pa").write_text("#!/bin/sh\nexit 0\n")
    assert build(box.ctx()).blockers == []
