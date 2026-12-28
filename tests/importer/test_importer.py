# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
"""`pa import`: inventory, dry run, apply, idempotence, mapping, categories, secrets, report hygiene and undo, on SYNTHETIC
copies of every old app (tests/importer/synth.py). Nothing here reads the user's real folders: HOME is a temp tree."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from tests.importer import synth

from personal_assistant import cli as pa_cli
from personal_assistant.importer import discover
from personal_assistant.importer import run as imp

APPS = ("momentum", "vitalis", "business-hub", "focus-shield", "personal-assistant")


@pytest.fixture
def world(tmp_path):
    w = synth.build_world(tmp_path / "home")
    w["state"] = tmp_path / "state"
    return w


def opts(w, *, apply=False, only=None):
    return imp.Options(
        source_root=w["share"], target_root=w["target_root"], state_dir=w["state"], apply=apply, only=only
    )


def q(path: Path, sql: str, *args):
    c = sqlite3.connect(path)
    try:
        return c.execute(sql, args).fetchall()
    finally:
        c.close()


def n(path: Path, table: str, where: str = "1") -> int:
    return int(q(path, f"SELECT count(*) FROM {table} WHERE {where}")[0][0])  # noqa: S608


def all_text(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)


# ------------------------------------------------------------------------------------------------------ discovery
def test_inventory_lists_apps_sizes_and_flags_secrets_without_reading_them(world):
    found = {f.app: f for f in discover.inventory(world["share"])}
    assert set(APPS) <= set(found)
    for app in APPS:
        f = found[app]
        assert f.db is not None and f.db_bytes > 0
        names = {x.name: x for x in f.files}
        assert names["api_token"].secret and names["api_token"].size == len(synth.FAKE_TOKEN)
    assert found["personal-assistant"].files and any(
        x.name == "host_hash.key" and x.secret for x in found["personal-assistant"].files
    )
    # the Jarvis sandbox inside the assistant folder is not part of the old assistant's data
    assert not any(x.name.startswith("console") for x in found["personal-assistant"].files)
    assert synth.FAKE_TOKEN not in all_text([f.as_dict() for f in found.values()])


def test_default_roots_follow_the_fake_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.delenv("PA_CONSOLE_PORT_OFFSET", raising=False)
    assert imp.default_source_root() == tmp_path / ".local" / "share"
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    assert imp.default_source_root() == tmp_path / "xdg"
    assert (
        imp.default_target_root() == tmp_path / "xdg" / "personal-assistant" / "console" / "sandbox" / "data"
    )


def test_symlinked_app_folder_or_db_is_not_followed(tmp_path):
    share = tmp_path / "share"
    other = tmp_path / "elsewhere"
    synth.make_db("vitalis", other / "app.db").close()
    share.mkdir()
    (share / "vitalis").symlink_to(other)
    (share / "momentum").mkdir()
    (share / "momentum" / "app.db").symlink_to(other / "app.db")
    found = {f.app: f for f in discover.inventory(share)}
    assert found["vitalis"].db is None and "symlink" in found["vitalis"].note
    assert found["momentum"].db is None and "symlink" in found["momentum"].note


# ------------------------------------------------------------------------------------------------------ dry run
def test_dry_run_is_the_default_and_writes_nothing(world):
    src_before = synth.tree_hashes(world["share"] / "momentum")
    dst_before = {a: synth.tree_hashes(p.parent) for a, p in world["dst"].items()}
    rep = imp.run_import(opts(world))
    assert rep["mode"] == "dry-run"
    for app in APPS:
        a = rep["apps"][app]
        assert a["status"] == "ok", (app, a)
        assert sum(t["imported"] for t in a["tables"].values()) > 300, app  # a real simulation, not a guess
        assert synth.tree_hashes(world["dst"][app].parent) == dst_before[app]
    assert synth.tree_hashes(world["share"] / "momentum") == src_before
    assert not list(world["state"].glob("**/tmp-*"))  # the private copies are gone


# ------------------------------------------------------------------------------------------------------ apply
@pytest.fixture
def applied(world):
    hashes = {a: synth.tree_hashes(p.parent) for a, p in world["src"].items()}
    before = {a: synth.count_rows(sqlite3.connect(p)) for a, p in world["dst"].items()}
    rep = imp.run_import(opts(world, apply=True))
    world["rep"] = rep
    world["src_hashes"] = hashes
    world["dst_before"] = before
    return world


def test_apply_copies_every_app_and_leaves_sources_identical(applied):
    w, rep = applied, applied["rep"]
    assert rep["mode"] == "apply"
    for app in APPS:
        a = rep["apps"][app]
        assert a["status"] == "ok", (app, a)
        assert a["verify"]["integrity"] == "ok" and a["verify"]["foreign_key_violations"] == 0
        assert a["verify"]["counts_match"] is True
        assert synth.tree_hashes(w["src"][app].parent) == w["src_hashes"][app], app
        for t, c in a["tables"].items():  # every source row is accounted for
            assert c["source"] == c["imported"] + c["already"] + c["matched"] + sum(c["skipped"].values()), (
                app,
                t,
                c,
            )
    m = w["dst"]["momentum"]
    assert n(m, "tasks") == 1 + 150  # the suite's own task + 150 good ones; 3 corrupt rows skipped
    sk = rep["apps"]["momentum"]["tables"]["tasks"]["skipped"]
    assert sum(sk.values()) == 3 and any("check" in k for k in sk) and any("text encoding" in k for k in sk)
    assert any("parent row" in k for k in sk)
    goals = rep["apps"]["momentum"]["tables"]["goals"]["skipped"]
    assert any("unconfirmed proposal" in k for k in goals)  # the suite's confirm gate still applies


def test_excluded_tables_and_secrets_never_reach_the_target(applied):
    w, rep = applied, applied["rep"]
    m = w["dst"]["momentum"]
    for t in ("settings", "llm_calls", "notifications", "reminder_instances", "audit_log"):
        assert n(m, t) == 0, t
        assert t in rep["apps"]["momentum"]["excluded"]
    assert n(w["dst"]["vitalis"], "profile") == 0 and n(w["dst"]["vitalis"], "settings") == 0
    assert n(w["dst"]["personal-assistant"], "settings") == 0
    assert n(w["dst"]["personal-assistant"], "doc_sources") == 0
    for app, p in w["dst"].items():
        folder = p.parent
        assert not (folder / "api_token").exists() and not (folder / "host_hash.key").exists()
        for f in folder.rglob("*"):
            if f.is_file():
                assert synth.FAKE_TOKEN.encode() not in f.read_bytes(), (app, f)


def test_report_and_saved_files_hold_no_content(applied):
    w, rep = applied, applied["rep"]
    blob = all_text(rep)
    assert synth.MARK not in blob and synth.FAKE_TOKEN not in blob
    saved = list(w["state"].glob("imports/*.json"))
    assert saved and all(synth.MARK not in f.read_text() for f in saved)
    assert all(oct(f.stat().st_mode & 0o777) == "0o600" for f in saved)


def test_values_survive_unicode_nulls_huge_text_and_links(applied):
    w = applied
    m = w["dst"]["momentum"]
    titles = {r[0] for r in q(m, "SELECT title FROM tasks")}
    for u in synth.UNI:
        assert any(u in t for t in titles), u
    assert n(m, "tasks", "mvv IS NULL") == n(m, "tasks")  # NULLs stay NULL
    assert q(m, "SELECT max(length(raw_text)) FROM captures")[0][0] >= 7980  # big but legal text kept whole
    # the task -> project -> goal chain points at the same logical rows after id remapping
    src = synth.make_db  # noqa: F841  (schema helper unused here)
    s = sqlite3.connect(w["src"]["momentum"])
    pairs_src = set(s.execute("SELECT t.title, p.title FROM tasks t JOIN projects p ON p.id=t.project_id"))
    pairs_dst = set(q(m, "SELECT t.title, p.title FROM tasks t JOIN projects p ON p.id=t.project_id"))
    assert pairs_src - {(t, p) for t, p in pairs_src if not isinstance(t, str)} <= pairs_dst
    deps_src = set(
        s.execute(
            "SELECT a.title, b.title FROM task_deps d JOIN tasks a ON a.id=d.task_id JOIN tasks b ON b.id=d.depends_on_id"
        )
    )
    deps_dst = set(
        q(
            m,
            "SELECT a.title, b.title FROM task_deps d JOIN tasks a ON a.id=d.task_id JOIN tasks b ON b.id=d.depends_on_id",
        )
    )
    assert deps_src == deps_dst and len(deps_dst) == 30
    # the proposal <-> task cycle is closed after the fix-up pass
    cyc = q(m, "SELECT t.title FROM proposals p JOIN tasks t ON t.id=p.dedupe_of_task_id")
    assert len(cyc) == 1 and "task 3 " in cyc[0][0]
    assert n(m, "proposals", "target_id IS NOT NULL") == 0  # ambiguous links are cleared, never guessed
    # business-hub: leads <-> deals cycle and the polymorphic note link
    fh = w["dst"]["business-hub"]
    assert n(fh, "leads", "status='accepted' AND accepted_deal_id IS NOT NULL") == 10
    linked = q(
        fh, "SELECT count(*) FROM leads l JOIN deals d ON d.id=l.accepted_deal_id WHERE d.origin_lead_id=l.id"
    )
    assert linked[0][0] == 10
    assert (
        q(fh, "SELECT count(*) FROM notes n JOIN leads l ON l.id=n.source_ref_id WHERE n.source='lead'")[0][0]
        == 10
    )
    # vitalis: decided proposals keep their decision, and health rows keep their confirmed origin
    v = w["dst"]["vitalis"]
    assert (
        n(v, "proposals", "status='accepted'") == 45
        and n(v, "symptom_log", "origin_proposal_id IS NOT NULL") == 40
    )
    assert (
        n(w["dst"]["focus-shield"], "life_logs", "kind='relationship_time'") == 30
    )  # relationship rows kept as they are


def test_duplicate_natural_keys_keep_the_suite_row(applied):
    w, rep = applied, applied["rep"]
    m = w["dst"]["momentum"]
    assert q(m, "SELECT body FROM context_sections WHERE section='identity'") == [("suite own body",)]
    assert rep["apps"]["momentum"]["tables"]["context_sections"]["matched"] == 1
    assert n(w["dst"]["vitalis"], "sleep_log", "night_of='2026-01-01'") == 1
    fg = w["dst"]["focus-shield"]
    assert n(fg, "distraction_categories", "name='YouTube'") == 1
    # logs of the matched category attach to the suite's existing row
    yt = q(fg, "SELECT id FROM distraction_categories WHERE name='YouTube'")[0][0]
    assert n(fg, "distraction_logs", f"category_id={yt}") == 25
    assert q(w["dst"]["business-hub"], "SELECT name FROM organisations WHERE domain='org0.example'") == [
        ("suite own org",)
    ]


def test_assistant_categories_are_kept_or_classified(world):
    # source at the suite's own version: sealed rows and explicit categories exist there
    w = synth.build_world(world["share"].parent.parent / "home2", versions={"personal-assistant": 16})
    rep = imp.run_import(imp.Options(source_root=w["share"], target_root=w["target_root"], state_dir=world["state"],
                                     apply=True, only=("personal-assistant",)))  # fmt: skip
    t = rep["apps"]["personal-assistant"]["tables"]["memories"]
    assert any("sealed" in k for k in t["skipped"]) and any("check" in k for k in t["skipped"])
    d = w["dst"]["personal-assistant"]
    rows = q(d, "SELECT text, category, classified FROM memories WHERE text LIKE ?", synth.MARK + "%")
    assert rows and all(c in ("health", "relationship", "general") for _, c, _ in rows)
    for text, cat, _classified in rows:
        if synth.HEALTH_TEXT in text:
            assert cat == "health"
        if synth.REL_TEXT in text:
            assert cat in ("relationship", "health")  # tagged, never downgraded to general
    assert n(d, "memories", "text_enc IS NOT NULL") == 0
    # injection audit F5: imported memories are not trusted as the user's words until the user reviews them
    assert n(d, "memories", f"text LIKE '{synth.MARK}%' AND origin <> 'assistant'") == 0


def test_old_assistant_rows_without_categories_are_classified(applied):
    d = applied["dst"]["personal-assistant"]
    cats = dict(
        (txt, (c, k))
        for txt, c, k in q(
            d, "SELECT text, category, classified FROM memories WHERE text LIKE ?", synth.MARK + "%"
        )
    )
    assert cats
    for text, (cat, classified) in cats.items():
        if synth.HEALTH_TEXT in text:
            assert cat == "health"
        elif synth.REL_TEXT in text:
            assert cat == "relationship"
        elif synth.FEEL_TEXT in text or synth.INSTR_TEXT in text:
            assert classified == 0  # waits for the user's tag, like a fresh memory
        else:
            assert cat == "general" and classified == 1
    tagged = q(d, "SELECT categories FROM messages WHERE content LIKE ?", f"%{synth.HEALTH_TEXT}%")
    assert tagged and all(json.loads(c) == ["health"] for (c,) in tagged)


# ------------------------------------------------------------------------------------------------------ idempotence
def test_second_apply_adds_nothing(applied):
    w = applied
    counts = {a: synth.count_rows(sqlite3.connect(p)) for a, p in w["dst"].items()}
    rep2 = imp.run_import(opts(w, apply=True))
    for app in APPS:
        tables = rep2["apps"][app]["tables"]
        assert sum(t["imported"] for t in tables.values()) == 0, app
        assert sum(t["already"] for t in tables.values()) > 300, app
    assert {a: synth.count_rows(sqlite3.connect(p)) for a, p in w["dst"].items()} == counts


def test_new_rows_in_the_live_app_come_over_on_the_next_run(applied):
    w = applied
    c = sqlite3.connect(w["src"]["focus-shield"])
    c.execute("INSERT INTO life_logs(kind, local_date, minutes, created_utc) VALUES('gym','2026-12-22',45,1)")
    c.commit()
    c.close()
    rep = imp.run_import(opts(w, apply=True, only=("focus-shield",)))
    assert rep["apps"]["focus-shield"]["tables"]["life_logs"]["imported"] == 1
    assert set(rep["apps"]) == {"focus-shield"}


# ------------------------------------------------------------------------------------------------------ backup + undo
def test_targets_are_backed_up_first_and_undo_removes_only_imported_rows(applied):
    w, rep = applied, applied["rep"]
    for app in APPS:
        b = rep["apps"][app]["backup"]
        assert b and any(Path(b).glob("*.db")), app
        assert not Path(b).is_relative_to(w["dst"][app].parent)
    out = imp.undo(rep["run_id"], target_root=w["target_root"], state_dir=w["state"])
    for app in APPS:
        assert out["apps"][app]["kept"] == {}, (app, out["apps"][app])  # nothing in the suite depends on them
        assert synth.count_rows(sqlite3.connect(w["dst"][app])) == w["dst_before"][app] + _kept(out, app), app
    m = w["dst"]["momentum"]
    assert q(m, "SELECT title FROM tasks") == [("suite own task",)]
    assert q(m, "SELECT body FROM context_sections") == [("suite own body",)]
    # and a fresh import after the undo brings everything back
    rep3 = imp.run_import(opts(w, apply=True))
    assert sum(t["imported"] for t in rep3["apps"]["momentum"]["tables"].values()) == sum(
        t["imported"] for t in rep["apps"]["momentum"]["tables"].values()
    )


def _kept(out, app) -> int:
    return sum(out["apps"][app]["kept"].values())


def test_undo_keeps_rows_the_suite_built_on(applied):
    w, rep = applied, applied["rep"]
    m = w["dst"]["momentum"]
    pid = q(m, "SELECT id FROM projects WHERE title LIKE ? LIMIT 1", synth.MARK + "%")[0][0]
    c = sqlite3.connect(m)
    c.execute(
        "INSERT INTO tasks(project_id,title,next_action,created_utc,updated_utc) VALUES(?,?,?,?,?)",
        (pid, "new in jarvis", "n", 1, 1),
    )
    c.commit()
    c.close()
    out = imp.undo(rep["run_id"], target_root=w["target_root"], state_dir=w["state"])
    assert out["apps"]["momentum"]["kept"].get("projects", 0) >= 1
    assert q(m, "SELECT project_id FROM tasks WHERE title='new in jarvis'") == [(pid,)]


def test_undo_rejects_a_bad_run_id(world):
    with pytest.raises(imp.ImportRefused):
        imp.undo("../../etc", target_root=world["target_root"], state_dir=world["state"])


# ------------------------------------------------------------------------------------------------------ versions
def test_older_schemas_import_and_newer_ones_are_refused(tmp_path):
    w = synth.build_world(
        tmp_path / "home",
        versions={"momentum": 1, "business-hub": 2, "focus-shield": 1, "personal-assistant": 4},
    )
    rep = imp.run_import(
        imp.Options(
            source_root=w["share"], target_root=w["target_root"], state_dir=tmp_path / "s", apply=True
        )
    )
    for app in ("momentum", "business-hub", "focus-shield", "personal-assistant"):
        assert rep["apps"][app]["status"] == "ok", (app, rep["apps"][app])
    assert (
        n(w["dst"]["business-hub"], "applications", "next_step IS NULL") == 10
    )  # a column the old app never had
    c = sqlite3.connect(w["src"]["vitalis"])
    c.execute("PRAGMA user_version=99")
    c.commit()
    c.close()
    rep = imp.run_import(
        imp.Options(
            source_root=w["share"], target_root=w["target_root"], state_dir=tmp_path / "s", only=("vitalis",)
        )
    )
    assert rep["apps"]["vitalis"]["status"] == "refused" and "newer" in rep["apps"]["vitalis"]["reason"]


def test_missing_target_app_db_is_skipped_with_a_reason(world):
    world["dst"]["vitalis"].unlink()
    rep = imp.run_import(opts(world, only=("vitalis",)))
    assert rep["apps"]["vitalis"]["status"] == "skipped" and "start" in rep["apps"]["vitalis"]["reason"]


def test_same_folder_as_source_and_target_is_refused(world):
    with pytest.raises(imp.ImportRefused):
        imp.run_import(
            imp.Options(source_root=world["share"], target_root=world["share"], state_dir=world["state"])
        )


def test_only_accepts_known_names(world):
    with pytest.raises(imp.ImportRefused):
        imp.run_import(opts(world, only=("momentum", "nope")))
    rep = imp.run_import(opts(world, only=("assistant", "planner")))
    assert set(rep["apps"]) == {"personal-assistant", "momentum"}


# ------------------------------------------------------------------------------------------------------ cli
def test_cli_dry_run_by_default(world, capsys):
    rc = pa_cli.main(
        ["import", "--from", str(world["share"]), "--to", str(world["target_root"]), "--only", "focus-shield"]
    )
    out = capsys.readouterr().out
    assert rc == 0 and "dry run" in out.lower() and "--apply" in out
    assert synth.MARK not in out and synth.FAKE_TOKEN not in out
    assert n(world["dst"]["focus-shield"], "life_logs") == 0


def test_cli_apply_then_undo(world, capsys, monkeypatch):
    monkeypatch.setenv("XDG_STATE_HOME", str(world["state"]))
    rc = pa_cli.main(["import", "--apply", "--json", "--from", str(world["share"]), "--to", str(world["target_root"]),
                      "--only", "focus-shield"])  # fmt: skip
    rep = json.loads(capsys.readouterr().out)
    assert rc == 0 and n(world["dst"]["focus-shield"], "life_logs") == 60
    rc = pa_cli.main(["import", "--undo", rep["run_id"], "--to", str(world["target_root"])])
    assert rc == 0 and n(world["dst"]["focus-shield"], "life_logs") == 0


def test_backup_makes_private_sqlite_copies(world):
    out = imp.backup_target(world["dst"]["vitalis"].parent, world["state"] / "b", "pre-import")
    copy = out / "app.db"
    assert copy.is_file() and oct(copy.stat().st_mode & 0o777) == "0o600"
    assert n(copy, "sleep_log") == 1


def test_a_locked_target_stops_that_app_cleanly(world):
    c = sqlite3.connect(world["dst"]["focus-shield"], timeout=0)
    c.execute("BEGIN EXCLUSIVE")  # the suite app holds the write lock for the whole run
    try:
        import personal_assistant.importer.run as runmod

        real = runmod._connect_target

        def quick(path):
            conn = real(path)
            conn.execute("PRAGMA busy_timeout=50")
            return conn

        runmod._connect_target = quick
        try:
            rep = imp.run_import(opts(world, apply=True, only=("focus-shield",)))
        finally:
            runmod._connect_target = real
    finally:
        c.execute("ROLLBACK")
        c.close()
    a = rep["apps"]["focus-shield"]
    assert a["status"] in ("failed",), a["status"]
    assert "re-run" in a["reason"]
    rep2 = imp.run_import(opts(world, apply=True, only=("focus-shield",)))
    assert rep2["apps"]["focus-shield"]["status"] == "ok"
    assert n(world["dst"]["focus-shield"], "life_logs") == 60


def test_undo_leaves_edited_rows_and_reused_rowids_alone(applied):
    w, rep = applied, applied["rep"]
    m = w["dst"]["momentum"]
    c = sqlite3.connect(m)
    edited = c.execute(
        "SELECT id FROM tasks WHERE title LIKE ? ORDER BY id LIMIT 1", (synth.MARK + "%",)
    ).fetchone()[0]
    c.execute("UPDATE tasks SET status='done' WHERE id=?", (edited,))  # the user finished it in Jarvis
    # the user deletes the newest imported reminder, and Jarvis then reuses its rowid for a new one of its own
    top = c.execute("SELECT max(id) FROM reminders").fetchone()[0]
    c.execute("DELETE FROM reminders WHERE id=?", (top,))
    c.execute("INSERT INTO reminders(id,title,fire_local,class,created_utc) VALUES(?,?,?,?,?)",
              (top, "jarvis own reminder", "2026-12-25T09:00", "explicit", 1))  # fmt: skip
    c.commit()
    c.close()
    out = imp.undo(rep["run_id"], target_root=w["target_root"], state_dir=w["state"])
    assert q(m, "SELECT title FROM reminders WHERE id=?", top) == [("jarvis own reminder",)]
    assert q(m, "SELECT status FROM tasks WHERE id=?", edited) == [("done",)]
    assert out["apps"]["momentum"]["kept_why"].get("changed since the import", 0) >= 1
    assert q(m, "PRAGMA foreign_key_check") == []


def test_undo_respects_undeclared_links(applied):
    """A Jarvis reminder for an imported medicine links by (target_table, target_id) only: the medicine must stay."""
    w, rep = applied, applied["rep"]
    v = w["dst"]["vitalis"]
    med = q(v, "SELECT id FROM medications ORDER BY id LIMIT 1")[0][0]
    c = sqlite3.connect(v)
    c.execute("INSERT INTO reminders(target_table,target_id,title,fire_local,class,created_utc) VALUES(?,?,?,?,?,?)",
              ("medications", med, "jarvis pill reminder", "2026-12-25T08:00", "explicit", 1))  # fmt: skip
    c.commit()
    c.close()
    out = imp.undo(rep["run_id"], target_root=w["target_root"], state_dir=w["state"])
    assert q(v, "SELECT count(*) FROM medications WHERE id=?", med) == [(1,)]
    assert out["apps"]["vitalis"]["kept"].get("medications") == 1
    # its own med events were imported rows: removed, while the medicine stays
    assert out["apps"]["vitalis"]["kept"].get("med_events", 0) == 0


def test_undo_with_a_kept_row_inside_a_cycle_commits_cleanly(applied):
    """proposals.dedupe_of_task_id closes a cycle (filled by a fix-up). If the proposal must stay, its task must too."""
    w, rep = applied, applied["rep"]
    m = w["dst"]["momentum"]
    pid, tid = q(m, "SELECT id, dedupe_of_task_id FROM proposals WHERE dedupe_of_task_id IS NOT NULL")[0]
    c = sqlite3.connect(m)
    c.execute(
        "INSERT INTO task_events(task_id,event,actor,created_utc) VALUES(?,?,?,?)", (tid, "done", "user", 1)
    )
    c.commit()
    c.close()
    out = imp.undo(rep["run_id"], target_root=w["target_root"], state_dir=w["state"])
    assert q(m, "SELECT count(*) FROM tasks WHERE id=?", tid) == [(1,)]
    assert out["apps"]["momentum"]["kept"].get("tasks", 0) >= 1
    assert q(m, "PRAGMA foreign_key_check") == [] and q(m, "PRAGMA integrity_check") == [("ok",)]


def test_hot_rollback_journal_is_refused(world):
    j = world["src"]["focus-shield"].with_name("app.db-journal")
    j.write_bytes(b"\xd9\xd5\x05\xf9\x20\xa1\x63\xd7" + b"\0" * 504)
    try:
        rep = imp.run_import(opts(world, only=("focus-shield",)))
    finally:
        j.unlink()
    assert (
        rep["apps"]["focus-shield"]["status"] == "refused"
        and "journal" in rep["apps"]["focus-shield"]["reason"]
    )
