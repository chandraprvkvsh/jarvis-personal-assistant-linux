# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
from __future__ import annotations

import ast

from personal_assistant.coexist import hotkey as hk

from .fakes import VOC, FakeGsettings

PA = "/home/u/.venv/bin/pa"


def _run(mode: str, fake: FakeGsettings, **kw) -> tuple[int, str]:
    lines: list[str] = []
    rc = hk.run_cli(
        mode=mode, dry_run=kw.get("dry_run", False), yes=kw.get("yes", False), pa_path=PA,
        ptt=kw.get("ptt", hk.PTT_BINDING), stop=kw.get("stop", hk.STOP_BINDING),
        run=fake, platform="linux", out=lines.append, replace=kw.get("replace", False),
    )  # fmt: skip
    return rc, "\n".join(lines)


def test_normalise_ignores_modifier_order_and_case():
    assert hk.normalise("<Alt><Super>space") == hk.normalise("<Super><Alt>Space")
    assert hk.normalise("<Primary>a") == hk.normalise("<Control>a")
    assert hk.normalise("<Super>space") != hk.normalise("<Super><Alt>space")


def test_check_on_the_real_state_is_clean_and_read_only():
    fake = FakeGsettings()
    rc, out = _run("check", fake)
    assert rc == 0, out
    assert fake.writes() == []
    assert "vocalinux" in out and "<Alt>v" in out
    assert "Super+Space" in out


def test_super_space_is_reported_as_a_conflict():
    fake = FakeGsettings()
    rc, out = _run("check", fake, ptt="<Super>space")
    assert rc == 1
    assert "CONFLICT" in out and "input-source" in out


def test_alt_v_and_right_alt_conflict_with_vocalinux():
    st = hk.read_state(FakeGsettings())
    for accel in ("<Alt>v", "Alt_R"):
        v = hk.evaluate(st, hk.wanted(PA, ptt=accel))[0]
        assert v.status == "conflict" and "ocalinux" in v.detail


def test_existing_custom_binding_is_a_conflict():
    fake = FakeGsettings()
    fake.data[("org.gnome.settings-daemon.plugins.media-keys.custom-keybinding:/x/other/", "binding")] = (
        "'<Super><Alt>space'"
    )
    fake.data[(hk.MEDIA_KEYS, hk.LIST_KEY)] = f"['{VOC}', '/x/other/']"
    st = hk.read_state(fake)
    assert hk.evaluate(st, hk.wanted(PA))[0].status == "conflict"


def test_print_runs_nothing_and_shows_exact_commands():
    fake = FakeGsettings()
    rc, out = _run("print", fake)
    assert rc == 0 and fake.writes() == []
    assert "gsettings set org.gnome.settings-daemon.plugins.media-keys custom-keybindings" in out
    assert f"{PA} ptt toggle" in out and "<Super><Alt>space" in out and "<Super><Alt>Escape" in out


def test_install_without_yes_changes_nothing():
    fake = FakeGsettings()
    rc, out = _run("install", fake)
    assert rc == 2 and fake.writes() == [] and "--yes" in out


def test_install_dry_run_changes_nothing():
    fake = FakeGsettings()
    rc, out = _run("install", fake, dry_run=True, yes=True)
    assert rc == 0 and fake.writes() == [] and "dry run" in out


def test_install_appends_and_keeps_vocalinux():
    fake = FakeGsettings()
    before = fake.data[(hk.MEDIA_KEYS, hk.LIST_KEY)]
    rc, out = _run("install", fake, yes=True)
    assert rc == 0, out
    lst = ast.literal_eval(fake.data[(hk.MEDIA_KEYS, hk.LIST_KEY)])
    assert lst[0] == VOC, "the existing entry stays first"
    assert lst == [VOC, f"{hk.SLOT_BASE}/personal-assistant-ptt/", f"{hk.SLOT_BASE}/personal-assistant-stop/"]
    assert ast.literal_eval(before) == [VOC]
    # the Vocalinux slot was never written
    assert not [c for c in fake.writes() if VOC in c[2]]
    ptt = f"{hk.SLOT_SCHEMA}:{hk.SLOT_BASE}/personal-assistant-ptt/"
    assert fake.data[(ptt, "binding")] == "'<Super><Alt>space'"
    assert fake.data[(ptt, "command")] == f"'{PA} ptt toggle --notify'"
    # the list is written last and exactly once
    list_writes = [i for i, c in enumerate(fake.writes()) if c[3] == hk.LIST_KEY]
    assert list_writes == [len(fake.writes()) - 1]


def test_install_twice_is_idempotent():
    fake = FakeGsettings()
    _run("install", fake, yes=True)
    n = len(fake.writes())
    rc, out = _run("install", fake, yes=True)
    assert rc == 0 and len(fake.writes()) == n and "nothing to install" in out


def test_install_never_overwrites_a_taken_slot():
    fake = FakeGsettings()
    slot = f"{hk.SLOT_BASE}/personal-assistant-ptt/"
    fake.data[(hk.MEDIA_KEYS, hk.LIST_KEY)] = f"['{VOC}', '{slot}']"
    fake.data[(f"{hk.SLOT_SCHEMA}:{slot}", "binding")] = "'<Control>F9'"
    fake.data[(f"{hk.SLOT_SCHEMA}:{slot}", "command")] = "'something else'"
    rc, out = _run("install", fake, yes=True)
    assert rc == 1 and "left untouched" in out
    assert fake.data[(f"{hk.SLOT_SCHEMA}:{slot}", "command")] == "'something else'"
    assert ast.literal_eval(fake.data[(hk.MEDIA_KEYS, hk.LIST_KEY)])[:2] == [VOC, slot]


def test_install_skips_a_conflicting_key_but_installs_the_other():
    fake = FakeGsettings()
    rc, _ = _run("install", fake, yes=True, ptt="<Super>space")
    lst = ast.literal_eval(fake.data[(hk.MEDIA_KEYS, hk.LIST_KEY)])
    assert rc == 1
    assert lst == [VOC, f"{hk.SLOT_BASE}/personal-assistant-stop/"]


def test_empty_list_gets_appended_too():
    fake = FakeGsettings({(hk.MEDIA_KEYS, hk.LIST_KEY): "@as []"})
    rc, _ = _run("install", fake, yes=True)
    assert rc == 0
    assert len(ast.literal_eval(fake.data[(hk.MEDIA_KEYS, hk.LIST_KEY)])) == 2


def test_rollback_when_readback_loses_an_entry():
    fake = FakeGsettings()
    orig = fake.__call__

    def evil(argv):
        rc, out = orig(argv)
        if argv[1] == "set" and argv[3] == hk.LIST_KEY and "personal-assistant" in argv[4]:
            fake.data[(hk.MEDIA_KEYS, hk.LIST_KEY)] = "@as []"  # another tool clobbers the list
        return rc, out

    lines: list[str] = []
    rc = hk.run_cli(mode="install", dry_run=False, yes=True, pa_path=PA, ptt=hk.PTT_BINDING,
                    stop=hk.STOP_BINDING, run=evil, platform="linux", out=lines.append)  # fmt: skip
    assert rc == 1 and "restored" in "\n".join(lines)
    assert ast.literal_eval(fake.data[(hk.MEDIA_KEYS, hk.LIST_KEY)]) == [VOC]


def test_no_gsettings_is_exit_3():
    rc, out = _run("check", FakeGsettings(available=False))
    assert rc == 3 and "cannot read" in out


def test_macos_prints_shortcuts_steps():
    lines: list[str] = []
    rc = hk.run_cli(mode="install", dry_run=False, yes=True, pa_path=PA, ptt="x", stop="y",
                    run=FakeGsettings(available=False), platform="darwin", out=lines.append)  # fmt: skip
    assert rc == 0 and "Shortcuts" in lines[0] and "ptt toggle" in lines[0]


def test_quotes_in_command_are_escaped():
    assert hk.gvariant_str("it's") == "'it\\'s'"


def test_shown_is_readable_and_shell_safe():
    assert hk.shown(["gsettings", "set", "s", "name", "'A b'"]) == "gsettings set s name \"'A b'\""
    assert hk.shown(["x", "it's"]) == "x 'it'\"'\"'s'"


def _run_with(run) -> tuple[int, str]:
    lines: list[str] = []
    rc = hk.run_cli(mode="install", dry_run=False, yes=True, pa_path=PA, ptt=hk.PTT_BINDING,
                    stop=hk.STOP_BINDING, run=run, platform="linux", out=lines.append)  # fmt: skip
    return rc, "\n".join(lines)


def _before_second_read(fake: FakeGsettings, change):
    """A runner that calls `change` just before the list is read again (the re-read right before writing)."""
    reads = 0

    def run(argv):
        nonlocal reads
        if argv[:2] == ["gsettings", "get"] and argv[3] == hk.LIST_KEY:
            reads += 1
            if reads == 2:
                change()
        return fake(argv)

    return run


def test_a_failed_restore_is_not_called_restored():
    fake = FakeGsettings()

    def evil(argv):
        if argv[1] == "set" and argv[3] == hk.LIST_KEY:
            if "personal-assistant" not in argv[4]:
                return 1, ""  # the restore fails
            fake.data[(hk.MEDIA_KEYS, hk.LIST_KEY)] = "@as []"
            return 0, ""
        return fake(argv)

    rc, out = _run_with(evil)
    assert rc == 1 and "could NOT be restored" in out and "was restored" not in out
    assert out.splitlines()[-1].strip().startswith("gsettings set") and VOC in out.splitlines()[-1]


def test_keys_taken_meanwhile_are_not_reported_as_installed():
    fake = FakeGsettings()

    def take_both():
        fake.data[("org.gnome.shell.keybindings", "a")] = f"['{hk.PTT_BINDING}', '{hk.STOP_BINDING}']"

    rc, out = _run_with(_before_second_read(fake, take_both))
    assert rc == 1 and fake.writes() == []
    assert "CONFLICT" in out and "nothing to install" in out and "installed 0" not in out


def test_one_key_taken_meanwhile_is_shown_and_not_a_clean_success():
    fake = FakeGsettings()

    def take_one():
        fake.data[("org.gnome.shell.keybindings", "a")] = f"['{hk.PTT_BINDING}']"

    rc, out = _run_with(_before_second_read(fake, take_one))
    assert rc == 1 and "CONFLICT" in out and "installed 1 shortcut(s)" in out


def test_an_unreadable_list_before_writing_never_replaces_the_old_one():
    fake = FakeGsettings()
    reads = 0

    def run(argv):
        nonlocal reads
        if argv[1] == "get" and argv[3] == hk.LIST_KEY:
            reads += 1
            if reads == 2:
                return 1, ""
        return fake(argv)

    rc, out = _run_with(run)
    assert rc == 3 and fake.writes() == [] and "nothing changed" in out


def test_a_program_path_with_a_space_is_quoted(monkeypatch):
    import shlex

    from personal_assistant import isolation

    argv = ["/home/me/My Projects/.venv/bin/pa"]
    monkeypatch.setattr(isolation, "pa_argv", lambda: argv)
    assert shlex.split(hk.wanted(hk.pa_command())[0].command) == [*argv, "ptt", "toggle", "--notify"]


OLD = "/home/u/old place/.venv/bin/pa"


def _old_install(ptt_command: str = f"'{OLD}' ptt toggle") -> FakeGsettings:
    """The user's laptop on both slots still run the assistant of an earlier install."""
    fake = FakeGsettings()
    slots = {"ptt": (ptt_command, "<Super><Alt>space"), "stop": (f"'{OLD}' voice stop", "<Super><Alt>Escape")}
    paths = [VOC]
    for k, (command, binding) in slots.items():
        path = f"{hk.SLOT_BASE}/personal-assistant-{k}/"
        paths.append(path)
        for key, v in (("name", f"Assistant {k}"), ("command", command), ("binding", binding)):
            fake.data[(f"{hk.SLOT_SCHEMA}:{path}", key)] = hk.gvariant_str(v)
    fake.data[(hk.MEDIA_KEYS, hk.LIST_KEY)] = hk.gvariant_list(paths)
    return fake


def _command(fake: FakeGsettings, slot: str) -> str:
    return str(
        ast.literal_eval(
            fake.data[(f"{hk.SLOT_SCHEMA}:{hk.SLOT_BASE}/personal-assistant-{slot}/", "command")]
        )
    )


def test_shortcuts_of_an_older_install_are_reported_and_left_alone_without_replace():
    fake = _old_install()
    rc, out = _run("check", fake)
    assert rc == 1 and "OUTDATED" in out and "--replace" in out
    rc, out = _run("install", fake, yes=True)
    assert rc == 1 and fake.writes() == [] and "left untouched" in out


def test_replace_points_both_shortcuts_at_this_install_and_keeps_the_list():
    fake = _old_install()
    before = dict(fake.data)
    rc, out = _run("install", fake, dry_run=True, replace=True)
    assert rc == 0 and fake.writes() == [], out
    rc, out = _run("install", fake, yes=True, replace=True)
    assert rc == 0, out
    assert (
        _command(fake, "ptt") == f"{PA} ptt toggle --notify" and _command(fake, "stop") == f"{PA} voice stop"
    )
    lst = ast.literal_eval(fake.data[(hk.MEDIA_KEYS, hk.LIST_KEY)])
    assert lst == ast.literal_eval(before[(hk.MEDIA_KEYS, hk.LIST_KEY)]), "nothing added twice, nothing lost"
    assert not [c for c in fake.writes() if VOC in c[2]]
    assert _run("check", fake)[0] == 0


def test_replace_never_takes_a_slot_that_runs_something_else():
    for foreign in ("something else", "/usr/bin/vocalinux --toggle", "'unbalanced ptt toggle", "toggle"):
        fake = _old_install(foreign)
        rc, _ = _run("install", fake, yes=True, replace=True)
        assert rc == 1 and _command(fake, "ptt") == foreign


def test_replace_does_not_move_a_shortcut_onto_a_key_in_use():
    fake = _old_install()
    rc, _ = _run("install", fake, yes=True, replace=True, ptt="<Alt>v")
    assert rc == 1 and _command(fake, "ptt") == f"'{OLD}' ptt toggle"


def test_freefall_keys_are_a_conflict():
    st = hk.read_state(FakeGsettings())
    for accel in ("<Control><Alt>space", "<Primary><Alt>S"):
        v = hk.evaluate(st, hk.wanted(PA, ptt=accel))[0]
        assert v.status == "conflict" and "Freefall" in v.detail
