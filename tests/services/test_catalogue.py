# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""services.toml: the one catalogue. Built-in content, the port/project rules, dependency order, overrides."""

from __future__ import annotations

import configparser
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest

from personal_assistant.services import catalogue as C
from personal_assistant.services import envfiles, unit

REQUIRED = {
    "planner",
    "vitalis",
    "work",
    "business-hub",
    "daybook",
    "wellbeing",
    "searxng",
    "reminders",
    "voice",
}


def test_builtin_lists_every_service_with_the_required_fields():
    cat = C.load()
    assert REQUIRED <= set(cat.names())
    for s in cat.services.values():
        assert s.kind in C.KINDS and s.title and s.restart in C.RESTARTS
        assert isinstance(s.start_at_login, bool)
    assert (
        cat.get("wellbeing").kind == "docker-compose" and cat.get("wellbeing").project == "jarvis-wellbeing"
    )
    assert cat.get("searxng").kind == "docker-compose" and cat.get("searxng").project == "jarvis-searxng"
    assert cat.get("business-hub").provided_by == "work"


def test_builtin_ports_are_fixed_production_ports_away_from_live_offset_and_sandbox():
    cat = C.load()
    ports = {s.name: s.port for s in cat.services.values() if s.port}
    assert ports == {
        "planner": 28601, "vitalis": 28602, "work": 28603, "business-hub": 28603, "daybook": 28604,
        "searxng": 28888, "wellbeing": 28310, "assistant": 28610,
    }  # fmt: skip
    for p in ports.values():
        assert p not in C.LIVE_PORTS and p not in C.OFFSET_INSTALL and p not in C.SANDBOX


def test_start_order_respects_dependencies():
    order = C.load().order()
    pos = {n: i for i, n in enumerate(order)}
    assert pos["planner"] < pos["reminders"]
    assert pos["searxng"] < pos["wellbeing"]
    assert pos["work"] < pos["business-hub"]
    for d in ("planner", "vitalis", "work", "daybook", "searxng", "wellbeing"):
        assert pos[d] < pos["assistant"]
    assert pos["assistant"] < pos["voice"]


def test_order_of_a_subset_pulls_in_hard_dependencies_only():
    cat = C.load()
    assert cat.order(["reminders"]) == ["planner", "reminders"]
    assert cat.order(["wellbeing"]) == ["wellbeing"]  # searxng is a soft want
    assert cat.order(["wellbeing", "searxng"]) == ["searxng", "wellbeing"]
    assert "wellbeing" not in cat.order(["assistant"])  # wants are soft: not pulled in


def test_sibling_ports_point_adapters_at_the_catalogue_ports():
    sp = C.load().sibling_ports()
    assert sp["PA_PORT_MOMENTUM"] == "28601" and sp["PA_PORT_FOCUS_SHIELD"] == "28603"
    assert (
        sp["PA_PORT_BUSINESS_HUB"] == "28603"
        and sp["PA_PORT_WELLBEING"] == "28310"
        and sp["PA_PORT_SEARXNG"] == "28888"
    )


BASE = 'version = 1\n[service.a]\ntitle = "A"\nkind = "process"\ncommand = ["/bin/true", "{port}"]\nport = 28620\n'


@pytest.mark.parametrize(
    ("extra", "needle"),
    [
        ('[service.b]\ntitle = "B"\nkind = "process"\ncommand = "momentum serve"\n', "not a shell string"),
        (
            '[service.b]\ntitle = "B"\nkind = "process"\ncommand = ["bash", "-c", "x"]\n',
            "a shell is not allowed",
        ),
        (
            '[service.b]\ntitle = "B"\nkind = "process"\ncommand = ["/bin/true", "{port}"]\nport = 8765\n',
            "live apps",
        ),
        (
            '[service.b]\ntitle = "B"\nkind = "process"\ncommand = ["/bin/true", "{port}"]\nport = 3000\n',
            "live apps",
        ),
        (
            '[service.b]\ntitle = "B"\nkind = "process"\ncommand = ["/bin/true", "{port}"]\nport = 28770\n',
            "offset test install",
        ),
        (
            '[service.b]\ntitle = "B"\nkind = "process"\ncommand = ["/bin/true", "{port}"]\nport = 28455\n',
            "sandbox range",
        ),
        (
            '[service.b]\ntitle = "B"\nkind = "process"\ncommand = ["/bin/true", "{port}"]\nport = 9000\n',
            "production range",
        ),
        (
            '[service.b]\ntitle = "B"\nkind = "process"\ncommand = ["/bin/true", "{port}"]\nport = 28620\n',
            "already used",
        ),
        (
            '[service.b]\ntitle = "B"\nkind = "process"\ncommand = ["/bin/true"]\nport = 28621\n',
            "does not pass it",
        ),
        (
            '[service.b]\ntitle = "B"\nkind = "docker-compose"\nproject = "homepage"\ncompose = ["x.yml"]\n',
            "owner's own",
        ),
        (
            '[service.b]\ntitle = "B"\nkind = "docker-compose"\nproject = "project-wellbeing"\ncompose = ["x.yml"]\n',
            "owner's own",
        ),
        (
            '[service.b]\ntitle = "B"\nkind = "docker-compose"\nproject = "random"\ncompose = ["x.yml"]\n',
            "jarvis-<name>",
        ),
        (
            '[service.b]\ntitle = "B"\nkind = "docker-compose"\nproject = "jarvis-bg-test-x"\ncompose = ["x.yml"]\n',
            "sandbox catalogues",
        ),
        (
            '[service.b]\ntitle = "B"\nkind = "docker-compose"\nproject = "jarvis-x"\ncompose = ["x.yml"]\ncommand = ["/bin/true"]\n',
            "not a command",
        ),
        (
            '[service.b]\ntitle = "B"\nkind = "process"\ncommand = ["/bin/true"]\ndepends_on = ["zzz"]\n',
            "unknown service",
        ),
        ('[service.b]\ntitle = "B"\nkind = "process"\ncommand = ["/bin/true"]\nwhat = 1\n', "unknown key"),
        (
            '[service.b]\ntitle = "B"\nkind = "process"\nprovided_by = "a"\nport = 28630\n',
            "must equal the port",
        ),
        ('[service.b]\ntitle = "B"\nkind = "weird"\ncommand = ["/bin/true"]\n', "must be one of"),
        (
            '[service.b]\ntitle = "B"\nkind = "process"\ncommand = ["/bin/true"]\nsecrets = ["lower"]\n',
            "variable names",
        ),
    ],
)
def test_bad_entries_are_refused_with_one_line(extra, needle):
    with pytest.raises(C.CatalogueError) as e:
        C.parse(BASE + extra)
    assert needle in str(e.value) and "\n" not in str(e.value)


def test_dependency_cycle_is_refused():
    t = BASE.replace("port = 28620\n", 'port = 28620\ndepends_on = ["b"]\n')
    t += '[service.b]\ntitle = "B"\nkind = "process"\ncommand = ["/bin/true"]\ndepends_on = ["a"]\n'
    with pytest.raises(C.CatalogueError, match="cycle"):
        C.parse(t)


def test_sandbox_catalogue_only_sandbox_ports_and_projects():
    ok = "version = 1\nsandbox = true\n" + BASE.split("\n", 1)[1].replace("28620", "28460")
    C.parse(ok)
    with pytest.raises(C.CatalogueError, match="28450-28499"):
        C.parse("version = 1\nsandbox = true\n" + BASE.split("\n", 1)[1])
    bad = (
        ok
        + '[service.d]\ntitle = "D"\nkind = "docker-compose"\nproject = "jarvis-searxng"\ncompose = ["x.yml"]\n'
    )
    with pytest.raises(C.CatalogueError, match="sandbox"):
        C.parse(bad)


def test_owner_override_changes_only_existing_services(iso):
    cfg = iso / "config" / "jarvis"
    cfg.mkdir(parents=True)
    (cfg / "services.toml").write_text(
        "[service.voice]\nstart_at_login = false\n[service.planner]\nport = 28611\n"
    )
    cat = C.load()
    assert cat.get("voice").start_at_login is False and cat.get("planner").port == 28611
    (cfg / "services.toml").write_text(
        '[service.evil]\ntitle = "x"\nkind = "process"\ncommand = ["/bin/sh"]\n'
    )
    with pytest.raises(C.CatalogueError, match="unknown service"):
        C.load()
    (cfg / "services.toml").write_text("[service.planner]\nport = 8765\n")
    with pytest.raises(C.CatalogueError, match="live apps"):
        C.load()


def test_placeholders_expand(monkeypatch, tmp_path):
    monkeypatch.setenv("JARVIS_BIN_DIR", "/opt/venv/bin")
    monkeypatch.setenv("JARVIS_SUITE_DIR", str(tmp_path / "suite"))
    cat = C.load()
    assert C.argv(cat.get("planner")) == ["/opt/venv/bin/momentum", "serve", "--port", "28601"]
    assert C.compose_files(cat.get("searxng"))[0] == tmp_path / "suite/deploy/searxng/docker-compose.yml"
    assert str(C.compose_files(cat.get("wellbeing"))[0]).startswith(
        str(C.repos_dir())
    )  # no checkout beside it
    wb = tmp_path / "project-wellbeing"
    wb.mkdir()
    (wb / "compose.jarvis.yml").write_text("services: {}\n")
    (wb / "docker-compose.yml").write_text("services: {}\n")
    assert C.compose_files(cat.get("wellbeing"))[0] == wb / "compose.jarvis.yml"  # the user's checkout wins
    monkeypatch.setenv("JARVIS_WELLBEING_DIR", "/x/wb")
    assert C.compose_files(cat.get("wellbeing"))[0] == Path("/x/wb/compose.jarvis.yml")


# ---- env files ----------------------------------------------------------------------------------------------------
ENV_SPEC = 'version = 1\n[service.s]\ntitle = "S"\nkind = "process"\ncommand = ["/bin/true"]\nsecrets = ["SEARXNG_SECRET"]\n'


def test_env_file_created_private_and_kept(iso):
    spec = C.parse(ENV_SPEC).get("s")
    st = envfiles.ensure(spec)
    assert st.state == "ok"
    p = st.path
    assert p == iso / "config" / "jarvis" / "s.env"
    assert stat.S_IMODE(p.stat().st_mode) == 0o600 and stat.S_IMODE(p.parent.stat().st_mode) == 0o700
    first = envfiles.read_env(p)["SEARXNG_SECRET"]
    assert len(first) >= 40
    envfiles.ensure(spec)
    assert envfiles.read_env(p)["SEARXNG_SECRET"] == first  # never regenerated


def test_env_file_completes_missing_names_only(iso):
    spec = C.parse(ENV_SPEC).get("s")
    p = envfiles.env_path(spec)
    p.parent.mkdir(parents=True, mode=0o700)
    p.write_text("OTHER=keep\n")
    p.chmod(0o600)
    assert envfiles.state(spec).state == "incomplete"
    envfiles.ensure(spec)
    vals = envfiles.read_env(p)
    assert vals["OTHER"] == "keep" and vals["SEARXNG_SECRET"]


def test_env_file_unsafe_modes_and_symlinks_are_refused(iso, tmp_path):
    spec = C.parse(ENV_SPEC).get("s")
    p = envfiles.env_path(spec)
    p.parent.mkdir(parents=True, mode=0o700)
    p.write_text("SEARXNG_SECRET=x\n")
    p.chmod(0o644)
    assert envfiles.state(spec).state == "unsafe" and "chmod 600" in envfiles.state(spec).detail
    assert envfiles.ensure(spec).state == "unsafe"  # never loosened or rewritten silently
    with pytest.raises(envfiles.EnvFileError):
        envfiles.read_env(p)
    p.unlink()
    target = tmp_path / "elsewhere"
    target.write_text("SEARXNG_SECRET=x\n")
    p.symlink_to(target)
    assert envfiles.state(spec).state == "unsafe"


def test_searxng_shares_the_consoles_secret_file(iso, capsys):
    """One SearXNG secret on the machine: the file main's console (`pa console up searxng`) creates and reads,
    <data>/personal-assistant/searxng/secret_key. Two secrets would make each side recreate the other's container."""
    from personal_assistant.console import docker_service

    spec = C.load().get("searxng")
    shared = iso / "data" / "personal-assistant" / "searxng" / "secret_key"
    assert envfiles.secret_file_paths(spec) == {"SEARXNG_SECRET": shared}
    assert envfiles.state(spec).state == "missing"
    assert envfiles.main([]) == 0
    assert (
        stat.S_IMODE(shared.stat().st_mode) == 0o600 and stat.S_IMODE(shared.parent.stat().st_mode) == 0o700
    )
    value = envfiles.secret_values(spec)["SEARXNG_SECRET"]
    assert value == docker_service.ensure_secret() and len(value) >= 40  # the console reads the same value
    out = capsys.readouterr().out
    assert value not in out and "secret_key" in out
    assert not envfiles.env_path(spec).exists()  # no second copy in ~/.config/jarvis
    assert envfiles.state(spec).state == "ok"
    envfiles.ensure(spec)
    assert envfiles.secret_values(spec)["SEARXNG_SECRET"] == value  # kept


def test_secret_file_made_by_the_console_first_is_reused(iso):
    from personal_assistant.console import docker_service

    made = docker_service.ensure_secret()
    spec = C.load().get("searxng")
    assert envfiles.state(spec).state == "ok"
    assert envfiles.secret_values(spec)["SEARXNG_SECRET"] == made


def test_loose_secret_file_is_refused_not_rewritten(iso):
    spec = C.load().get("searxng")
    p = envfiles.secret_file_paths(spec)["SEARXNG_SECRET"]
    p.parent.mkdir(parents=True)
    p.write_text("x" * 50 + "\n")
    p.chmod(0o644)
    assert envfiles.ensure(spec).state == "unsafe"
    assert p.read_text() == "x" * 50 + "\n"
    with pytest.raises(envfiles.EnvFileError):
        envfiles.secret_values(spec)


def test_secret_files_must_name_a_listed_secret():
    with pytest.raises(C.CatalogueError, match="secret_files"):
        C.parse(
            'version = 1\n[service.s]\ntitle = "S"\nkind = "process"\ncommand = ["/bin/true"]\n'
            'secrets = ["A_SECRET"]\nsecret_files = { B_SECRET = "{data}/x" }\n'
        )


def test_env_dry_run_writes_nothing(iso, capsys):
    assert envfiles.main(["--dry-run"]) == 0
    assert not (iso / "config" / "jarvis").exists()
    assert "would create" in capsys.readouterr().out


def test_envfiles_runs_with_plain_python_and_no_venv(iso, tmp_path):
    """The installer runs it before the venv exists: standard library only, -I (isolated) with an explicit path."""
    src = C.builtin_path().parents[2]
    code = "import sys; sys.path.insert(0, sys.argv[1]); from personal_assistant.services.envfiles import main; sys.exit(main(['--dry-run']))"
    r = subprocess.run([sys.executable, "-I", "-c", code, str(src)], capture_output=True, text=True,
                       env={"HOME": str(iso), "PATH": "/usr/bin:/bin"})  # fmt: skip
    assert r.returncode == 0, r.stderr
    assert "would create" in r.stdout


def test_services_package_needs_no_third_party_module(iso):
    """jarvis-console `install-linux.sh --all` reads the catalogue with a plain python3 BEFORE the venv
    exists. -S keeps site-packages off the path, so any third-party import (platformdirs came in through
    personal_assistant.paths) fails here the way it failed on a fresh machine."""
    src = C.builtin_path().parents[2]
    (iso / "config" / "jarvis").mkdir(parents=True)
    (iso / "config" / "jarvis" / "services.toml").write_text("[service.daybook]\nenabled = false\n")
    code = (
        "import sys; sys.path.insert(0, sys.argv[1])\n"
        "from personal_assistant.services import catalogue as c, envfiles, preflight, unit\n"
        "cat = c.load()\n"
        "print(','.join(n for n in cat.order() if cat.get(n).enabled), c.config_home())\n"
        "sys.exit(envfiles.main(['--dry-run']))\n"
    )
    env = {"HOME": str(iso), "PATH": "/usr/bin:/bin", "XDG_CONFIG_HOME": str(iso / "config")}
    r = subprocess.run(
        [sys.executable, "-I", "-S", "-c", code, str(src)], capture_output=True, text=True, env=env
    )
    assert r.returncode == 0, r.stderr[-600:]
    first = r.stdout.splitlines()[0]
    assert (
        "planner" in first and "daybook" not in first
    )  # the user's override was read from $XDG_CONFIG_HOME/jarvis
    assert first.endswith(str(iso / "config" / "jarvis"))


@pytest.mark.parametrize("xdg", [None, "", "relative/dir", "/abs/cfg"])
def test_config_base_is_the_same_rule_as_paths(monkeypatch, tmp_path, xdg):
    from personal_assistant import paths

    monkeypatch.setenv("HOME", str(tmp_path))
    if xdg is None:
        monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    else:
        monkeypatch.setenv("XDG_CONFIG_HOME", xdg)
    assert C.config_base() == paths.user_config_home()


# ---- unit ---------------------------------------------------------------------------------------------------------
def test_unit_renders_a_notify_unit_with_restart_and_watchdog():
    text = unit.render("/home/u/.local/share/jarvis-console/venv/bin/pa", marker="# managed-by: x")
    cp = configparser.RawConfigParser(strict=False)
    cp.optionxform = str
    cp.read_string("\n".join(line for line in text.splitlines() if not line.startswith("#")))
    s = cp["Service"]
    assert s["Type"] == "notify" and s["ExecStart"].endswith("/bin/pa services run")
    assert s["Restart"] == "always" and s["WatchdogSec"] and s["KillMode"] == "mixed"
    assert cp["Install"]["WantedBy"] == "default.target"
    assert text.count("Environment=") == 3 and "PYTHONUNBUFFERED=1" in text
    with pytest.raises(unit.UnitError):
        unit.render("relative/pa")
    with pytest.raises(unit.UnitError):
        unit.render("/path with space/pa")


@pytest.mark.skipif(shutil.which("systemd-analyze") is None, reason="systemd-analyze not installed")
def test_unit_passes_systemd_analyze_verify(tmp_path):
    pa = tmp_path / "bin" / "pa"
    pa.parent.mkdir()
    pa.write_text("#!/bin/true\n")
    pa.chmod(0o755)
    u = tmp_path / "jarvis.service"
    u.write_text(unit.render(str(pa)))
    r = subprocess.run(
        ["systemd-analyze", "verify", "--user", str(u)], capture_output=True, text=True, timeout=60
    )
    bad = [line for line in r.stderr.splitlines() if "jarvis.service" in line and "Unknown" in line]
    assert not bad, r.stderr


def test_jarvis_starts_even_when_an_app_it_answers_from_is_broken():
    cat = C.load()
    jarvis = cat.get("assistant")
    assert jarvis.start_without_after == 20 and {"planner", "vitalis"} <= set(jarvis.depends_on)
    for name in ("planner", "vitalis", "assistant"):
        assert cat.get(name).start_at_login and cat.get(name).enabled, name


@pytest.mark.parametrize("bad", ["true", '"20"', "-1", "601"])
def test_start_without_after_must_be_a_sane_number(bad):
    toml = (
        'version = 1\n[defaults]\n[service.x]\ntitle = "X"\nkind = "process"\ncommand = ["/bin/true"]\n'
        f"start_without_after = {bad}\n"
    )
    with pytest.raises(C.CatalogueError, match="start_without_after"):
        C.parse(toml)
