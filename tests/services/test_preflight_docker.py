# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Preflight (the 'unencrypted' check) and jarvis-docker (allow-listed compose projects), with fake docker/systemctl."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from personal_assistant.services import catalogue as C
from personal_assistant.services import envfiles, preflight
from personal_assistant.services.dockerctl import DockerRefused, JarvisDocker, daemon_enabled

from .conftest import docker_calls

WELLBEING = Path(__file__).resolve().parents[2] / "project-wellbeing"
PLAIN = "services:\n  app:\n    image: busybox\n    ports: ['127.0.0.1:${P:-28460}:80']\n"
SECURE = """name: x
services:
  vault:
    image: wellbeing-secure:local
    devices: [/dev/fuse:/dev/fuse]
    cap_add: [SYS_ADMIN]
    environment:
      SECURE_MODE: "true"
"""


def sandbox_cat(compose: Path, project: str = "jarvis-bg-test-x", **extra: str) -> C.Catalogue:
    more = "".join(f"{k} = {v}\n" for k, v in extra.items())
    return C.parse(
        'version = 1\nsandbox = true\n[service.x]\ntitle = "X"\nkind = "docker-compose"\n'
        f'project = "{project}"\ncompose = ["{compose}"]\nport = 28460\nport_env = "P"\nhealth = "/"\n'
        'secrets = ["X_SECRET"]\n' + more
    )


# ---- the unencrypted check ----------------------------------------------------------------------------------------
def test_scan_tree_finds_git_crypt_and_sops(tmp_path):
    (tmp_path / ".gitattributes").write_text("secrets/** filter=git-crypt diff=git-crypt\n")
    (tmp_path / "locked.bin").write_bytes(b"\x00GITCRYPT\x00" + b"\x01" * 30)
    (tmp_path / "s.yaml").write_text("password: ENC[AES256_GCM,data:abc,iv:x]\nsops:\n  kms: []\n")
    reasons = preflight.scan_tree(tmp_path)
    assert any("git-crypt is configured" in r for r in reasons)
    assert any("locked.bin is git-crypt encrypted" in r for r in reasons)
    assert any("sops-encrypted" in r for r in reasons)
    clean = tmp_path / "clean"
    clean.mkdir()
    (clean / "a.yml").write_text("x: ENC is a word\n")
    assert preflight.scan_tree(clean) == []


def test_scan_compose_flags_password_gated_vaults_including_included_files(tmp_path):
    (tmp_path / "compose.secure.yml").write_text(SECURE)
    top = tmp_path / "docker-compose.yml"
    top.write_text("include:\n  - path: [compose.secure.yml]\n")
    reasons = preflight.scan_compose([top])
    assert any("SECURE_MODE" in r for r in reasons) and any("FUSE" in r for r in reasons)
    plain = tmp_path / "plain.yml"
    plain.write_text(PLAIN)
    assert preflight.scan_compose([plain]) == []


@pytest.mark.skipif(
    not (WELLBEING / "docker-compose.yml").is_file(), reason="private wellbeing checkout not here"
)
def test_the_private_wellbeing_default_compose_is_flagged_as_needing_unlock():
    """The encrypted edition (compose.secure.yml: gocryptfs vault, password after every restart) must be
    reported as NOT able to run in the background. Read-only: nothing in that checkout is changed."""
    reasons = preflight.scan_compose([WELLBEING / "docker-compose.yml"])
    assert reasons, "the secure (encrypted) compose was not detected"


def test_preflight_reports_missing_compose_secrets_and_docker_boot(
    tmp_path, fake_docker, fake_systemctl, monkeypatch
):
    cat = sandbox_cat(tmp_path / "nope.yml")
    monkeypatch.setenv("FAKE_DOCKER_ENABLED", "disabled")
    f = preflight.run(cat)
    by = {(x.check, x.level) for x in f}
    assert ("compose", "fail") in by and ("secrets", "fail") in by
    boot = [x for x in f if x.check == "boot"][0]
    assert boot.level == "warn" and "sudo systemctl enable --now docker" in boot.hint
    assert any(
        "is-enabled docker" in line for line in (fake_systemctl / "calls.txt").read_text().splitlines()
    )


def test_preflight_blocks_an_encrypted_compose_and_passes_a_plain_one(tmp_path, fake_docker, fake_systemctl):
    sec = tmp_path / "sec.yml"
    sec.write_text(SECURE)
    blocked = preflight.blocking(preflight.run(sandbox_cat(sec)))
    assert "x" in blocked and any(b.check == "unencrypted" for b in blocked["x"])
    plain = tmp_path / "plain" / "c.yml"
    plain.parent.mkdir()
    plain.write_text(PLAIN)
    cat = sandbox_cat(plain)
    envfiles.ensure(cat.get("x"))
    f = preflight.run(cat)
    assert not preflight.blocking(f), f
    assert any(x.check == "unencrypted" and x.level == "ok" for x in f)
    assert all("X_SECRET=" not in x.message and envfiles.read_env(envfiles.env_path(cat.get("x")))["X_SECRET"]
               not in x.message for x in f)  # fmt: skip


def test_preflight_flags_data_on_an_encrypted_mount_and_missing_program(
    tmp_path, monkeypatch, fake_systemctl
):
    cat = C.parse('version = 1\nsandbox = true\n[service.p]\ntitle = "P"\nkind = "process"\n'
                  'command = ["/nonexistent/prog"]\ndata_dir = "p"\n')  # fmt: skip
    monkeypatch.setattr(preflight, "mount_fs_type", lambda p: "fuse.gocryptfs")
    f = preflight.run(cat)
    assert any(x.check == "program" and x.level == "fail" for x in f)
    assert any(x.check == "unencrypted" and x.level == "fail" and "encrypted mount" in x.message for x in f)


def test_preflight_blocks_while_an_old_copy_or_voice_daemon_is_active(tmp_path, fake_systemctl, monkeypatch):
    monkeypatch.setenv("FAKE_ACTIVE_UNITS", "personal-assistant-voice.service")
    cat = C.parse('version = 1\nsandbox = true\n[service.v]\ntitle = "V"\nkind = "process"\n'
                  'command = ["/bin/true"]\nconflicts_with_units = ["personal-assistant-voice.service"]\n')  # fmt: skip
    f = [x for x in preflight.run(cat) if x.check == "conflict"]
    assert f and f[0].level == "fail" and "never stops it" in f[0].hint
    assert "v" in preflight.blocking(preflight.run(cat))
    calls = (fake_systemctl / "calls.txt").read_text()
    assert "--user is-active personal-assistant-voice.service" in calls
    assert "stop" not in calls and "disable" not in calls  # queried only


def test_mount_fs_type_reads_mountinfo():
    assert preflight.mount_fs_type(Path("/")) is not None


# ---- jarvis-docker ------------------------------------------------------------------------------------------------
@pytest.fixture
def plain_compose(tmp_path):
    p = tmp_path / "proj" / "compose.yml"
    p.parent.mkdir()
    p.write_text(PLAIN)
    return p


def test_up_names_the_project_and_files_and_forces_unless_stopped(
    plain_compose, fake_docker, tmp_path, monkeypatch
):
    (fake_docker / "services.json").write_text(json.dumps({"jarvis-bg-test-x": ["app", "db"]}))
    cat = sandbox_cat(plain_compose)
    envfiles.ensure(cat.get("x"))
    secret = envfiles.read_env(envfiles.env_path(cat.get("x")))["X_SECRET"]
    (fake_docker / "secret").write_text(secret)
    d = JarvisDocker(cat, state_dir=tmp_path / "st")
    assert d.up("x").ok
    calls = docker_calls(fake_docker)
    up = [c for c in calls if "up" in c["argv"]][0]["argv"]
    assert up[:3] == ["compose", "-p", "jarvis-bg-test-x"] and str(plain_compose) in up
    override = Path(up[up.index(str(plain_compose)) + 2])
    text = override.read_text()
    assert text.count("restart: unless-stopped") == 2 and "  db:" in text
    assert override.stat().st_mode & 0o077 == 0
    assert all("-p" in c["argv"] for c in calls if c["argv"][0] == "compose")
    assert not any(c["secret_seen"] for c in calls)  # never on argv
    assert all("X_SECRET" in c["env"] and "P" in c["env"] for c in calls)  # in the docker CLI's env only
    assert d.restart_policies("x") == {"jarvis-bg-test-x-app-1": "unless-stopped"}
    assert d.running("x") == (1, 1)


def test_stop_is_stop_never_down_or_prune(plain_compose, fake_docker, tmp_path):
    cat = sandbox_cat(plain_compose)
    envfiles.ensure(cat.get("x"))
    d = JarvisDocker(cat, state_dir=tmp_path / "st")
    d.up("x")
    assert d.stop("x").ok
    argvs = [c["argv"] for c in docker_calls(fake_docker)]
    assert any("stop" in a for a in argvs)
    assert not any("down" in a or "prune" in a or "-v" in a or "rm" in a for a in argvs)
    assert d.running("x") == (0, 1)


def test_a_project_holding_a_protected_container_is_refused(plain_compose, fake_docker, tmp_path):
    (fake_docker / "containers.json").write_text(json.dumps({"jarvis-bg-test-x": [
        {"Name": "project-wellbeing-db-1", "State": "running", "ID": "abc", "Project": "jarvis-bg-test-x"}]}))  # fmt: skip
    cat = sandbox_cat(plain_compose)
    envfiles.ensure(cat.get("x"))
    d = JarvisDocker(cat, state_dir=tmp_path / "st")
    for action in (d.up, d.stop, d.restart):
        with pytest.raises(DockerRefused, match="protected container"):
            action("x")
    assert not any("up" in c["argv"] or "stop" in c["argv"] for c in docker_calls(fake_docker))


def test_another_projects_rows_are_refused(plain_compose, fake_docker, tmp_path):
    (fake_docker / "containers.json").write_text(json.dumps({"jarvis-bg-test-x": [
        {"Name": "homepage", "State": "running", "ID": "h", "Project": "homepage"}]}))  # fmt: skip
    cat = sandbox_cat(plain_compose)
    envfiles.ensure(cat.get("x"))
    with pytest.raises(DockerRefused):
        JarvisDocker(cat, state_dir=tmp_path / "st").containers("x")


def test_process_services_and_unknown_names_are_refused(tmp_path, fake_docker):
    cat = C.load()
    d = JarvisDocker(cat, state_dir=tmp_path / "st")
    with pytest.raises(DockerRefused, match="not a docker compose service"):
        d.up("planner")
    with pytest.raises(C.CatalogueError):
        d.up("homepage")
    assert docker_calls(fake_docker) == []


def test_missing_compose_file_is_refused_before_docker_runs(tmp_path, fake_docker):
    cat = sandbox_cat(tmp_path / "missing.yml")
    with pytest.raises(DockerRefused, match="not found"):
        JarvisDocker(cat, state_dir=tmp_path / "st").up("x")
    assert docker_calls(fake_docker) == []


def test_daemon_enabled_is_read_only_and_reports_sudo_step(fake_systemctl, monkeypatch):
    assert daemon_enabled() == ("enabled", "")
    monkeypatch.setenv("FAKE_DOCKER_ENABLED", "disabled")
    word, hint = daemon_enabled()
    assert word == "disabled" and "sudo" in hint
    assert (fake_systemctl / "calls.txt").read_text().split("\n")[0] == "is-enabled docker"


def test_setup_env_files_are_passed_by_path_and_checked(
    plain_compose, fake_docker, tmp_path, iso, fake_systemctl
):
    """Wellbeing's own setup writes ~/.config/jarvis-wellbeing/stack.env (0600): passed as --env-file (a path, never
    its values); missing or loose -> refused with the setup command as the fix."""
    cat = sandbox_cat(plain_compose, env_files='["{config}/wb/stack.env"]', setup='"wb-setup up"')
    envfiles.ensure(cat.get("x"))
    d = JarvisDocker(cat, state_dir=tmp_path / "st")
    with pytest.raises(DockerRefused, match="run once: wb-setup up"):
        d.up("x")
    f = [x for x in preflight.run(cat) if x.check == "secrets" and "stack.env" in x.message]
    assert f and f[0].level == "fail" and f[0].hint == "run once: wb-setup up"
    p = iso / "config" / "wb" / "stack.env"
    p.parent.mkdir(parents=True)
    p.write_text("PW=topsecretvalue\n")
    p.chmod(0o644)
    with pytest.raises(DockerRefused, match="readable by others"):
        d.up("x")
    p.chmod(0o600)
    assert d.up("x").ok
    up = [c for c in docker_calls(fake_docker) if "up" in c["argv"]][0]["argv"]
    assert up[up.index("--env-file") + 1] == str(p)
    assert not any("topsecretvalue" in json.dumps(c) for c in docker_calls(fake_docker))


def test_doctor_verifies_restart_policies_of_existing_containers(
    plain_compose, fake_docker, tmp_path, fake_systemctl
):
    cat = sandbox_cat(plain_compose)
    envfiles.ensure(cat.get("x"))
    JarvisDocker(cat, state_dir=tmp_path / "st").up("x")
    f = [x for x in preflight.run(cat) if x.check == "restart"]
    assert f and f[0].level == "ok" and "unless-stopped" in f[0].message
    exe = fake_docker / "docker"
    exe.write_text(exe.read_text().replace("app-1 unless-stopped", "app-1 no"))
    f = [x for x in preflight.run(cat) if x.check == "restart"]
    assert f[0].level == "warn" and "after a reboot" in f[0].message and "pa services restart x" in f[0].hint


def test_many_containers_with_long_rows_are_all_listed(plain_compose, fake_docker, tmp_path):
    """Regression: docker compose ps prints ~1 KB per container; a project of four lost three of them."""
    rows = [{"Name": f"jarvis-bg-test-x-s{i}-1", "Service": f"s{i}", "State": "running", "ID": f"id{i}",
             "Project": "jarvis-bg-test-x", "Command": "x" * 1500} for i in range(4)]  # fmt: skip
    (fake_docker / "containers.json").write_text(json.dumps({"jarvis-bg-test-x": rows}))
    cat = sandbox_cat(plain_compose)
    envfiles.ensure(cat.get("x"))
    assert JarvisDocker(cat, state_dir=tmp_path / "st").running("x") == (4, 4)


def test_docker_env_takes_a_secret_from_its_secret_file(plain_compose, fake_docker, tmp_path):
    cat = C.parse(
        'version = 1\nsandbox = true\n[service.x]\ntitle = "X"\nkind = "docker-compose"\n'
        f'project = "jarvis-bg-test-x"\ncompose = ["{plain_compose}"]\nport = 28460\nport_env = "P"\nhealth = "/"\n'
        'secrets = ["X_SECRET"]\nsecret_files = { X_SECRET = "{data}/personal-assistant/x/secret_key" }\n'
    )
    envfiles.ensure(cat.get("x"))
    value = envfiles.secret_values(cat.get("x"))["X_SECRET"]
    env = JarvisDocker(cat, state_dir=tmp_path / "st")._env(cat.get("x"))
    assert env["X_SECRET"] == value and env["P"] == "28460"


def test_includes_forms_and_top_level_end(tmp_path):
    f = tmp_path / "c.yml"
    f.write_text("include:\n  - a.yml\n  - 'b.yaml'\n  - path: [c.yml, d.yml]\nservices:\n  - e.yml\n")
    assert [p.name for p in preflight._includes(f)] == ["a.yml", "b.yaml", "c.yml", "d.yml"]


def test_probes_never_raise(monkeypatch):
    from personal_assistant.services import manager

    def boom(*a, **k):
        raise RuntimeError("socket blocked")

    monkeypatch.setattr(manager.http.client.HTTPConnection, "request", boom)
    assert manager.http_health("http://127.0.0.1:28451/") is False
