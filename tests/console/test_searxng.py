# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Jarvis's own SearXNG. Compose/settings validation, the docker-service kind with a FAKE docker CLI (it never
runs docker: it records its argv and, for `up`, starts the tiny loopback test server on the shifted port), the port and
project guards, autostart, the adapter's default URL and the doctor row. Nothing here reaches 8888 or a real container."""

from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml  # type: ignore[import-untyped,unused-ignore]

from personal_assistant import ports
from personal_assistant.console import docker_service as ds
from personal_assistant.console.registry import ConsoleConfigError, Registry, Service, load_registry
from personal_assistant.console.supervisor import (
    ERROR,
    REFUSED,
    RUNNING,
    STOPPED,
    UNHEALTHY,
)

from .conftest import lport, mport

pytestmark = pytest.mark.enable_socket

REPO = Path(__file__).resolve().parents[2]
DEPLOY = REPO / "deploy" / "searxng"
COMPOSE = DEPLOY / "docker-compose.yml"
SETTINGS = DEPLOY / "settings.yml"


# ---- S1: the compose file and settings ------------------------------------------------------------------------------
def _compose() -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(COMPOSE.read_text())
    return data


def _svc() -> dict[str, Any]:
    services = _compose()["services"]
    assert list(services) == ["searxng"]
    svc: dict[str, Any] = services["searxng"]
    return svc


def test_compose_binds_loopback_only():
    svc = _svc()
    assert svc["ports"] == ["127.0.0.1:${JARVIS_SEARXNG_PORT:-28888}:8080"]
    for p in svc["ports"]:
        assert p.startswith("127.0.0.1:") and "0.0.0.0" not in p and "8888:" not in p.split("}")[-1]
    assert "network_mode" not in svc and "networks" not in svc  # its own default project network only
    assert "networks" not in _compose() and "volumes" not in _compose()  # no named volume or external network


def test_compose_is_hardened():
    svc = _svc()
    assert svc.get("privileged") is False
    assert svc["cap_drop"] == ["ALL"] and "cap_add" not in svc
    assert "no-new-privileges:true" in svc["security_opt"]
    assert svc["read_only"] is True
    assert svc["user"] == "977:977"  # the image's searxng user, never root
    assert svc["mem_limit"] and svc["cpus"] <= 1 and svc["pids_limit"] <= 256
    assert svc["healthcheck"]["test"][-1].endswith("/healthz")
    assert (
        svc["restart"] == "unless-stopped"
    )  # owner: always on, back after reboot; console still starts/stops
    assert _compose()["name"] == "jarvis-searxng"
    # the only writable places are tmpfs; the settings file is mounted read-only
    (vol,) = svc["volumes"]
    assert vol["type"] == "bind" and vol["source"] == "./settings.yml" and vol["read_only"] is True
    assert all("noexec" in t for t in svc["tmpfs"])


def test_compose_image_is_official_and_pinned():
    image = _svc()["image"]
    default = image.split(":-", 1)[1].rstrip("}")
    assert default.startswith("docker.io/searxng/searxng@sha256:") and len(default.split("@sha256:")[1]) == 64


def test_secret_comes_from_env_and_is_required():
    env = _svc()["environment"]
    assert env["SEARXNG_SECRET"].startswith("${SEARXNG_SECRET:?")  # compose refuses to run without it
    assert env["FORCE_OWNERSHIP"] == "false"


def test_settings_values():
    s = yaml.safe_load(SETTINGS.read_text())
    assert "secret_key" not in (s.get("server") or {})
    assert s["server"]["limiter"] is False and s["server"]["public_instance"] is False
    assert s["server"]["image_proxy"] is False
    assert "json" in s["search"]["formats"]
    assert s["search"]["safe_search"] == 1
    assert s["search"]["autocomplete"] == ""
    assert s["outgoing"]["request_timeout"] == 5.0
    assert s["general"]["enable_metrics"] is False
    keep = s["use_default_settings"]["engines"]["keep_only"]
    # the engines that answered from this machine in the 10-query live test
    assert {"duckduckgo web", "mojeek", "seznam", "bing", "wikipedia", "bing news", "duckduckgo news"} <= set(
        keep
    )
    # blocked in the 2026-12-23 testing: out by default (README "When engines block")
    assert not {
        "google",
        "startpage",
        "qwant",
        "yahoo",
        "wikidata",
        "duckduckgo",
        "brave",
        "brave.news",
    } & set(keep)
    assert "yandex" not in keep  # answers well, but is the user's call (settings.yml says why)
    for e in s.get("engines", []):
        assert e["name"] in keep  # every override names a kept engine
        assert not ({"api_key", "token", "username", "password"} & set(e))  # nothing that needs an account
    weights = {e["name"]: e.get("weight", 1) for e in s.get("engines", [])}
    assert weights["bing"] < 1  # Bing's off-topic rows rank below the other engines' results


def test_no_secret_in_repo():
    out = [str(p.relative_to(REPO)) for p in (REPO / "deploy/searxng").iterdir()]
    assert sorted(out) <= [
        "deploy/searxng/README.md",
        "deploy/searxng/docker-compose.yml",
        "deploy/searxng/settings.yml",
    ]
    for f in (COMPOSE, SETTINGS):
        text = f.read_text()
        assert "secret_key:" not in text.replace("server.secret_key", "")
        assert "ultrasecretkey" not in text


# ---- docker_service guards -------------------------------------------------------------------------------------------
def test_project_allowlist():
    for bad in ("project-wellbeing", "jarvis", "jarvis-searxng ", "-p", "", None):
        with pytest.raises(ds.DockerRefused):
            ds.check_project(bad)
    assert ds.check_project("jarvis-searxng") == "jarvis-searxng"


def test_port_guard(monkeypatch):
    monkeypatch.setenv("PA_CONSOLE_ALLOW_LIVE_PORTS", "1")  # even then: 8888 is never ours
    for bad in (8888, None, 80, 70000):
        with pytest.raises(ds.DockerRefused):
            ds.check_port(bad)
    assert ds.check_port(28888) == 28888


def test_secret_created_0600_and_reused(tmp_path):
    p = tmp_path / "s" / "secret_key"
    a = ds.ensure_secret(p)
    assert len(a) >= 32 and ds.ensure_secret(p) == a
    assert stat.S_IMODE(p.stat().st_mode) == 0o600 and stat.S_IMODE(p.parent.stat().st_mode) == 0o700


def test_secret_refuses_loose_or_linked(tmp_path):
    p = tmp_path / "secret_key"
    p.write_text("x" * 40)
    p.chmod(0o644)
    with pytest.raises(ds.DockerRefused):
        ds.ensure_secret(p)
    p.unlink()
    (tmp_path / "real").write_text("y" * 40)
    (tmp_path / "real").chmod(0o600)
    p.symlink_to(tmp_path / "real")
    with pytest.raises(ds.DockerRefused):
        ds.ensure_secret(p)


def test_parse_ps_both_formats():
    row = {
        "Name": "jarvis-searxng-searxng-1",
        "State": "running",
        "Health": "healthy",
        "Publishers": [{"URL": "127.0.0.1", "TargetPort": 8080, "PublishedPort": 28888, "Protocol": "tcp"}],
    }
    for text in (json.dumps(row) + "\n", json.dumps([row])):
        (c,) = ds.parse_ps(text)
        assert (c.state, c.health, c.published) == ("running", "healthy", (("127.0.0.1", 28888),))
    assert ds.parse_ps("") == []
    bad = dict(row, Publishers=[{"URL": "0.0.0.0", "PublishedPort": 28888}])
    assert ds.non_loopback(ds.parse_ps(json.dumps(bad))) == ["0.0.0.0:28888"]


def test_docker_env_is_minimal():
    env = ds.docker_env(
        28888,
        "s" * 40,
        {"PATH": "/bin", "COMPOSE_PROJECT_NAME": "x", "COMPOSE_FILE": "y", "LLM_API_KEY": "k"},
    )
    assert env == {"PATH": "/bin", "JARVIS_SEARXNG_PORT": "28888", "SEARXNG_SECRET": "s" * 40}


# ---- S2: the supervisor with a fake docker CLI ---------------------------------------------------------------------
FAKE_DOCKER = r"""#!{py}
import json, os, signal, subprocess, sys
state = os.environ.get("FAKE_DOCKER_STATE") or {state!r}
log = state + ".log"
with open(log, "a") as f:
    f.write(json.dumps({{"argv": sys.argv[1:], "env": sorted(os.environ), "port": os.environ.get("JARVIS_SEARXNG_PORT"),
                        "secret": len(os.environ.get("SEARXNG_SECRET", ""))}}) + "\n")
args = sys.argv[1:]
assert args[:2] == ["compose", "-p"], args
sub = args[5]
cfg = json.load(open(state + ".cfg")) if os.path.exists(state + ".cfg") else {{}}
pidf = state + ".pid"
if sub == "up":
    port = os.environ["JARVIS_SEARXNG_PORT"]
    p = subprocess.Popen([sys.executable, {server!r}, port, "ok"], start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    open(pidf, "w").write(str(p.pid))
    import time, urllib.request
    for _ in range(100):
        try:
            urllib.request.urlopen("http://127.0.0.1:%s/" % port, timeout=0.2); break
        except Exception:
            time.sleep(0.05)
elif sub == "down":
    if os.path.exists(pidf):
        try:
            os.killpg(int(open(pidf).read()), signal.SIGKILL)
        except ProcessLookupError:
            pass
        os.unlink(pidf)
elif sub == "ps":
    if os.path.exists(pidf):
        port = int(os.environ["JARVIS_SEARXNG_PORT"])
        print(json.dumps({{"Name": "c", "State": "running", "Health": "healthy",
                          "Publishers": [{{"URL": cfg.get("addr", "127.0.0.1"), "TargetPort": 8080, "PublishedPort": port}}]}}))
elif sub == "logs":
    print("searxng says hello")
sys.exit(int(cfg.get("rc_" + sub, 0)))
"""


@pytest.fixture
def fake_docker(tmp_path, server_script):
    state = tmp_path / "docker_state"
    p = tmp_path / "bin" / "docker"
    p.parent.mkdir()
    p.write_text(FAKE_DOCKER.format(py=sys.executable, state=str(state), server=str(server_script)))
    p.chmod(0o755)

    class F:
        path = str(p)

        @staticmethod
        def calls() -> list[dict]:
            log = Path(str(state) + ".log")
            return [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []

        @staticmethod
        def configure(**cfg) -> None:
            Path(str(state) + ".cfg").write_text(json.dumps(cfg))

    yield F
    pidf = Path(str(state) + ".pid")
    if pidf.exists():
        import signal

        try:
            os.killpg(int(pidf.read_text()), signal.SIGKILL)
        except ProcessLookupError:
            pass


def docker_service(port: int | None = None, project: str = "jarvis-searxng", **kw) -> Service:
    """`port` is the manifest port; by default one whose shifted (real) port is free right now: lport("searxng")."""
    kw.setdefault("health", "/")
    port = mport("searxng") if port is None else port
    return Service(
        "searxng", "SearXNG", "optional", (), None, port, compose_project=project, compose_file=COMPOSE, **kw
    )


def _sup(make_sup, fake, *services, **kw):
    return make_sup(*services, docker=fake.path, **kw)


def test_start_status_logs_stop(make_sup, fake_docker, monkeypatch):
    monkeypatch.setenv("COMPOSE_PROJECT_NAME", "project-wellbeing")  # must never reach docker
    sup = _sup(make_sup, fake_docker, docker_service())
    assert sup.status("searxng")[0].state == STOPPED
    r = sup.start("searxng")
    assert r.ok and r.status.state == RUNNING and r.status.port == lport("searxng"), r.message
    assert sup.start("searxng").message == "searxng: already running"
    assert "searxng says hello" in sup.logs("searxng")
    assert sup.stop("searxng").ok
    assert sup.status("searxng")[0].state == STOPPED
    calls = fake_docker.calls()
    subs = [c["argv"][5] for c in calls]
    assert "up" in subs and "down" in subs and "logs" in subs
    for c in calls:  # every call: the fixed prefix with the -test project (shifted run), never another name
        assert c["argv"][:5] == ["compose", "-p", "jarvis-searxng-test", "-f", str(COMPOSE)]
        assert (
            "COMPOSE_PROJECT_NAME" not in c["env"]
            and c["port"] == str(lport("searxng"))
            and c["secret"] >= 32
        )
    up = next(c for c in calls if c["argv"][5] == "up")
    assert up["argv"][5:8] == ["up", "-d", "--wait"]
    assert not any(
        "-v" in c["argv"] for c in calls
    )  # a console stop keeps nothing to delete, but never asks for -v


def test_real_project_name_without_offset(make_sup, fake_docker, monkeypatch):
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", "0")
    sup = _sup(make_sup, fake_docker, docker_service())  # offset 0: the manifest port is the real one
    assert sup.start("searxng").ok
    assert {c["argv"][2] for c in fake_docker.calls()} == {"jarvis-searxng"}
    sup.stop("searxng")


def test_other_project_refused_without_running_docker(make_sup, fake_docker):
    sup = _sup(make_sup, fake_docker, docker_service(project="project-wellbeing"))
    r = sup.start("searxng")
    assert not r.ok and r.status.state == REFUSED and "not allowed" in r.message
    assert sup.stop("searxng").ok is False
    assert fake_docker.calls() == []


def test_port_8888_refused_even_with_live_ports(make_sup, fake_docker, monkeypatch):
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", "0")
    monkeypatch.setenv("PA_CONSOLE_ALLOW_LIVE_PORTS", "1")
    sup = _sup(make_sup, fake_docker, docker_service(port=8888))
    r = sup.start("searxng")
    assert not r.ok and r.status.state == REFUSED and "Wellbeing" in r.message
    assert sup.status("searxng")[0].state == REFUSED
    assert fake_docker.calls() == []


def test_kill_switch_blocks_start_not_stop(make_sup, fake_docker):
    sup = _sup(make_sup, fake_docker, docker_service(), kill=True)
    r = sup.start("searxng")
    assert not r.ok and "kill switch" in r.message
    assert not any(c["argv"][5] == "up" for c in fake_docker.calls())
    assert sup.stop("searxng").ok  # stopping only reduces what runs


def test_published_beyond_loopback_is_stopped(make_sup, fake_docker):
    fake_docker.configure(addr="0.0.0.0")
    sup = _sup(make_sup, fake_docker, docker_service())
    r = sup.start("searxng")
    assert not r.ok and r.status.state == UNHEALTHY and "beyond 127.0.0.1" in r.message
    assert [c["argv"][5] for c in fake_docker.calls()][-1] == "down"


def test_compose_failure_reported(make_sup, fake_docker):
    fake_docker.configure(rc_up=1)
    sup = _sup(make_sup, fake_docker, docker_service())
    r = sup.start("searxng")
    assert not r.ok and r.status.state == ERROR and "docker compose up failed" in r.message


def test_up_all_autostarts_search_only_when_web_search_is_on(make_sup, fake_docker):
    for on in (False, True):
        sup = _sup(make_sup, fake_docker, docker_service(), web_search_enabled=lambda on=on: on)
        results = sup.up("all")
        assert [r.status.id for r in results] == (["searxng"] if on else [])
        sup.down("all")
    subs = [c["argv"][5] for c in fake_docker.calls()]
    assert subs.count("up") == 1 and "down" in subs


def test_missing_docker_is_not_installed(make_sup, tmp_path):
    sup = make_sup(docker_service(), docker=str(tmp_path / "no-docker"))
    st = sup.status("searxng")[0]
    assert st.state == "not installed"


# ---- registry -----------------------------------------------------------------------------------------------------
def test_builtin_searxng_is_the_own_docker_instance():
    s = load_registry().get("searxng")
    assert s.docker and s.compose_project == "jarvis-searxng" and s.port == 28888
    assert s.compose_file == COMPOSE and s.health == "/healthz" and not s.external


def _write_config(sandbox: Path, text: str) -> None:
    d = sandbox / "config" / "personal-assistant"
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.toml").write_text(text)
    (d / "config.toml").chmod(0o600)


def test_config_cannot_turn_search_into_a_command(sandbox):
    _write_config(
        sandbox, '[console.services.searxng]\nargv = ["docker", "stop", "project-wellbeing-searxng-1"]\n'
    )
    with pytest.raises(ConsoleConfigError, match="not allowed for a Docker service"):
        load_registry()


def test_config_may_move_the_compose_file(sandbox, tmp_path):
    other = tmp_path / "c.yml"
    _write_config(sandbox, f'[console.services.searxng]\ncompose_file = "{other}"\n')
    assert load_registry().get("searxng").compose_file == other
    _write_config(sandbox, f'[console.services.planner]\ncompose_file = "{other}"\n')
    with pytest.raises(ConsoleConfigError, match="compose file"):
        load_registry()


# ---- adapter default URL and doctor -------------------------------------------------------------------------------
@pytest.fixture
def no_pin(monkeypatch):
    monkeypatch.delenv("PA_PORT_SEARXNG", raising=False)


def test_endpoint_prefers_own_instance(no_pin):
    assert ports.searxng_endpoint(probe=lambda p: p == 28888) == ("http://127.0.0.1:28888", "own")
    url, how = ports.searxng_endpoint(probe=lambda p: p == 8888)  # own down, the shared one answers
    assert (url, how) == ("http://127.0.0.1:8888", "legacy")
    assert "8888" in (ports.searxng_notice(how) or "") and ports.searxng_notice("own") is None
    # nothing answers: the own port (the error names the instance to start), never a blind 8888
    url, how = ports.searxng_endpoint(probe=lambda p: False)
    assert (url, how) == ("http://127.0.0.1:28888", "none")
    assert "pa console up searxng" in (ports.searxng_notice(how) or "")


def test_endpoint_under_tests_never_points_at_8888(no_pin):
    assert ports.searxng_endpoint() == ("http://127.0.0.1:28888", "default")


def test_endpoint_pinned(monkeypatch):
    monkeypatch.setenv("PA_PORT_SEARXNG", "28895")
    assert ports.searxng_endpoint(probe=lambda p: pytest.fail("no probe when pinned")) == (
        "http://127.0.0.1:28895",
        "setting",
    )


def test_client_default_url(no_pin):
    from personal_assistant.adapters.web_search import SearxClient

    assert SearxClient().base_url == "http://127.0.0.1:28888"
    assert SearxClient("http://127.0.0.1:28897").base_url == "http://127.0.0.1:28897"


def test_doctor_row(no_pin):
    from personal_assistant.agent.doctor import searxng_row

    assert searxng_row()["status"] == "ok"  # sandbox: nothing probed
    legacy = searxng_row(probe=lambda p: p == 8888)
    assert legacy["status"] == "warn" and "pa console up searxng" in legacy["fix"]
    assert searxng_row(probe=lambda p: False)["status"] == "warn"
    assert searxng_row(probe=lambda p: p == 28888)["status"] == "ok"


def test_registry_type_is_unchanged_for_plain_services(server_script):
    from .conftest import fake_service

    svc = fake_service(server_script)
    assert not svc.docker and svc.compose_file is None
    assert isinstance(Registry({svc.id: svc}).get("fake"), Service)


def test_real_docker_is_never_run_under_tests(make_sup, monkeypatch):
    calls: list[list[str]] = []
    monkeypatch.setattr(
        ds.subprocess, "run", lambda argv, **kw: calls.append(argv)
    )  # would record any real call
    sup = make_sup(docker_service())  # no fake docker handed in: the real CLI would be used outside tests
    assert sup.status("searxng")[0].state == "not installed"
    assert sup.stop("searxng").ok and not sup.start("searxng").ok
    assert calls == []
