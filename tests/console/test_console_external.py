# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Externally managed services (planner, vitalis, work in other containers): state from a health URL only, never
started or stopped by the console. Test ports are 29xxx on loopback."""

from __future__ import annotations

import subprocess
import sys
import time

import pytest
from fastapi.testclient import TestClient

from personal_assistant import paths
from personal_assistant.app import create_app
from personal_assistant.console.registry import ConsoleConfigError, Registry, load_registry
from personal_assistant.console.supervisor import RUNNING, Supervisor
from personal_assistant.contracts.fakes import fake_services
from personal_assistant.security import auth

pytestmark = pytest.mark.enable_socket
ORIGIN = "http://127.0.0.1:8780"
GOOD = {"Origin": ORIGIN, "X-CSRF-Token": "csrfval"}
PLAIN = "runs in its own container: manage it with docker compose"


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for k in (
        "PA_CONSOLE_MODE",
        "PA_CONSOLE_EXTERNAL",
        "PA_SIBLING_URL_MOMENTUM",
        "PA_SIBLING_URL_VITALIS",
        "PA_SIBLING_URL_BUSINESS_HUB",
        "PA_ALLOWED_SIBLING_HOSTS",
        "PA_PORT_MOMENTUM",
    ):
        monkeypatch.delenv(k, raising=False)


def make(tmp_path, **kw):
    return Supervisor(load_registry(), root=tmp_path / "console", kill_switch=lambda: False, **kw)


def test_default_mode_is_console_managed(tmp_path):
    reg = load_registry()
    assert all(reg.get(s).managed == "console" for s in ("planner", "vitalis", "work"))


def test_container_mode_marks_the_three_siblings_external(monkeypatch):
    monkeypatch.setenv("PA_CONSOLE_MODE", "container")
    reg = load_registry()
    for s in ("planner", "vitalis", "work"):
        assert reg.get(s).managed == "external"
    assert reg.get("voicelog").managed == "console" and reg.get("assistant").managed == "console"


def test_explicit_external_marks_only_that_sibling_external(monkeypatch):
    # a sibling URL alone only points the adapters; PA_CONSOLE_EXTERNAL selects external mode
    monkeypatch.setenv("PA_SIBLING_URL_MOMENTUM", "http://127.0.0.1:8765")
    assert load_registry().get("planner").managed == "console"
    monkeypatch.setenv("PA_CONSOLE_EXTERNAL", "planner")
    reg = load_registry()
    assert reg.get("planner").managed == "external" and reg.get("vitalis").managed == "console"


def test_state_comes_from_the_health_url_only(tmp_path, monkeypatch, free_port):
    port = str(free_port())
    monkeypatch.setenv(
        "PA_CONSOLE_PORT_OFFSET", ""
    )  # external mode ignores the offset and the protected-port rule
    monkeypatch.setenv("PA_PORT_MOMENTUM", port)
    monkeypatch.setenv("PA_CONSOLE_EXTERNAL", "planner")
    monkeypatch.setenv("PA_SIBLING_URL_MOMENTUM", f"http://127.0.0.1:{port}")
    sup = make(tmp_path)
    st = [s for s in sup.status("all") if s.id == "planner"][0]
    assert st.state == "unreachable" and st.pid is None
    srv = subprocess.Popen(
        [sys.executable, "-m", "http.server", port, "--bind", "127.0.0.1"],  # noqa: S603
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(100):
            if sup.status("planner")[0].state == RUNNING:
                break
            time.sleep(0.1)
        assert sup.status("planner")[0].state == RUNNING
    finally:
        srv.kill()
        srv.wait()
    assert sup.status("planner")[0].state == "unreachable"


def test_container_mode_without_url_is_unreachable_with_a_hint(tmp_path, monkeypatch):
    monkeypatch.setenv("PA_CONSOLE_MODE", "container")
    st = make(tmp_path).status("planner")[0]
    assert st.state == "unreachable" and "PA_SIBLING_URL_MOMENTUM" in st.detail


def test_disallowed_host_is_never_contacted(tmp_path, monkeypatch):
    monkeypatch.setenv("PA_CONSOLE_EXTERNAL", "planner")
    monkeypatch.setenv(
        "PA_SIBLING_URL_MOMENTUM", "http://evil.example:8765"
    )  # not on PA_ALLOWED_SIBLING_HOSTS
    st = make(tmp_path).status("planner")[0]
    assert st.state == "unreachable" and "PA_SIBLING_URL_MOMENTUM" in st.detail


def test_start_and_stop_answer_in_plain_words_and_never_run_anything(tmp_path, monkeypatch):
    monkeypatch.setenv("PA_CONSOLE_MODE", "container")
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", "")  # 8765 is a protected port: must not be the reason
    sup = make(tmp_path)
    for verb in (sup.start, sup.stop):
        r = verb("planner")
        assert not r.ok and PLAIN in r.message and "Planner" in r.message
        assert "protected" not in r.message and "live app" not in r.message
    assert not sup.run_dir.exists() or not list(sup.run_dir.glob("planner*"))
    assert all(r.ok is False for r in [sup.start("vitalis"), sup.start("work")])
    assert sup.up("all") == []  # `up all` never starts an external service
    assert not [r for r in sup.down("all") if r.status.id == "planner"]


def test_config_can_mark_a_service_external():
    from personal_assistant.console.registry import _apply

    with pytest.raises(ConsoleConfigError):
        _apply(None, "x", {"title": "X", "argv": ["x"], "managed": "elsewhere"})
    assert _apply(None, "x", {"title": "X", "argv": ["x"], "managed": "external"}).managed == "external"
    assert isinstance(Registry({}), Registry)


def test_api_rows_and_409_message(tmp_path, monkeypatch):
    monkeypatch.setenv("PA_CONSOLE_MODE", "container")
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", "")
    monkeypatch.setattr(paths, "state_dir", lambda: tmp_path / "state")
    app = create_app(fake_services(), auth=True)
    app.state.console = make(tmp_path)
    c = TestClient(app, base_url=ORIGIN)
    assert c.get(f"/auth?t={auth.create_login_token()}", follow_redirects=False).status_code == 303
    c.cookies.set("pa_csrf", "csrfval")
    rows = {r["id"]: r for r in c.get("/api/v1/console/services").json()}
    for sid in ("planner", "vitalis", "work"):
        assert rows[sid]["managed"] == "external" and rows[sid]["startable"] is False
        assert rows[sid]["state"] in ("running", "unreachable") and rows[sid]["url"] is None
    assert rows["voicelog"]["managed"] == "console" and rows["voicelog"]["startable"] is True
    for verb in ("start", "stop"):
        r = c.post(f"/api/v1/console/services/planner/{verb}", headers=GOOD)
        assert r.status_code == 409 and PLAIN in r.json()["detail"]
