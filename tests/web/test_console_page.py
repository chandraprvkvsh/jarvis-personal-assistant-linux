# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""The Console page: HTML shell, the tiles' data, CSRF, escaping, no external requests, models panel, login landing,
`pa console window`. The page's JavaScript is covered by tests/web/js/console.test.mjs and the browser harness."""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

import pytest
from test_pages import ORIGIN, Site
from tests import _ports

from personal_assistant import paths
from personal_assistant.app import create_app
from personal_assistant.console.registry import Registry, Service
from personal_assistant.console.supervisor import Supervisor
from personal_assistant.contracts.fakes import fake_services
from personal_assistant.security import auth
from personal_assistant.web import pages

pytestmark = pytest.mark.enable_socket
WEB = Path(pages.__file__).parent
XSS = '<script>window.__x=1</script>" onmouseover="alert(1)'


OFFSET = 20000


@pytest.fixture(autouse=True)
def _app_under_test_is_the_one_at_origin(monkeypatch):
    """These tests send Origin http://127.0.0.1:8780 to an in-process app while a port offset is set. Since the
    offset also moves the assistant's default port, so the port is named here. Nothing listens or connects."""
    monkeypatch.setenv("PA_PORT", "8780")


@pytest.fixture(autouse=True)
def sandbox(tmp_path, monkeypatch):
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", str(OFFSET))  # every port >= 28000
    monkeypatch.delenv("PA_CONSOLE_ALLOW_LIVE_PORTS", raising=False)
    monkeypatch.setattr(paths, "state_dir", lambda: tmp_path / "state")
    # the window tests write <data dir>/console/run; without this a plain pytest run wrote the user's real one
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    return tmp_path


def _registry(tmp_path):
    http = (sys.executable, "-m", "http.server", "{port}", "--bind", "127.0.0.1")
    # manifest ports whose shifted (real) ports are free right now: never fixed numbers, which another checkout's run
    # of this suite (or anything else on the machine) may hold. The claims are given back when the process ends.
    up, idle, missing, ext, off = (p - OFFSET for p in _ports.free_ports(5))
    svcs = [
        Service("up", "Up app (internal-name)", "core", http, None, up),
        Service("idle", "Idle app", "core", http, None, idle),
        Service("missing", XSS, "optional", ("/nonexistent/binary-xyz",), None, missing, install_hint=XSS),
        Service("ext", "Started by hand", "optional", (), None, ext),
        Service("off", "Switched off", "tool", http, None, off, enabled=False),
        Service("deskthing", "Desk", "desk", ("/nonexistent/desk",), None, None),
    ]
    return Supervisor(
        Registry({s.id: s for s in svcs}),
        root=tmp_path / "console",
        kill_switch=lambda: False,
        health_timeout=30.0,  # a loaded machine may need more than 8 s to boot http.server
        stop_timeout=5.0,
    )


@pytest.fixture
def site(sandbox):
    sup = _registry(sandbox)
    app = create_app(fake_services(), fake=True)
    app.state.console = sup
    s = Site(app)
    s.sup = sup
    yield s
    for svc in sup.registry.all():
        try:
            sup.stop(svc.id)
        except Exception:  # noqa: S110
            pass
    s.client.close()


def _h(site):
    return {"Origin": ORIGIN, "X-CSRF-Token": site.csrf}


def test_console_page_renders_with_safe_headers(site):
    r = site.get("/console")
    assert r.status_code == 200
    csp = r.headers["content-security-policy"]
    assert "script-src 'self'" in csp and "unsafe-inline" not in csp and "unsafe-eval" not in csp
    assert r.headers["x-frame-options"] == "DENY" and r.headers["cache-control"] == "no-store"
    html = r.text
    assert html.count("<h1") == 1 and '<main id="main"' in html
    for text in (
        "Tell Console what to do or ask it anything",
        "Core apps",
        "Optional",
        "Tools",
        "Desktop",
        "Today",
        "Model on the other laptop",
        'aria-live="polite"',
        'href="/console" aria-current="page"',
    ):
        assert text in html, text
    assert 'src="/static/js/console.js"' in html and "/static/css/console.css" in html


def test_console_page_has_no_inline_code_and_no_external_address(site):
    html = site.get("/console").text
    assert not re.search(r"<script(?![^>]*\bsrc=)", html, re.I)
    assert not re.search(r"<style\b|\sstyle\s*=|\son[a-z]+\s*=", html, re.I)
    assert not re.search(r"https?://(?!127\.0\.0\.1|localhost)", html)
    for name in ("console.js", "consolelib.js", "console.css"):
        text = next((WEB / "static").rglob(name)).read_text()
        assert not re.search(r"https?://", text), name  # no address of any kind, so no external request
        assert not re.search(r"@import|url\(", text)


def test_js_never_builds_html_from_data():
    for name in ("console.js", "consolelib.js"):
        text = next((WEB / "static/js").glob(name)).read_text()
        code = re.sub(r"//.*", "", text)
        for bad in (
            "innerHTML",
            "outerHTML",
            "insertAdjacentHTML",
            "document.write",
            "eval(",
            "new Function",
            'setAttribute("on',
        ):
            assert bad not in code, (name, bad)


def test_kill_switch_state_is_in_the_header(site):
    assert "Kill switch is off" in site.get("/console").text
    assert site.client.post("/api/v1/kill", json={"on": True}, headers=_h(site)).status_code == 200
    html = site.get("/console").text
    assert "Kill switch is ON" in html and 'data-kill="1"' in html


def test_nav_has_console_and_icon_exists(site):
    html = site.get("/ops").text
    assert 'href="/console"' in html
    assert 'id="i-console"' in (WEB / "static/icons.svg").read_text()


def test_service_rows_for_each_state(site):
    rows = {r["id"]: r for r in site.get("/api/v1/console/services").json()}
    assert rows["idle"]["state"] == "stopped" and rows["idle"]["startable"] is True
    assert rows["missing"]["state"] == "not installed" and XSS[:12] in rows["missing"]["detail"]
    assert rows["ext"]["startable"] is False and rows["ext"]["state"] == "stopped"
    assert rows["off"]["enabled"] is False  # the page leaves switched-off entries out
    r = site.client.post("/api/v1/console/services/up/start", headers=_h(site))
    assert r.status_code == 200 and r.json()["service"]["state"] == "running"
    real = site.sup.registry.get("up").port + OFFSET
    row = None
    end = time.monotonic() + 60.0
    while time.monotonic() < end:  # a status probe that is slow under load reads `starting` first
        row = {r["id"]: r for r in site.get("/api/v1/console/services").json()}["up"]
        if row["state"] == "running":
            break
        time.sleep(0.05)
    assert row and row["state"] == "running" and row["url"] == f"http://127.0.0.1:{real}/"
    assert row["port"] == real
    assert (
        site.client.post("/api/v1/console/services/up/stop", headers=_h(site)).json()["service"]["state"]
        == "stopped"
    )


def test_start_stop_need_csrf_and_origin(site):
    url = "/api/v1/console/services/idle/start"
    assert site.client.post(url).status_code == 403
    assert site.client.post(url, headers={"Origin": ORIGIN}).status_code == 403
    assert (
        site.client.post(
            url, headers={"Origin": "http://evil.example", "X-CSRF-Token": site.csrf}
        ).status_code
        == 403
    )
    assert site.client.post(url, headers={"Origin": ORIGIN, "X-CSRF-Token": "wrong"}).status_code == 403
    assert not site.sup.pid_path("idle").exists()


def test_hostile_text_travels_as_json_data_never_as_html(site):
    r = site.get("/api/v1/console/services")
    assert r.headers["content-type"].startswith("application/json")
    assert XSS[:20] in r.text  # present only as JSON data, escaped by the encoder
    assert XSS not in site.get("/console").text  # and the HTML shell never contains service data


class _Adapter:
    async def check(self):
        return {
            "status": "ok",
            "reachable": True,
            "model": "model-test",
            "latency_ms": 123,
            "reason": "",
            "api_key": "sk-SECRET-VALUE",
            "url": "http://10.0.0.5:1234/v1?key=SECRET",
        }


def test_models_endpoint_returns_only_safe_fields(site):
    site.app.state.model_harness = _Adapter()
    r = site.get("/api/v1/console/models")
    assert r.status_code == 200
    assert r.json() == {
        "status": "ok",
        "reachable": True,
        "model": "model-test",
        "latency_ms": 123,
        "reason": "",
    }
    assert "SECRET" not in r.text


def test_models_endpoint_is_paused_by_the_kill_switch(site):
    class Boom:
        async def check(self):
            raise AssertionError("must not run while the kill switch is on")

    site.app.state.model_harness = Boom()
    site.client.post("/api/v1/kill", json={"on": True}, headers=_h(site))
    r = site.get("/api/v1/console/models")
    assert r.json()["status"] == "paused"


def test_models_endpoint_survives_an_adapter_crash(site):
    class Crash:
        async def check(self):
            raise RuntimeError("secret detail")

    site.app.state.model_harness = Crash()
    r = site.get("/api/v1/console/models")
    assert r.status_code == 200 and r.json()["status"] == "fail" and "secret" not in r.text


# ---- login landing -------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("nxt", "where"),
    [
        ("/console", "/console"),
        ("/", "/"),
        ("", "/"),
        ("https://evil.example/", "/"),
        ("//evil.example", "/"),
        ("/settings", "/"),
    ],
)
def test_login_link_lands_only_on_allowed_pages(sandbox, nxt, where):
    from fastapi.testclient import TestClient

    app = create_app(fake_services(), auth=True)
    c = TestClient(app, base_url=ORIGIN, follow_redirects=False)
    tok = auth.create_login_token()
    r = c.get("/auth", params={"t": tok, "next": nxt})
    assert r.status_code == 303 and r.headers["location"] == where


# ---- pa console window ---------------------------------------------------------------------------------------


def test_window_command_never_prints_the_token_nor_puts_it_in_argv(monkeypatch, capsys):
    import shutil
    import subprocess

    from personal_assistant import paths
    from personal_assistant.console import cli

    argvs, pages = [], []
    monkeypatch.setattr(cli, "HANDOFF_WAIT", 0)
    monkeypatch.setattr(cli, "_server_up", lambda base: True)
    monkeypatch.setattr(shutil, "which", lambda n: f"/usr/bin/{n}" if n == "chromium" else None)

    def fake_popen(cmd, **kw):
        argvs.append(list(cmd))
        path = Path(cmd[-1].removeprefix("--app=").removeprefix("file://"))
        pages.append((path.read_text(), path.stat().st_mode & 0o777, path.parent.stat().st_mode & 0o777))

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    assert cli._window(None) == 0
    out = capsys.readouterr()
    text, mode, dmode = pages[0]
    token = re.search(r"t=([\w-]+)", text).group(1)
    assert "&amp;next=/console" in text and "/auth?t=" in text  # the page redirects to the login address
    assert mode == 0o600 and dmode == 0o700
    assert all(token not in a for a in argvs[0]) and argvs[0][-1].startswith("--app=file://")
    assert token not in out.out + out.err and "/console" in out.out
    run = paths.data_dir() / "console" / "run"
    assert not list(run.glob("window-*.html"))  # deleted after use


def test_window_page_is_swept_even_when_no_browser(monkeypatch, capsys):
    from personal_assistant import paths
    from personal_assistant.console import cli

    monkeypatch.setattr(cli, "_server_up", lambda base: True)
    monkeypatch.setattr(cli, "_launch", lambda url: "")
    assert cli._window(None) == 1
    assert not list((paths.data_dir() / "console" / "run").glob("window-*.html"))


def test_window_command_when_server_down_or_no_browser(monkeypatch, capsys):
    from personal_assistant.console import cli

    monkeypatch.setattr(cli, "_server_up", lambda base: False)
    assert cli._window(None) == 1 and "pa serve" in capsys.readouterr().out
    monkeypatch.setattr(cli, "_server_up", lambda base: True)
    monkeypatch.setattr(cli, "_launch", lambda url: "")
    assert cli._window(None) == 1
    out = capsys.readouterr().out
    assert "pa open" in out and "auth?t=" not in out


@pytest.mark.parametrize(
    ("have", "platform", "expect"),
    [
        ({"chromium", "xdg-open"}, "linux", ["chromium", "--app=http://x/"]),
        ({"google-chrome", "xdg-open"}, "linux", ["google-chrome", "--app=http://x/"]),
        ({"chromium-browser"}, "linux", ["chromium-browser", "--app=http://x/"]),
        ({"xdg-open"}, "linux", ["xdg-open", "http://x/"]),
        ({"open"}, "darwin", ["open", "http://x/"]),
        (set(), "linux", None),
    ],
)
def test_launch_picks_browser_then_opener(monkeypatch, have, platform, expect):
    import shutil
    import subprocess

    from personal_assistant.console import cli

    calls = []
    monkeypatch.setattr(shutil, "which", lambda n: f"/usr/bin/{n}" if n in have else None)
    monkeypatch.setattr(subprocess, "Popen", lambda cmd, **kw: calls.append(cmd))
    monkeypatch.setattr(sys, "platform", platform)
    got = cli._launch("http://x/")
    assert calls == ([expect] if expect else []) and got == (expect[0] if expect else "")


# ---- real browser --------------------------------------------------------------------------------------------


def _browser_port(env_name: str) -> int:
    """The page's port for a browser check: $<env_name> when set, else the first of 18 consecutive ports in 28400-28499
    that are free right now (the page on it, its throwaway services on +11..+17). Never a fixed number: the old defaults
    (28780, 28440, 28460) are held by the user's install or by another checkout's run more often than not."""
    import os

    raw = os.environ.get(env_name)
    if raw:
        return int(raw)
    try:
        return _ports.free_block(18, 28400, 28499)
    except RuntimeError as e:
        pytest.skip(str(e))


def _playwright_dir():
    import os

    for cand in (
        os.environ.get("PA_PLAYWRIGHT_DIR"),
        str(Path.home() / "projects/project-wellbeing"),
    ):
        if cand and (Path(cand) / "node_modules/playwright").is_dir():
            return cand
    return None


def test_javascript_unit_tests_for_the_console():
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    root = Path(__file__).resolve().parents[2]
    done = subprocess.run(
        [node, "--test", str(root / "tests/web/js/console.test.mjs")],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=root,
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_browser_console_check():
    """360 px, focus order and rings, contrast in light and dark, XSS, stop-confirm, banner, pause-when-hidden, no
    external request. Skipped when node, Playwright or Chrome is missing. Screenshots go to PA_SHOT_DIR (or a temp dir)."""
    import os
    import shutil
    import socket
    import subprocess
    import tempfile
    import time

    node, pw, chrome = shutil.which("node"), _playwright_dir(), shutil.which("google-chrome")
    if node is None or pw is None or chrome is None:
        pytest.skip("node, playwright or google-chrome is not available")
    port = _browser_port("PA_CHECK_PORT")
    offset = port + 11 - 8851  # services land inside the same range as the page
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", port)) == 0:
            pytest.skip(f"port {port} is in use")
    root = Path(__file__).resolve().parents[2]
    shots = os.environ.get("PA_SHOT_DIR") or tempfile.mkdtemp(prefix="pa-console-shots-")
    env = {
        "PYTHONPATH": str(root / "src"),
        "PATH": "/usr/bin:/bin",
        "PA_PORT": str(port),
        "PA_CONSOLE_PORT_OFFSET": str(offset),
        "HOME": tempfile.mkdtemp(prefix="pa-console-home-"),
    }
    server = subprocess.Popen(
        [sys.executable, str(root / "tests/web/browser/serve_console_synthetic.py")],
        env=env,
        cwd=root,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(60):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.2)
        done = subprocess.run(
            ["nice", "-n", "19", node, str(root / "tests/web/js/console_check.mjs"), pw, shots, str(port)],
            capture_output=True,
            text=True,
            timeout=240,
        )
        assert done.returncode == 0, done.stdout + done.stderr
    finally:
        server.terminate()
        server.wait(timeout=15)
