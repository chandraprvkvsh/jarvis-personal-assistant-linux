# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""The Console as the one interface: Today card, quick actions, advice state, what-I-used, voice placeholder.
The JavaScript is covered by tests/web/js/console_one.test.mjs and the browser harness (tests/web/js/console_one_check.mjs)."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest
from test_console_page import WEB, _browser_port, _playwright_dir, _registry, sandbox  # noqa: F401
from test_pages import Site

from personal_assistant.app import create_app
from personal_assistant.console import quick as q
from personal_assistant.contracts.fakes import fake_services

pytestmark = pytest.mark.enable_socket
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def site(sandbox):  # noqa: F811
    sup = _registry(sandbox)
    app = create_app(fake_services(), fake=True)
    app.state.console = sup
    s = Site(app)
    yield s
    for svc in sup.registry.all():
        try:
            sup.stop(svc.id)
        except Exception:  # noqa: S110
            pass
    s.client.close()


def _page(site) -> str:
    r = site.get("/console")
    assert r.status_code == 200
    return r.text


def test_conversation_is_first_then_today_then_quick_actions(site):
    """Moved the conversation to the top (it is the main way in); Today and the quick actions follow."""
    html = _page(site)
    conv, today, quick = (html.index(f'id="{i}"') for i in ("conv-h", "today-h", "quick-h"))
    assert conv < today < quick
    assert re.search(r'<h2 id="today-h">Today</h2>', html)
    assert 'id="today-body"' in html and 'aria-busy="true"' in html


def test_quick_actions_form_is_one_compact_form_with_a_kind_selector(site):
    html = _page(site)
    assert html.count('id="quick-form"') == 1
    sel = re.search(r'<select[^>]*id="quick-kind"[^>]*>(.*?)</select>', html, re.S)
    assert sel, "kind selector is a native select"
    values = re.findall(r'<option value="(\w+)"', sel.group(1))
    assert values == ["task", "reminder", "note", "focus", "lead", "health", "relationship"]
    assert re.search(r'<label[^>]*for="quick-kind"', html)
    assert 'id="quick-fields"' in html and 'id="quick-send"' in html
    assert 'id="quick-status"' in html and 'role="status"' in html
    assert 'id="quick-notice"' in html
    assert 'value="win"' not in html


def test_advice_state_links_to_the_setup_page_and_never_changes_consent(site):
    html = _page(site)
    assert 'id="advice-state"' in html
    assert re.search(r'<a[^>]*href="/settings/advice"[^>]*>Change on the Advice settings page</a>', html)
    # the console page must not contain any consent control
    assert not re.search(r'name="(consent|category|categories|enable|revoke)', html)
    js = (WEB / "static/js/console.js").read_text()
    assert "/api/v1/advice/status" in js
    assert "/settings/advice" not in js, "the page only links to the setup page; the link is in the template"


def test_voice_widget_defaults_to_not_connected_and_is_polite_live(site):
    html = _page(site)
    m = re.search(r'<p[^>]*id="voice-state"[^>]*>(.*?)</p>', html, re.S)
    assert m and "Voice: not connected" in m.group(1)
    assert 'aria-live="polite"' in m.group(0)


def test_script_sends_confirm_request_id_and_never_uses_markup(site):
    js = (WEB / "static/js/console.js").read_text()
    lib = (WEB / "static/js/consolelib.js").read_text()
    assert "crypto.randomUUID()" in js
    assert "confirm: true" in lib and "request_id" in lib
    chat = (WEB / "static/js/consolechat.js").read_text()
    assert "/api/v1/console/overview" in js and "/api/v1/messages/" in chat
    assert "/api/v1/console/quick/" in lib or "/api/v1/console/quick/" in js
    for name, text in (("console.js", js), ("consolelib.js", lib)):
        assert "innerHTML" not in text and "insertAdjacentHTML" not in text, name
        assert not re.search(r"https?://", text), name


def test_css_adds_no_colour_literals_or_external_assets():
    css = (WEB / "static/css/console.css").read_text()
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b|rgba?\(|url\(|@import", css), "use the design tokens only"


def test_external_services_have_no_start_or_stop_in_the_rows(site):
    rows = {r["id"]: r for r in site.get("/api/v1/console/services").json()}
    assert rows["ext"]["startable"] is False and rows["ext"]["managed"] == "console"


@pytest.mark.parametrize(
    ("kind", "body"),
    [
        ("task", {"title": "Buy milk", "due": "2027-01-31", "request_id": "rid-12345678", "confirm": True}),
        ("note", {"text": "hi", "request_id": "rid-12345678", "confirm": True}),
        (
            "focus",
            {
                "kind": "distraction",
                "minutes": 25,
                "category": "Social",
                "request_id": "rid-12345678",
                "confirm": True,
            },
        ),
        (
            "lead",
            {
                "org": "Acme",
                "note": "Called",
                "next_followup": "2027-01-31",
                "request_id": "rid-12345678",
                "confirm": True,
            },
        ),
        ("health", {"text": "knee hurts", "request_id": "rid-12345678", "confirm": True}),
        ("relationship", {"text": "likes tea", "request_id": "rid-12345678", "confirm": True}),
    ],
)
def test_the_bodies_the_page_builds_are_accepted_by_the_server_parsers(kind, body):
    """Mirror of consolelib.quickBody: same keys, so the server's `_only` check accepts them."""
    parse = getattr(q, f"parse_{kind}")
    assert parse(body)
    assert q.common(body) == "rid-12345678"
    q.need_confirm(body)


def test_javascript_unit_tests_for_the_one_interface():
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    done = subprocess.run(
        [node, "--test", str(ROOT / "tests/web/js/console_one.test.mjs")],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=ROOT,
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_browser_one_interface_check():
    """Drives real Chrome against the synthetic server (tests/web/browser/serve_console_one.py) on a port in
    28400-28499: request bodies, double-click, 503 and offline states, XSS, 360 px, contrast, focus, no external requests."""
    import os
    import shutil
    import socket
    import subprocess
    import tempfile
    import time

    node, pw, chrome = shutil.which("node"), _playwright_dir(), shutil.which("google-chrome")
    if node is None or pw is None or chrome is None:
        pytest.skip("node, playwright or google-chrome is not available")
    port = _browser_port("PA_ONE_PORT")
    assert 28400 <= port <= 28499
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", port)) == 0:
            pytest.skip(f"port {port} is in use")
    shots = os.environ.get("PA_SHOT_DIR") or tempfile.mkdtemp(prefix="pa-console-one-shots-")
    env = {
        "PYTHONPATH": str(ROOT / "src"),
        "PATH": "/usr/bin:/bin",
        "PA_PORT": str(port),
        "PA_CONSOLE_PORT_OFFSET": str(
            port + 11 - 8851
        ),  # services land on port+11 and up, inside 28400-28499
        "HOME": tempfile.mkdtemp(prefix="pa-console-one-home-"),
    }
    server = subprocess.Popen(
        [sys.executable, str(ROOT / "tests/web/browser/serve_console_one.py")],
        env=env,
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(80):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.2)
        done = subprocess.run(
            [
                "nice",
                "-n",
                "19",
                node,
                str(ROOT / "tests/web/js/console_one_check.mjs"),
                pw,
                shots,
                str(port),
            ],
            capture_output=True,
            text=True,
            timeout=300,
        )
        assert done.returncode == 0, done.stdout + done.stderr
    finally:
        server.terminate()
        server.wait(timeout=15)
