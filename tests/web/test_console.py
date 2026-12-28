# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Console the conversation panel and the Settings overview make the page the one complete interface.
The JavaScript is covered by tests/web/js/console_chat.test.mjs and the real-Chrome check tests/web/js/console_check_2.mjs."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest
from test_console_page import WEB, _browser_port, _playwright_dir, _registry, sandbox  # noqa: F401
from test_pages import Site

from personal_assistant.app import create_app
from personal_assistant.contracts.events import (
    ApprovalRequired,
    Crisis,
    CrisisCard,
    ErrorEvent,
    TextDelta,
    Thinking,
    ToolResultEvent,
    ToolStarted,
    TurnDone,
    TurnStarted,
)
from personal_assistant.contracts.fakes import fake_services
from personal_assistant.contracts.tools import ActionRecord, RiskTier

pytestmark = pytest.mark.enable_socket
ROOT = Path(__file__).resolve().parents[2]
JS = WEB / "static/js"
NEW_JS = (
    "consolechat.js",
    "consolechatlib.js",
    "consolesettings.js",
    "consolesettingslib.js",
    "voicenote.js",
)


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


def _section(html: str, section_id: str) -> str:
    m = re.search(rf'<section[^>]*id="{section_id}"[^>]*>(.*?)</section>', html, re.S)
    assert m, section_id
    return m.group(0)


# ---------------------------------------------------------------- the page


def test_conversation_comes_first_then_today_quick_settings_apps_model(site):
    html = _page(site)
    ids = ["conv-h", "today-h", "quick-h", "set-h", "g-core", "mod-h"]
    at = [html.index(f'id="{i}"') for i in ids]
    assert at == sorted(at), dict(zip(ids, at, strict=True))
    assert html.count("<h1") == 1


def test_conversation_panel_has_the_controls_and_the_empty_state(site):
    html = _page(site)
    conv = _section(html, "conversation")
    assert re.search(r'<h2 id="conv-h">[^<]+</h2>', conv)
    for needle in (
        'id="ask-input"',
        'id="ask-send"',
        'id="ask-stop"',
        'id="mic"',
        'id="mic-note"',
        'id="ask-log"',
        'id="conv-empty"',
        'id="conv-live"',
        'id="ph-evening"',
        'id="ph-week"',
        'id="approvals-waiting"',
    ):
        assert needle in conv, needle
    assert re.search(r'<label[^>]*for="ask-input"', conv), "the message box has a label"
    mic = re.search(r'<button[^>]*id="mic"[^>]*>', conv).group(0)
    assert 'aria-pressed="false"' in mic and 'type="button"' in mic
    stop = re.search(r'<button[^>]*id="ask-stop"[^>]*>', conv).group(0)
    assert "hidden" in stop
    assert re.search(r'id="ph-evening"[^>]*>.*?Evening', conv, re.S) and re.search(
        r'id="ph-week"[^>]*>.*?Week', conv, re.S
    )
    log = re.search(r'<div[^>]*id="ask-log"[^>]*>', conv).group(0)
    assert 'role="log"' in log and 'aria-live="off"' in log, (
        "sentences go to the separate live region, so nothing is read twice"
    )
    live = re.search(r'<div[^>]*id="conv-live"[^>]*>', conv).group(0)
    assert 'aria-live="polite"' in live and "sr-only" in live
    assert "No messages yet" in conv, "empty state in plain words"
    assert re.search(r'id="voice-detail"', html)
    assert "Voice: not connected" in re.search(r'<p[^>]*id="voice-state"[^>]*>(.*?)</p>', html, re.S).group(1)


def test_shortcuts_are_documented_on_the_page_and_match_the_script(site):
    html = _page(site)
    box = re.search(r'<details[^>]*id="shortcuts"[^>]*>(.*?)</details>', html, re.S)
    assert box, "shortcut list on the page"
    shown = re.findall(r"<kbd>([^<]+)</kbd>", box.group(1))
    lib = (JS / "consolechatlib.js").read_text()
    block = re.search(r"export const SHORTCUTS = \[(.*?)\n\];", lib, re.S).group(1)
    coded = re.findall(r'key: "([^"]+)"', block)
    assert shown == coded, (shown, coded)
    # none is a Ctrl/Alt/Cmd combination, so no browser default is overridden while the user is not typing
    assert not any(re.search(r"ctrl|alt|cmd|meta", k, re.I) for k in coded)


def test_settings_overview_is_read_only_with_deep_links_to_real_pages(site):
    html = _page(site)
    box = html[html.index('id="settings-overview"') : html.index('id="groups"')]
    assert re.search(r'<h2 id="set-h">[^<]+</h2>', box)
    assert not re.search(r"<(form|input|select|textarea)\b", box, re.I), (
        "no consent or setting controls in the overview"
    )
    assert not re.search(r'method="post"', box, re.I)
    for sid in ("set-voice", "set-proactive", "set-rituals", "set-plugins", "set-model", "set-advice"):
        assert f'id="{sid}"' in box, sid
        assert f'id="{sid}-body"' in box, sid
    links = re.findall(r'<a[^>]*class="[^"]*set-link[^"]*"[^>]*href="([^"]+)"', box) or re.findall(
        r'<a[^>]*href="([^"]+)"[^>]*class="[^"]*set-link', box
    )
    assert set(links) >= {"/settings#voice-h", "/settings#ann-h", "/settings#model-h", "/settings/advice"}, (
        links
    )
    # every deep link goes to a page (and an anchor) that really exists
    for href in links:
        path, _, frag = href.partition("#")
        r = site.get(path)
        assert r.status_code != 404, href  # the fake app has no runtime, so Advice answers 503 here
        if frag:  # the announcer section is drawn only when the runtime has one, so check the template itself
            assert f'id="{frag}"' in (WEB / "templates/settings.html").read_text(), href
    assert 'id="set-refresh"' in box


def test_no_inline_code_and_no_style_attributes_in_the_new_markup(site):
    html = _page(site)
    assert not re.search(r"<script(?![^>]*\bsrc=)", html, re.I)
    assert not re.search(r"<style\b|\sstyle\s*=|\son[a-z]+\s*=|javascript:", html, re.I)
    csp = site.get("/console").headers["content-security-policy"]
    assert "unsafe-inline" not in csp and "script-src 'self'" in csp and "style-src 'self'" in csp


# ---------------------------------------------------------------- the scripts


def test_new_scripts_build_every_dynamic_string_with_text_nodes():
    for name in NEW_JS + ("console.js",):
        src = (JS / name).read_text()
        assert not re.search(
            r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|\beval\(|new Function|setAttribute\(\s*[\"']style",
            src,
        ), name
        assert not re.search(r"https?://", src), name
        assert not re.search(r"\.style\.cssText|\.setAttribute\(\"on", src), name
    # the one place markdown is rendered is the shared safe renderer (createElement + textContent only)
    chat = (JS / "consolechat.js").read_text()
    assert "renderInto" in chat and "/static/js/mdview.js" in chat


def test_settings_script_only_reads():
    src = (JS / "consolesettings.js").read_text()
    for path in (
        "/api/v1/settings",
        "/api/v1/proactive/status",
        "/api/v1/rituals/due",
        "/api/v1/plugins",
        "/ui/status",
        "/api/v1/advice/status",
    ):
        assert path in src, path
    assert not re.search(r"method\s*:|POST|PUT|PATCH|DELETE|fetch\(", src), "the overview never writes"
    assert "/preview" not in src


def test_conversation_script_uses_the_existing_protocols_only():
    src = (JS / "consolechat.js").read_text()
    for needle in (
        "/ws/chat",
        "user_message",
        "/api/v1/approvals/active",
        "/static/voice/voice-client.js",
        "/api/v1/messages/",
        "/api/v1/conversations/",
    ):
        assert needle in src, needle
    assert "approve, reject" in src.replace("\n", " ") or "chatlink.js" in src, (
        "approve and reject use the existing helper"
    )
    assert "/ws/voice" not in src, "the voice client owns that socket"


def test_css_keeps_to_the_tokens_and_respects_motion_preferences():
    css = (WEB / "static/css/console.css").read_text()
    assert not re.search(r"#[0-9a-fA-F]{3,8}\b|rgba?\(|url\(|@import", css)
    # any animation sits behind the reduced-motion gate
    anim = [m.start() for m in re.finditer(r"@keyframes|animation\s*:", css)]
    assert anim, "a calm listening indicator exists"
    assert "prefers-reduced-motion" in css and "data-motion" in css
    base = (WEB / "static/css/app.css").read_text()
    assert "prefers-reduced-motion: reduce" in base


# ---------------------------------------------------------------- the real event shapes feed the reducer


def _events():
    tid = "11111111-1111-4111-8111-111111111111"
    act = ActionRecord(
        id="22222222-2222-4222-8222-222222222222",
        turn_id=tid,
        tool="momentum.add_task",
        args={"title": "Buy milk", "n": 3},
        preview="Add task: Buy milk",
        tier=RiskTier.CONFIRM,
        status="proposed",
        created_utc=1,
    )
    evs = [
        TurnStarted(turn_id=tid),
        Thinking(turn_id=tid, elapsed_s=2.2, queued=True),
        TextDelta(turn_id=tid, text="Sure. "),
        TextDelta(turn_id=tid, text="Adding it now."),
        ToolStarted(action=act),
        ApprovalRequired(action=act),
        ToolResultEvent(action_id=act.id, ok=True, summary="Added.", link="/ops"),
        Crisis(card=CrisisCard(title="T", body="B", lines=["l1"], link="https://help.example/")),
        ErrorEvent(code="x", message="Nope", retryable=True),
        TurnDone(turn_id=tid, message_id=9),
    ]
    return [json.loads(e.model_dump_json()) for e in evs]


def test_reducer_accepts_the_events_the_server_really_builds(tmp_path):
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    src = tmp_path / "events.json"
    src.write_text(json.dumps(_events()))
    done = subprocess.run(
        [node, str(ROOT / "tests/web/js/console_chat_contract.mjs"), str(src)],
        capture_output=True,
        text=True,
        timeout=60,
        cwd=ROOT,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    out = json.loads(done.stdout)
    assert out["text"] == "Sure. Adding it now."
    assert out["sentences"] == ["Sure.", "Adding it now."]
    assert out["chips"] == [{"state": "ok", "label": "Planner: add task", "text": "Added.", "link": "/ops"}]
    assert out["approvals"] == [
        {"tool": "momentum.add_task", "preview": "Add task: Buy milk", "lines": ["title: Buy milk", "n: 3"]}
    ]
    assert out["error"] == "Nope" and out["retryable"] is True
    assert out["crisis"]["title"] == "T" and out["done"] is True and out["messageId"] == 9
    assert out["status"].startswith("Waiting for the model")


# ---------------------------------------------------------------- runners


def test_javascript_unit_tests_for_the_conversation_and_settings_libraries():
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    done = subprocess.run(
        ["nice", "-n", "10", node, "--test", str(ROOT / "tests/web/js/console_chat.test.mjs")],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=ROOT,
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_browser_wave2_check():
    """Real Chrome against the synthetic server (tests/web/browser/serve_console_one.py) on a port in 28400-28499. The chat
    socket, the voice client and the settings endpoints are mocked in the page, so nothing touches a real model or the voice service."""
    import os
    import shutil
    import socket
    import subprocess
    import tempfile
    import time

    node, pw, chrome = shutil.which("node"), _playwright_dir(), shutil.which("google-chrome")
    if node is None or pw is None or chrome is None:
        pytest.skip("node, playwright or google-chrome is not available")
    port = _browser_port("PA_WAVE2_PORT")
    assert 28400 <= port <= 28499
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", port)) == 0:
            pytest.skip(f"port {port} is in use")
    shots = os.environ.get("PA_SHOT_DIR") or tempfile.mkdtemp(prefix="pa-console-shots-")
    Path(shots).mkdir(parents=True, exist_ok=True)
    env = {
        "PYTHONPATH": str(ROOT / "src"),
        "PATH": "/usr/bin:/bin",
        "PA_PORT": str(port),
        "PA_CONSOLE_PORT_OFFSET": str(port + 11 - 8851),
        "HOME": tempfile.mkdtemp(prefix="pa-console-home-"),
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
            ["nice", "-n", "10", node, str(ROOT / "tests/web/js/console_check_2.mjs"), pw, shots, str(port)],
            capture_output=True,
            text=True,
            timeout=420,
        )
        assert done.returncode == 0, done.stdout + done.stderr
    finally:
        server.terminate()
        server.wait(timeout=15)
