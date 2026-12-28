"""UI v2: shell, sprite, tracker parsing, fixtures, JS unit tests (node) and a short browser smoke test."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from test_pages import ORIGIN, Site, site  # noqa: F401  (fixture)

from personal_assistant.contracts.ops import OpsItem
from personal_assistant.web import appearance, pages, tracker

WEB = Path(pages.__file__).parent
ROOT = Path(__file__).resolve().parents[2]


def test_every_icon_used_exists_in_the_sprite() -> None:
    sprite = (WEB / "static/icons.svg").read_text()
    have = set(re.findall(r'<symbol id="i-([a-z-]+)"', sprite))
    used: set[str] = set()
    for tpl in (WEB / "templates").glob("*.html"):
        used |= set(re.findall(r"icon\('([a-z-]+)'", tpl.read_text()))
    for js in (WEB / "static/js").glob("*.js"):
        text = js.read_text()
        used |= set(re.findall(r'\bicon\("([a-z-]+)"', text))
        used |= set(re.findall(r'iconButton\("([a-z-]+)"', text))
        used |= set(re.findall(r'icon: "([a-z-]+)"', text))
    from personal_assistant.web.render import NAV

    used |= {key for _h, _l, key in NAV}
    assert used - have == set(), used - have
    assert "style=" not in sprite and "<script" not in sprite


def test_shell_has_skip_link_landmarks_breadcrumbs_and_status_chips(site: Site) -> None:  # noqa: F811
    html = site.get("/ops").text
    assert 'class="skip" href="#main"' in html
    assert 'aria-label="Breadcrumb"' in html and 'aria-current="page">Tracker' in html
    for ident in ("model-chip", "kill-chip", "voice-chip", "bell-btn", "palette", "toast-live"):
        assert f'id="{ident}"' in html
    assert 'rel="manifest"' in html and "/static/icons/jarvis-mark.svg" in html


def test_ui_status_reports_model_kill_switch_and_pending(site: Site) -> None:  # noqa: F811
    data = site.get("/ui/status").json()
    assert data["kill_switch"] is False and data["fake"] is True
    assert data["model"]["ok"] is True and len(data["pending"]) == 1
    site.post("/settings/kill", {"state": "on"})
    assert site.get("/ui/status").json()["kill_switch"] is True


def test_manifest_and_favicon(site: Site) -> None:  # noqa: F811
    m = site.get("/manifest.webmanifest")
    assert m.status_code == 200 and json.loads(m.text)["start_url"] == "/"
    assert site.get("/favicon.ico").headers["content-type"].startswith("image/svg")


def test_fixtures_exist_only_in_fake_mode(site: Site) -> None:  # noqa: F811
    assert site.get("/ui/fixtures/briefing").json()["summary_lines"]
    assert site.get("/ui/fixtures/search?q=pricing").json()["results"][0]["chunk_id"]
    assert site.get("/ui/fixtures/memory/suggestions").json()
    site.app.state.fake = False
    for path in ("briefing", "routines", "search/status", "memory/suggestions"):
        assert site.get(f"/ui/fixtures/{path}").status_code == 404, path


def test_fixture_routines_follow_the_real_shape_and_check_csrf(site: Site) -> None:  # noqa: F811
    headers = {"Origin": ORIGIN, "X-CSRF-Token": site.csrf}
    body = {
        "name": "Test",
        "trigger": {"kind": "time", "spec": {"at": "08:00"}},
        "action": {"tool": "ops.snapshot", "args": {}, "notify": True},
    }
    assert site.client.post("/ui/fixtures/routines", json=body).status_code == 403
    r = site.client.post("/ui/fixtures/routines", json=body, headers=headers)
    assert r.status_code == 201
    row = r.json()
    assert row["enabled"] is False and row["run_count"] == 0 and row["last_status"] is None  # off by default
    rid = row["id"]
    assert site.client.patch(f"/ui/fixtures/routines/{rid}", json={"enabled": True}, headers=headers).json()[
        "enabled"
    ]
    ran = site.client.post(f"/ui/fixtures/routines/{rid}/run", headers=headers).json()
    assert ran["run_count"] == 1 and ran["last_status"] == "ok"
    assert site.client.delete(f"/ui/fixtures/routines/{rid}", headers=headers).status_code == 204
    assert site.client.post("/ui/fixtures/routines", json={"name": ""}, headers=headers).status_code == 422


def test_fixture_suggestions_accept_and_dismiss(site: Site) -> None:  # noqa: F811
    headers = {"Origin": ORIGIN, "X-CSRF-Token": site.csrf}
    first, second = (s["id"] for s in site.get("/ui/fixtures/memory/suggestions").json())
    assert (
        site.client.post(f"/ui/fixtures/memory/suggestions/{first}/accept", headers=headers).status_code
        == 201
    )
    assert (
        site.client.post(f"/ui/fixtures/memory/suggestions/{second}/dismiss", headers=headers).status_code
        == 204
    )
    assert site.get("/ui/fixtures/memory/suggestions").json() == []


def test_tools_for_routines_exclude_confirm_health_and_desktop(site: Site) -> None:  # noqa: F811
    tools = site.get("/ui/tools").json()["tools"]
    names = {t["name"] for t in tools}
    assert "ops.snapshot" in names and "notes.search" in names
    assert not names & {"desktop.run", "memory.forget"}
    assert all(t["tier"] in ("read", "low") for t in tools)
    assert all(t["source"] not in ("vitalis", "wellbeing", "desktop") for t in tools)
    search = next(t for t in tools if t["name"] == "notes.search")
    assert {f["name"] for f in search["fields"]} == {"query", "limit"}
    assert next(f for f in search["fields"] if f["name"] == "query")["required"] is True


def test_tracker_endpoint_fake_and_live_shapes(site: Site) -> None:  # noqa: F811
    fake = site.get("/ui/tracker").json()
    assert fake["source"] == "fake" and len(fake["distraction"]) == 14 and fake["fellowship"]["days"] == 67
    site.app.state.fake = False
    live = site.get("/ui/tracker").json()
    assert live["source"] == "live" and live["distraction"] is None and "pipeline" in live


def test_parse_pipeline_pace_timeline_goals_fellowship() -> None:
    items = [OpsItem(label="stages", value="{'lead': 10, 'won': 2}"), OpsItem(label="Follow-ups", value="4")]
    stages, facts = tracker.parse_stages(items)
    assert stages == [{"name": "lead", "count": 10}, {"name": "won", "count": 2}]
    assert facts == [{"label": "Follow-ups", "value": "4"}]
    assert tracker.parse_pace(
        [OpsItem(label="gym", value="3/4", detail="on track"), OpsItem(label="x", value="n/a")]
    ) == [{"key": "gym", "done": 3.0, "target": 4.0, "pace": "on track"}]
    rows = tracker.parse_timeline(
        [OpsItem(label="Block: Deep", value="10:00-12:00"), OpsItem(label="Task A", value="2026-12-12")],
        [OpsItem(label="Call", value="Thu 09:30", detail="pending")],
    )
    assert [r["kind"] for r in rows] == ["reminder", "block", "task"]
    from datetime import date

    g = tracker.parse_goals([OpsItem(label="Ship", value="2026-12-20")], date(2026, 12, 10))
    assert g[0]["days_left"] == 10
    assert tracker.parse_fellowship(
        [OpsItem(label="Fellowship", value="67 days", detail="2027-02-15 (Asia/Kolkata)")]
    ) == {
        "label": "Fellowship",
        "days": 67,
        "date": "2027-02-15",
    }
    assert tracker.parse_fellowship([OpsItem(label="Fellowship", value="3 days ago")])["days"] == -3  # type: ignore[index]
    assert tracker.parse_fellowship([]) is None


def test_demo_assistant_only_replaces_the_plain_echo(site: Site) -> None:  # noqa: F811
    from personal_assistant.contracts.fakes import FakeAssistantService

    site.get("/")
    assert getattr(site.app.state.services.assistant, "demo", False) is True
    custom = FakeAssistantService(script=[])
    site.app.state.services.assistant = custom
    site.get("/")
    assert site.app.state.services.assistant is custom


def test_new_palette_key_and_density_tokens_match_css() -> None:
    css = (WEB / "static/css/app.css").read_text()
    for theme in ("light", "dark"):
        assert appearance.PALETTES[theme]["raised"] in css
    for token in ("--s1", "--radius-lg", "--fs-2xl", "--elev-3", "--dur-2", "--sidebar-w"):
        assert token in css
    assert "prefers-reduced-motion" in css and 'data-motion="reduced"' in css
    assert "@media print" in (WEB / "static/css/pages.css").read_text()


def test_no_inline_handlers_or_unsafe_dom_sinks_in_scripts() -> None:
    for js in (WEB / "static/js").glob("*.js"):
        text = re.sub(r"//.*", "", js.read_text())
        assert "innerHTML" not in text and "outerHTML" not in text and "insertAdjacentHTML" not in text, (
            js.name
        )
        assert "document.write" not in text and "eval(" not in text and "new Function" not in text, js.name
        assert not re.search(r"setAttribute\(\s*['\"]on", text), js.name
        assert not re.search(r"setAttribute\(\s*['\"]style", text), js.name


def test_javascript_unit_tests_pass() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    tests = sorted(str(p) for p in (ROOT / "tests/web/js").glob("*.test.mjs"))
    done = subprocess.run([node, "--test", *tests], capture_output=True, text=True, cwd=ROOT, timeout=120)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-1000:]


def test_page_titles_and_headings(site: Site) -> None:  # noqa: F811
    for path in ("/briefing", "/routines", "/log", "/search", "/onboarding"):
        html = site.get(path).text
        assert html.count("<h1") == 1, path
    assert 'type="search"' in site.get("/search?q=a%22%3E%3Cscript%3E").text
    assert "<script>alert" not in site.get("/search?q=%22%3E%3Cscript%3Ealert(1)%3C/script%3E").text


def _playwright_dir() -> str | None:
    import os

    for cand in (
        os.environ.get("PA_PLAYWRIGHT_DIR"),
        str(Path.home() / "projects/project-wellbeing"),
    ):
        if cand and (Path(cand) / "node_modules/playwright").is_dir():
            return cand
    return None


@pytest.mark.enable_socket
def test_browser_smoke_chat_markdown_xss_palette_and_tracker_layout() -> None:
    """Critical interactions in a real browser against `pa serve --fake`. Skipped when node or playwright is missing."""
    import socket
    import sys
    import time

    node, pw = shutil.which("node"), _playwright_dir()
    if node is None or pw is None:
        pytest.skip("node or playwright is not available")
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", 8780)) == 0:
            pytest.skip("port 8780 is in use")
    env = {"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"}
    server = subprocess.Popen(
        [sys.executable, "-m", "personal_assistant.cli", "serve", "--fake"],
        env=env,
        cwd=ROOT,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(50):
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", 8780)) == 0:
                    break
            time.sleep(0.2)
        done = subprocess.run(
            ["nice", "-n", "19", node, str(ROOT / "tests/web/js/smoke.mjs"), pw],
            capture_output=True,
            text=True,
            timeout=180,
        )
        assert done.returncode == 0, done.stdout + done.stderr
    finally:
        server.terminate()
        server.wait(timeout=10)


def test_settings_has_voice_approvals_section_with_class_lists(site: Site) -> None:  # noqa: F811
    html = site.get("/settings").text
    assert 'id="voice-approvals"' in html and 'id="va-warning"' in html and 'role="alert"' in html
    assert "momentum.mark_done" in html and "focus_shield.log_distraction" in html  # voice-approvable
    assert "desktop.run" in html and "Physical only" in html
    assert "I understand, switch to convenience" in html


def test_voice_classes_come_from_the_policy_allowlist() -> None:
    from personal_assistant.agent.policy import VOICE_CLASS

    vc = pages.voice_classes()
    assert set(vc["say_yes"]) | set(vc["code"]) == set(VOICE_CLASS)
    assert "memory.forget" in vc["code"] and "memory.remember" not in set(vc["say_yes"]) | set(vc["code"])
    assert "momentum.mark_done" in vc["code"]
    assert "desktop.run" in vc["physical"] and not set(vc["physical"]) & set(VOICE_CLASS)


def test_approvals_page_says_health_and_desktop_are_physical_only(site: Site) -> None:  # noqa: F811
    html = site.get("/approvals").text
    assert "physical-only" in html and "desktop control" in html


def test_shell_has_the_active_approval_banner_without_the_code_in_markup(site: Site) -> None:  # noqa: F811
    html = site.get("/").text
    assert 'id="approval-banner"' in html and 'aria-live="assertive"' in html
    assert "amber falcon" not in html


def test_fake_active_challenge_fixture_and_voice_settings(site: Site) -> None:  # noqa: F811
    active = site.get("/ui/fixtures/approvals/active")
    assert active.headers["cache-control"] == "no-store"
    assert active.json()["code"] == "amber falcon" and active.json()["buttons"] is True
    headers = {"Origin": ORIGIN, "X-CSRF-Token": site.csrf}
    s = site.get("/ui/fixtures/voice-approvals/settings").json()
    assert s["settings"]["mode"] == "standard" and "Convenience mode" in s["convenience_risks"]
    put = site.client.put(
        "/ui/fixtures/voice-approvals/settings", json={"mode": "convenience"}, headers=headers
    )
    assert put.json()["settings"]["mode"] == "convenience"


def test_actions_show_how_each_approval_was_given(site: Site) -> None:  # noqa: F811
    import sqlite3

    conn = sqlite3.connect(":memory:")
    conn.execute("CREATE TABLE audit_log(ts, actor, event, tool, action_id, outcome, detail_json)")
    conn.execute(
        "INSERT INTO audit_log VALUES(1,'user','approval.decided',NULL,'a1','approved','{\"via\": \"voice_code\"}')"
    )
    site.app.state.runtime = type("R", (), {"conn": conn})()
    from starlette.requests import Request

    req = Request({"type": "http", "app": site.app, "headers": []})
    assert pages._approval_vias(req, ["a1", "a2"]) == {"a1": "voice_code"}
    assert pages.VIA_LABELS["voice_code"] == "Voice: code"
    assert pages.VIA_LABELS.keys() == {"click", "voice_yes", "voice_code", "notification", "hotkey"}
    html = site.get("/actions").text
    assert "Approved by" in html
