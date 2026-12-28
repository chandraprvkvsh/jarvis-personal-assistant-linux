"""Defects the real-window QA left open. D7 the window says Jarvis (title, sidebar brand, breadcrumb
root, web manifest, notification app name, reminder clock environment); D8 the search hint shows the real default port."""

from __future__ import annotations

import json
import re
from typing import Any

import pytest

from personal_assistant import ports
from personal_assistant.notify import actions, notify_send_argv


def _title(html: str) -> str:
    m = re.search(r"<title>(.*?)</title>", html, re.S)
    assert m
    return m.group(1).strip()


def test_app_window_title_and_brand_say_jarvis(site: Any) -> None:
    html = site.get("/console").text
    assert _title(html) == "Jarvis"
    assert '<span class="brand-mark" aria-hidden="true"></span><span>Jarvis</span>' in html
    assert "personal assistant</title>" not in html and "<span>Assistant</span>" not in html


@pytest.mark.parametrize(
    ("path", "want"),
    [("/", "Chat - Jarvis"), ("/settings", "Settings - Jarvis"), ("/console/settings", "Settings - Jarvis")],
)
def test_other_pages_end_with_the_name(site: Any, path: str, want: str) -> None:
    html = site.get(path).text
    assert _title(html) == want
    if path != "/console/settings":  # that page's trail starts at Console
        assert '<li><a href="/">Jarvis</a></li>' in html  # breadcrumb root


def test_a_configured_name_replaces_jarvis_everywhere(site: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PA_ASSISTANT_NAME", "Friday")
    html = site.get("/console").text
    assert _title(html) == "Friday" and "<span>Friday</span>" in html
    m = json.loads(site.get("/manifest.webmanifest").text)
    assert m["name"] == "Friday" and m["short_name"] == "Friday"
    assert "--app-name=Friday" in notify_send_argv("t", "b", "low")


def test_a_name_with_markup_is_refused_not_rendered(site: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PA_ASSISTANT_NAME", "<script>x</script>")
    assert _title(site.get("/console").text) == "Jarvis"


def test_manifest_and_notifications_say_jarvis(site: Any) -> None:
    m = json.loads(site.get("/manifest.webmanifest").text)
    assert m["name"] == "Jarvis" and m["short_name"] == "Jarvis"
    assert notify_send_argv("t", "b", "normal")[1] == "--app-name=Jarvis"
    assert actions.notify_send_argv("t", "b")[1] == "--app-name=Jarvis"


def test_search_hint_shows_the_port_from_the_ports_table(site: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    html = site.get("/console/settings").text
    assert f"blank: http://127.0.0.1:{ports.DEFAULT_PORTS['searxng']})" in html
    assert f":{ports.LEGACY_SEARXNG_PORT})" not in html  # 8888 is Project Wellbeing's container
    monkeypatch.setenv("PA_PORT_SEARXNG", "28999")
    assert "blank: http://127.0.0.1:28999)" in site.get("/console/settings").text


# ---------------------------------------------------------------------------------- D10: the window's place is kept
def _post(site: Any, body: Any, *, csrf: bool = True) -> Any:
    headers = {"Origin": "http://127.0.0.1:8780", "Content-Type": "application/json"}
    if csrf:
        headers["X-CSRF-Token"] = site.csrf
    return site.client.post("/api/v1/console/window", content=json.dumps(body), headers=headers)


def test_window_report_is_kept_for_the_next_start(site: Any) -> None:
    from personal_assistant.appshell import launcher, windowmem

    r = _post(site, {"w": 1240, "h": 860, "x": 180, "y": 30})
    assert r.status_code == 200 and r.json() == {"ok": True, "w": 1240, "h": 860, "x": 180, "y": 30}
    assert windowmem.load() == {"w": 1240, "h": 860, "x": 180, "y": 30}
    argv = launcher.browser_argv(
        "google-chrome", "file:///x.html", windowmem.path().parent / "browser-profile"
    )
    assert "--window-size=1240,860" in argv and "--window-position=180,30" in argv


@pytest.mark.parametrize("bad", [{"w": 10, "h": 10}, {"w": "big", "h": 800}, [1, 2], {"w": 1200}])
def test_bad_window_report_is_refused(site: Any, bad: Any) -> None:
    from personal_assistant.appshell import windowmem

    assert _post(site, bad).status_code == 422 and windowmem.load() is None


def test_window_report_needs_the_csrf_header_and_a_small_body(site: Any) -> None:
    from personal_assistant.appshell import windowmem

    assert _post(site, {"w": 1240, "h": 860}, csrf=False).status_code in (401, 403)
    assert _post(site, {"w": 1240, "h": 860, "pad": "x" * 600}).status_code == 413
    assert windowmem.load() is None


def test_every_page_loads_the_window_script(site: Any) -> None:
    for path in ("/console", "/", "/console/settings"):
        assert '<script type="module" src="/static/js/windowmem.js"></script>' in site.get(path).text


def test_approval_history_is_empty_in_demo_mode(site: Any) -> None:
    r = site.get("/api/v1/conversations/console-front-door/approvals")
    assert r.status_code == 200 and r.json() == []


def test_spoken_announcements_fall_back_to_a_notification_titled_jarvis() -> None:
    import inspect

    from personal_assistant.announce import service

    src = inspect.getsource(service)
    assert 'notify, "personal-assistant"' not in src and src.count("notify, assistant_name()") == 2


@pytest.mark.parametrize("path", ["/", "/ops", "/console", "/console/settings", "/settings", "/approvals"])
def test_fired_reminder_toast_is_loaded_on_every_page(site: Any, path: str) -> None:
    html = site.get(path).text
    assert '<script type="module" src="/static/js/reminderbanner.js"></script>' in html
    assert 'id="toasts"' in html  # where the toast is shown
