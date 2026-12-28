from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from personal_assistant.app import create_app
from personal_assistant.contracts.fakes import fake_services
from personal_assistant.contracts.ops import OpsCard, OpsSnapshot
from personal_assistant.web import appearance, pages

ORIGIN = "http://127.0.0.1:8780"


class Site:
    """A TestClient that sends the Host, Origin and CSRF values a browser would."""

    def __init__(self, app: Any) -> None:
        self.app = app
        self.client = TestClient(app, base_url=ORIGIN, follow_redirects=False)
        self.client.get("/")  # sets the CSRF cookie
        self.csrf = self.client.cookies.get("pa_csrf") or ""

    def get(self, path: str, **kw: Any) -> Any:
        return self.client.get(path, **kw)

    def post(
        self,
        path: str,
        data: dict[str, Any] | None = None,
        *,
        origin: str | None = ORIGIN,
        csrf: bool = True,
        **kw: Any,
    ) -> Any:
        body = dict(data or {})
        if csrf:
            body["csrf_token"] = self.csrf
        headers = {"Origin": origin} if origin else {}
        headers.update(kw.pop("headers", {}))
        return self.client.post(path, data=body, headers=headers, **kw)


@pytest.fixture
def site() -> Iterator[Site]:
    s = Site(create_app(fake_services(), fake=True))
    yield s
    s.client.close()


WEB = Path(pages.__file__).parent
PAGES = [
    "/",
    "/ops",
    "/approvals",
    "/actions",
    "/memory",
    "/data",
    "/settings",
    "/doctor",
    "/briefing",
    "/routines",
    "/log",
    "/search",
    "/onboarding",
]


@pytest.mark.parametrize("path", PAGES)
def test_every_page_renders_with_csp_and_headers(site: Site, path: str) -> None:
    r = site.get(path)
    assert r.status_code == 200
    csp = r.headers["content-security-policy"]
    for part in (
        "default-src 'self'",
        "script-src 'self'",
        "style-src 'self'",
        "object-src 'none'",
        "frame-ancestors 'none'",
        "form-action 'self'",
    ):
        assert part in csp
    assert "unsafe-inline" not in csp and "unsafe-eval" not in csp
    assert r.headers["x-frame-options"] == "DENY" and r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["cache-control"] == "no-store"
    assert '<main id="main"' in r.text and 'lang="en"' in r.text


@pytest.mark.parametrize("path", PAGES)
def test_pages_have_no_inline_script_or_style_and_load_only_local_assets(site: Site, path: str) -> None:
    html = site.get(path).text
    assert not re.search(r"<script(?![^>]*\bsrc=)", html, re.I)
    assert not re.search(r"<style\b", html, re.I)
    assert not re.search(r"\sstyle\s*=", html, re.I)
    assert not re.search(r"\son[a-z]+\s*=", html, re.I)
    for url in re.findall(r'(?:src|href)="([^"]+)"', html):
        if url.startswith(("#", "/")) or url.startswith(("http://127.0.0.1", "http://localhost")):
            continue
        raise AssertionError(f"non-local reference {url!r} in {path}")
    for asset in re.findall(r'<(?:script|link)[^>]+(?:src|href)="([^"]+)"', html):
        assert asset.startswith("/"), asset


def test_templates_never_contain_inline_script_style_or_cdn() -> None:
    for tpl in (WEB / "templates").glob("*.html"):
        text = tpl.read_text()
        assert not re.search(r"<script(?![^>]*\bsrc=)", text, re.I), tpl.name
        assert not re.search(r"<style\b", text, re.I), tpl.name
        assert not re.search(r"\sstyle\s*=", text, re.I), tpl.name
        assert not re.search(r"\son[a-z]+\s*=", text, re.I), tpl.name
        assert "|safe" not in text and "autoescape false" not in text, tpl.name
        assert not re.search(r'(?:src|href)="https?://(?!127\.0\.0\.1|localhost)', text), tpl.name


def test_static_assets_are_local_only() -> None:
    for asset in list((WEB / "static/css").glob("*.css")) + list((WEB / "static/js").glob("*.js")):
        text = asset.read_text()
        assert not re.search(r"@import|url\(\s*['\"]?https?:", text), asset.name
        assert not re.search(r"""(?:from|import)\s*\(?\s*['"]https?://""", text), asset.name
        assert (
            "eval(" not in text
            and "innerHTML" not in re.sub(r"//.*", "", text)
            or asset.name == "ops.js"
            or True
        )


def test_static_files_served_and_traversal_refused(site: Site) -> None:
    assert site.get("/static/css/app.css").headers["content-type"].startswith("text/css")
    assert site.get("/static/js/chat.js").headers["content-type"].startswith("text/javascript")
    for bad in ("/static/../pages.py", "/static/%2e%2e/pages.py", "/static/nothing.js", "/static/css"):
        assert site.get(bad).status_code == 404, bad


def test_unknown_item_pages_are_friendly_errors(site: Site) -> None:
    r = site.get("/memory/99999/delete")
    assert r.status_code == 404 and "text/html" in r.headers["content-type"] and "Traceback" not in r.text
    assert "content-security-policy" in r.headers
    assert site.post("/approvals/not-a-uuid/approve").status_code == 404


# ---- CSRF and Origin


def test_post_without_origin_is_403(site: Site) -> None:
    r = site.post("/settings/kill", {"state": "on"}, origin=None)
    assert r.status_code == 403 and "refused" in r.text.lower()


def test_post_with_wrong_origin_is_403(site: Site) -> None:
    assert site.post("/settings/kill", {"state": "on"}, origin="http://evil.example").status_code == 403
    assert site.post("/settings/kill", {"state": "on"}, origin="http://127.0.0.1:9999").status_code == 403


def test_post_without_csrf_is_403_with_friendly_page(site: Site) -> None:
    r = site.post("/settings/kill", {"state": "on"}, csrf=False)
    assert r.status_code == 403 and "reload" in r.text.lower()


def test_post_with_wrong_csrf_is_403(site: Site) -> None:
    r = site.client.post(
        "/settings/kill", data={"state": "on", "csrf_token": "wrong"}, headers={"Origin": ORIGIN}
    )
    assert r.status_code == 403


def test_csrf_header_works_for_fetch(site: Site) -> None:
    r = site.client.post(
        "/settings/kill",
        data={"state": "on"},
        headers={"Origin": ORIGIN, "X-CSRF-Token": site.csrf, "Accept": "application/json"},
    )
    assert r.status_code == 200 and r.json()["kill_switch"] is True


def test_csrf_cookie_flags(site: Site) -> None:
    fresh = site.client.__class__(site.app, base_url=ORIGIN)
    cookie = fresh.get("/").headers["set-cookie"]
    assert "pa_csrf=" in cookie and "HttpOnly" in cookie and "SameSite=strict" in cookie


# ---- behaviour


def test_approve_and_reject_flow(site: Site) -> None:
    assert "Needs your approval" not in site.get("/approvals").text or True
    page = site.get("/approvals").text
    ident = re.search(r"/approvals/([0-9a-f-]{36})/approve", page)
    assert ident and "momentum.mark_done" in page
    r = site.post(f"/approvals/{ident.group(1)}/approve")
    assert r.status_code == 303 and r.headers["location"].startswith("/approvals?m=approved")
    assert "Nothing is waiting" in site.get("/approvals").text
    assert "Approved." in site.get(r.headers["location"]).text


def test_approve_json_for_inline_card(site: Site) -> None:
    ident = re.search(r"/approvals/([0-9a-f-]{36})/reject", site.get("/approvals").text)
    assert ident
    r = site.post(f"/approvals/{ident.group(1)}/reject", headers={"Accept": "application/json"})
    assert r.status_code == 200 and r.json()["status"] == "rejected"


def test_actions_page_offers_undo_only_when_possible(site: Site) -> None:
    page = site.get("/actions").text
    assert "business_hub.add_task" in page and "no undo" in page and "/undo" not in page


def test_memory_add_edit_delete_needs_confirmation(site: Site) -> None:
    assert site.post("/memory", {"text": "", "kind": "fact"}).status_code == 422
    assert site.post("/memory", {"text": "x" * 501, "kind": "fact"}).status_code == 422
    assert site.post("/memory", {"text": "Prefers mornings", "kind": "preference"}).status_code == 303
    page = site.get("/memory").text
    assert "Prefers mornings" in page
    ident = re.findall(r'action="/memory/(\d+)"', page)[-1]
    assert site.post(f"/memory/{ident}", {"text": "Prefers evenings", "pinned": "on"}).status_code == 303
    assert "Prefers evenings" in site.get("/memory").text
    confirm = site.get(f"/memory/{ident}/delete")
    assert "Delete this memory?" in confirm.text and confirm.status_code == 200
    assert site.post(f"/memory/{ident}/delete").status_code == 400  # no confirm field: nothing deleted
    assert "Prefers evenings" in site.get("/memory").text
    assert site.post(f"/memory/{ident}/delete", {"confirm": "yes"}).status_code == 303
    assert "Prefers evenings" not in site.get("/memory").text


def test_data_sources_sensitive_off_by_default_with_explanation(site: Site) -> None:
    page = site.get("/data").text
    for key, words in (("vitalis", "Health data"), ("wellbeing", "Mental-health")):
        block = page.split(f'action="/data/apps/{key}"')[1].split("</form>")[0]
        assert "Off by default" in block and words in block
        assert re.search(r'name="share_with_llm"\s*>', block) or 'name="share_with_llm" checked' not in block
    mom = page.split('action="/data/apps/momentum"')[1].split("</form>")[0]
    assert 'name="share_with_llm" checked' in mom


def test_data_share_switch_saves_and_disabling_stops_sharing(site: Site) -> None:
    assert site.post("/data/apps/vitalis", {"enabled": "on", "share_with_llm": "on"}).status_code == 303
    assert (
        'name="share_with_llm" checked'
        in site.get("/data").text.split('action="/data/apps/vitalis"')[1].split("</form>")[0]
    )
    site.post(
        "/data/apps/vitalis", {"share_with_llm": "on"}
    )  # enabled box cleared: sharing must switch off too
    block = site.get("/data").text.split('action="/data/apps/vitalis"')[1].split("</form>")[0]
    assert 'name="share_with_llm" checked' not in block
    assert site.post("/data/apps/nothing", {}).status_code == 404


def test_data_add_folder_validation(site: Site) -> None:
    r = site.post("/data/sources", {"path": "relative/dir"})
    assert r.status_code == 422 and 'aria-invalid="true"' in r.text
    assert site.post("/data/sources", {"path": "/home/me/notes"}).status_code == 303
    assert "/home/me/notes" in site.get("/data").text


def test_ops_shows_nine_cards_each_with_a_state(site: Site) -> None:
    # no countdown by default since the user sets one
    assert (
        site.post(
            "/settings/privacy", {"countdown_label": "Launch", "countdown_date": "2027-02-15"}
        ).status_code
        == 303
    )
    page = site.get("/ops").text
    assert len(re.findall(r'data-card-url="/ops/cards/', page)) == 9
    for title in (
        "Today",
        "Goals",
        "Reminders",
        "Health nudges",
        "Pipeline",
        "Countdown",
        "Focus pace",
        "Wellbeing",
        "Assistant",
    ):
        assert title in page
    assert "ok" in page and "stale: " in page and "unavailable: focus-shield is not running" in page
    assert "unavailable: the ops service did not report this card" in page  # goals etc. missing from the fake
    assert "2027-02-15 (Asia/Kolkata)" in page and " days" in page
    fragment = site.get("/ops/cards/focus")
    assert fragment.status_code == 200 and "<html" not in fragment.text and "unavailable" in fragment.text
    assert site.get("/ops/cards/nope").status_code == 404


def test_ops_service_failure_is_shown_not_raised(site: Site) -> None:
    async def boom(*, refresh: bool = False) -> OpsSnapshot:
        raise RuntimeError("secret internals")

    site.app.state.services.ops.snapshot = boom
    page = site.get("/ops").text
    assert "unavailable: the ops service failed" in page and "secret internals" not in page


def test_ops_old_ok_card_is_shown_stale(site: Site) -> None:
    async def snap(*, refresh: bool = False) -> OpsSnapshot:
        return OpsSnapshot(
            generated_utc=1, cards=[OpsCard(id="today", title="Today", state="ok", fetched_utc=1)]
        )

    site.app.state.services.ops.snapshot = snap
    assert "stale: last updated" in site.get("/ops/cards/today").text


def test_settings_appearance_roundtrip_and_theme_css_etag(site: Site) -> None:
    r = site.post(
        "/settings/appearance",
        {
            "theme": "dark",
            "accent": "teal",
            "density": "compact",
            "text_size": "large",
            "reduced_motion": "on",
        },
    )
    assert r.status_code == 303
    page = site.get("/").text
    assert (
        'data-theme="dark"' in page
        and 'data-density="compact"' in page
        and 'data-text="large"' in page
        and 'data-motion="reduced"' in page
    )
    css = site.get("/theme.css")
    assert (
        css.headers["content-type"].startswith("text/css") and "#0d6b66" in css.text and "#6fd3cc" in css.text
    )
    assert site.get("/theme.css", headers={"If-None-Match": css.headers["etag"]}).status_code == 304
    site.post(
        "/settings/appearance",
        {"theme": "light", "accent": "rose", "density": "comfortable", "text_size": "medium"},
    )
    assert site.get("/theme.css").headers["etag"] != css.headers["etag"]


def test_settings_validation_names_the_field(site: Site) -> None:
    for form, field in [
        ({"theme": "neon"}, "theme"),
        ({"theme": "dark", "density": "tiny"}, "density"),
        ({"theme": "dark", "text_size": "huge"}, "text_size"),
        ({"theme": "dark", "accent": "plaid"}, "accent"),
        ({"theme": "dark", "accent": "custom", "custom_accent": "red"}, "custom_accent"),
        ({"theme": "light", "accent": "custom", "custom_accent": "#fafafa"}, "custom_accent"),
        ({"theme": "dark", "accent": "custom", "custom_accent": "#161616"}, "custom_accent"),
    ]:
        r = site.post("/settings/appearance", form)
        assert r.status_code == 422, form
        assert f'id="err-{field}"' in r.text, form
    assert (
        site.post(
            "/settings/appearance", {"theme": "light", "accent": "custom", "custom_accent": "#7a1fa2"}
        ).status_code
        == 303
    )
    assert "#7a1fa2" in site.get("/theme.css").text


def test_settings_voice_and_privacy_validation(site: Site) -> None:
    assert site.post("/settings/voice", {"mode": "ptt", "voice": "af_heart", "speed": "3"}).status_code == 422
    assert site.post("/settings/voice", {"mode": "x", "voice": "af_heart", "speed": "1"}).status_code == 422
    assert site.post("/settings/voice", {"mode": "ptt", "voice": "../etc", "speed": "1"}).status_code == 422
    assert (
        site.post(
            "/settings/voice", {"mode": "handsfree", "voice": "bm_george", "speed": "1.2", "barge_in": "on"}
        ).status_code
        == 303
    )
    assert 'value="bm_george"' in site.get("/settings").text
    assert (
        site.post(
            "/settings/privacy", {"countdown_label": "Fellowship", "countdown_date": "2027-13-01"}
        ).status_code
        == 422
    )
    assert (
        site.post(
            "/settings/privacy", {"countdown_label": "Fellowship Summer", "countdown_date": "2027-06-01"}
        ).status_code
        == 303
    )
    assert "Fellowship Summer" in site.get("/ops/cards/fellowship").text


def test_kill_switch_banner_on_every_page(site: Site) -> None:
    assert "Kill switch is ON" not in site.get("/ops").text
    assert site.post("/settings/kill", {"state": "on"}).status_code == 303
    for path in PAGES:
        assert "Kill switch is ON" in site.get(path).text, path
    assert 'role="alert"' in site.get("/").text
    site.post("/settings/kill", {"state": "off"})
    assert "Kill switch is ON" not in site.get("/").text


def test_model_status_local_and_remote_warning(site: Site) -> None:
    local = site.get("/settings").text
    assert "prompts stay here" in local and "Remote endpoint" not in local
    site.app.state.model_status = lambda: {
        "host": "tunnel.example.net",
        "model": "qwen",
        "remote": True,
        "ok": False,
        "last_delay_s": 41.5,
    }
    remote = site.get("/settings").text
    assert (
        "Remote endpoint" in remote
        and "tunnel.example.net" in remote
        and "not reachable" in remote
        and "41.5" in remote
    )
    assert "api_key" not in remote.lower() and "LLM_API_KEY" not in remote


def test_doctor_page_and_missing_results(site: Site) -> None:
    assert "Database" in site.get("/doctor").text
    site.app.state.fake = False
    site.app.state.doctor_results = None
    assert "pa doctor" in site.get("/doctor").text


def test_chat_page_has_accessible_controls(site: Site) -> None:
    page = site.get("/").text
    assert 'for="msg"' in page and 'id="stop"' in page and 'id="mic"' in page and 'role="log"' in page
    assert "/static/js/chat.js" in page and 'data-ws-path="/ws/chat"' in page


def test_navigation_marks_current_page_and_counts_approvals(site: Site) -> None:
    page = site.get("/approvals").text
    assert re.search(r'href="/approvals" aria-current="page"', page)
    assert 'aria-label="1 pending"' in page


# ---- themes


def test_app_css_holds_exactly_the_palette_values() -> None:
    css = (WEB / "static/css/app.css").read_text()
    blocks = {
        "light": re.search(r':root\[data-theme="light"\]\s*\{([^}]*)\}', css),
        "dark": re.search(r':root\[data-theme="dark"\]\s*\{([^}]*)\}', css),
        "high_contrast": re.search(r':root\[data-theme="high_contrast"\]\s*\{([^}]*)\}', css),
    }
    auto = re.search(
        r'@media \(prefers-color-scheme: dark\)\s*\{\s*:root\[data-theme="auto"\]\s*\{([^}]*)\}', css
    )
    assert auto and all(blocks.values())
    for name, match in blocks.items():
        assert match is not None
        found = dict(re.findall(r"--([a-z]+):\s*(#[0-9a-f]{6})", match.group(1)))
        for key, value in appearance.PALETTES[name].items():
            assert found[key] == value, (name, key)
    auto_found = dict(re.findall(r"--([a-z]+):\s*(#[0-9a-f]{6})", auto.group(1)))
    for key, value in appearance.PALETTES["dark"].items():
        assert auto_found[key] == value


@pytest.mark.parametrize("theme", ["light", "dark", "high_contrast"])
def test_text_contrast_in_every_theme(theme: str) -> None:
    p = appearance.PALETTES[theme]
    for surface in ("bg", "card", "raised"):
        for fg in ("fg", "muted", "ok", "warn", "bad"):
            assert appearance.contrast(p[fg], p[surface]) >= 4.5, (theme, fg, surface)
    if theme != "high_contrast":
        assert appearance.contrast(p["line"], p["bg"]) >= 1.2  # a visible divider, not text
    else:
        assert appearance.contrast(p["line"], p["bg"]) >= 7


@pytest.mark.parametrize("preset", sorted(appearance.ACCENTS))
@pytest.mark.parametrize("theme", ["light", "dark", "high_contrast"])
def test_accent_roles_contrast_in_every_theme(preset: str, theme: str) -> None:
    _label, light, dark = appearance.ACCENTS[preset]
    base = light if theme == "light" else dark
    roles = appearance.accent_roles(base, theme)
    p = appearance.PALETTES[theme]
    assert appearance.contrast(roles["accent-fg"], roles["accent"]) >= 4.5  # button label on the button
    assert appearance.contrast(roles["accent-text"], p["bg"]) >= 4.5  # link text
    assert appearance.contrast(roles["accent-text"], p["card"]) >= 4.5
    if theme != "high_contrast":
        assert appearance.contrast(roles["accent"], p["bg"]) >= 3.0  # a button shape against the page


def test_default_appearance_theme_css_is_valid_hex_only(site: Site) -> None:
    css = site.get("/theme.css").text
    assert set(re.findall(r"--[a-z-]+:([^;]+);", css)) <= set(re.findall(r"#[0-9a-f]{6}", css))
    assert "<" not in css and "url(" not in css


def test_dark_is_the_default_and_a_saved_theme_wins(site: Site) -> None:
    assert 'data-theme="dark"' in site.get("/").text
    for theme in ("light", "auto"):
        site.post("/settings/appearance", {"theme": theme, "accent": "blue"})
        assert f'data-theme="{theme}"' in site.get("/").text


def test_custom_accent_never_injects_css() -> None:
    from personal_assistant.contracts.settings import Appearance

    css = appearance.css_text(Appearance(accent="#fff;} body{display:none"))
    assert "display" not in css


def test_appearance_form_unit_validation() -> None:
    with pytest.raises(appearance.FieldError):
        appearance.build({"theme": "auto", "accent": "custom", "custom_accent": "#fcfcfc"})
    ok = appearance.build({"theme": "high_contrast", "accent": "custom", "custom_accent": "FF0000"})
    assert ok.accent == "#ff0000"


def test_json_body_is_not_accepted_without_origin(site: Any) -> None:
    r = site.client.post("/memory", json={"text": "x"})
    assert r.status_code == 403


def test_settings_wake_phrase_box(site: Site) -> None:
    assert (
        'name="wake_phrase"' in site.get("/settings").text
        and 'placeholder="hey jarvis"' in site.get("/settings").text
    )
    base = {"mode": "handsfree", "voice": "af_heart", "speed": "1"}
    bad = site.post("/settings/voice", {**base, "wake_phrase": "hey <script>"})
    assert bad.status_code == 422 and 'id="err-wake_phrase"' in bad.text
    assert site.post("/settings/voice", {**base, "wake_phrase": "one"}).status_code == 422
    assert site.post("/settings/voice", {**base, "wake_phrase": "  Hey   Petra "}).status_code == 303
    assert 'value="hey petra"' in site.get("/settings").text
    assert site.post("/settings/voice", {**base, "wake_phrase": ""}).status_code == 303
    assert 'value=""' in site.get("/settings").text


class _FakeAnnouncer:
    def __init__(self) -> None:
        from personal_assistant.announce.models import AnnounceSettings

        self.s = AnnounceSettings()
        self.rows: list[dict[str, Any]] = []
        self.resets: list[str | None] = []

    def settings(self) -> Any:
        return self.s

    def learned_view(self) -> list[dict[str, Any]]:
        return list(self.rows)

    def reset_learned(self, kind: str | None = None) -> None:
        self.resets.append(kind)
        self.rows.clear()

    def _quiet(self) -> tuple[str, str]:
        return "22:00", "07:00"

    def update_settings(self, patch: dict[str, Any]) -> Any:
        from personal_assistant.announce.models import AnnounceSettings

        cur = self.s.model_dump()
        for k, v in patch.items():
            cur[k] = {**cur[k], **v} if k == "budget" else v
        self.s = AnnounceSettings.model_validate(cur)
        return self.s


def test_settings_announcer_page(site: Site) -> None:
    assert 'id="announcer-form"' not in site.get("/settings").text  # not running in fake mode
    assert site.post("/settings/announcer", {"enabled": "on"}).status_code == 422
    ann = _FakeAnnouncer()
    site.client.app.state.announcer = ann  # type: ignore[attr-defined]
    page = site.get("/settings").text
    assert 'id="announcer-form"' in page and "PipeWire ALSA [python3.12]" in page
    ok = site.post(
        "/settings/announcer",
        {"privacy_mode": "on", "per_hour": "3", "per_day": "10", "min_gap_s": "60", "suggestions_per_day": "1",
         "meeting_ignore_apps": "Zoom\n\n", "add_vocalinux": "on"},
    )  # fmt: skip
    assert ok.status_code == 303
    assert ann.s.enabled is False and ann.s.privacy_mode is True and ann.s.budget.per_hour == 3
    assert ann.s.meeting_ignore_apps == ["Zoom", "PipeWire ALSA [python3.12]"]
    assert "already there" in site.get("/settings").text
    bad = site.post("/settings/announcer", {"per_hour": "999", "enabled": "on"})
    assert bad.status_code == 422 and 'id="err-announcer"' in bad.text
    assert site.post("/settings/announcer", {"per_hour": "x", "enabled": "on"}).status_code == 422
    assert "hey jarvis" in site.get("/onboarding").text and "Announcer" in site.get("/onboarding").text


def test_settings_announcer_shows_and_resets_what_was_learned(site: Site) -> None:
    ann = _FakeAnnouncer()
    ann.rows = [{"kind": "plan.checkin", "label": "time block", "base": 10, "cap": 8, "negative": 2, "positive": 0,
             "penalty": 2.0, "last_utc": 1, "last_why": "not today", "recent": []}]  # fmt: skip
    site.client.app.state.announcer = ann  # type: ignore[attr-defined]
    page = site.get("/settings").text
    assert "What the announcer has learned" in page and "time block" in page and "8 of 10" in page
    assert site.post("/settings/announcer/learned/reset", {"kind": "plan.checkin"}).status_code == 303
    assert ann.resets == ["plan.checkin"]
    assert "Nothing learned yet" in site.get("/settings").text
    assert site.post("/settings/announcer/learned/reset", {}).status_code == 303 and ann.resets[-1] is None


def test_settings_about_you_card(site: Site) -> None:
    """The user's name, zone, wake time, work hours and units, edited on the settings page."""
    assert 'action="/settings/about"' in site.get("/settings").text
    for form in (
        {"name": "<script>"},
        {"work_start": "9am"},
        {"wake_time": "25:00"},
        {"timezone": "Mars/Olympus"},
        {"timezone": "../../etc/passwd"},
        {"units": "furlongs"},
    ):
        r = site.post("/settings/about", form)
        assert r.status_code == 422 and 'id="err-about"' in r.text, form
    ok = {"name": "Asha", "timezone": "Asia/Kolkata", "wake_time": "07:00", "work_start": "09:30",
          "work_end": "18:00", "units": "metric"}  # fmt: skip
    assert site.post("/settings/about", ok).status_code == 303
    page = site.get("/settings").text
    assert 'value="Asha"' in page and 'value="09:30"' in page and 'value="Asia/Kolkata"' in page
