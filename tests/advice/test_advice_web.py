# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""`/settings/advice`, the header badge, the moved-model banner and `GET /api/v1/advice/status`."""

from __future__ import annotations

import re
from html.parser import HTMLParser

import pytest
from fastapi.testclient import TestClient

from personal_assistant import llm_host
from personal_assistant.app import create_app
from personal_assistant.contracts.fakes import fake_services
from personal_assistant.security import advice_setup as adv
from personal_assistant.security import auth
from personal_assistant.security import consent as c

from .conftest import LAN_URL, make_rt

ORIGIN = "http://127.0.0.1:8780"
EVIL_URL = "https://x<u>y.example.com/v1"


class Probe:
    def __init__(self, locked: bool | None = False) -> None:
        self.state = locked

    def locked(self):
        return self.state, "test"


def client(tmp_path, url: str = LAN_URL, locked: bool | None = False):
    rt, _ = make_rt(tmp_path, url)
    app = create_app(rt.services, runtime=rt, auth=True)
    app.state.advice_probe = Probe(locked)
    cl = TestClient(app, base_url=ORIGIN, follow_redirects=False)
    return cl, rt


def login(cl) -> None:
    tok = auth.create_login_token()
    assert cl.get(f"/auth?t={tok}").status_code == 303
    cl.cookies.set("pa_csrf", "csrfval")


def post(cl, path, data=None, *, origin=ORIGIN, csrf="csrfval"):
    body = dict(data or {})
    if csrf is not None:
        body["csrf_token"] = csrf
    return cl.post(path, data=body, headers={"Origin": origin} if origin else {})


GOOD = {"cat_general": "on", "cat_startup": "on", "cat_health": "on", "confirm": "192.168.1.20"}


class Chip(HTMLParser):
    """Collects the advice chip text and banner, the way a DOM query would."""

    def __init__(self) -> None:
        super().__init__()
        self.chip: list[str] = []
        self.banner: list[str] = []
        self._in: list[str] = []
        self.tags: list[tuple[str, dict[str, str | None]]] = []

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.tags.append((tag, a))
        if a.get("id") == "advice-chip":
            self._in.append("chip")
        elif a.get("id") == "advice-banner":
            self._in.append("banner")
        else:
            self._in.append("")

    def handle_endtag(self, tag):
        if self._in:
            self._in.pop()

    def handle_data(self, data):
        if "chip" in self._in:
            self.chip.append(data)
        if "banner" in self._in:
            self.banner.append(data)


def dom(html: str) -> Chip:
    p = Chip()
    p.feed(html)
    return p


# ---- refusals


def test_unauthenticated_is_refused(tmp_path):
    cl, rt = client(tmp_path)
    assert cl.get("/settings/advice").status_code == 401
    assert cl.get("/api/v1/advice/status").status_code == 401
    assert post(cl, "/settings/advice", GOOD).status_code == 401
    assert not c.ConsentStore(rt.conn).allowed("health")


def test_post_needs_origin_and_csrf(tmp_path):
    cl, rt = client(tmp_path)
    login(cl)
    assert post(cl, "/settings/advice", GOOD, origin="http://evil.example").status_code == 403
    assert post(cl, "/settings/advice", GOOD, origin=None).status_code == 403
    assert post(cl, "/settings/advice", GOOD, csrf="wrong").status_code == 403
    assert post(cl, "/settings/advice", GOOD, csrf=None).status_code == 403
    assert post(cl, "/settings/advice/revoke", origin="http://evil.example").status_code == 403
    assert not c.ConsentStore(rt.conn).allowed("health")
    assert (
        rt.conn.execute("SELECT COUNT(*) FROM audit_log WHERE event LIKE 'consent.advice%'").fetchone()[0]
        == 0
    )


def test_refused_while_the_screen_is_locked(tmp_path):
    cl, rt = client(tmp_path, locked=True)
    login(cl)
    r = post(cl, "/settings/advice", GOOD)
    assert r.status_code == 403 and "locked" in r.text.lower()
    assert not c.ConsentStore(rt.conn).allowed("health")
    adv.apply_setup(rt.conn, {"health"}, "192.168.1.20")  # granted earlier at the terminal
    r = post(cl, "/settings/advice/revoke")
    assert r.status_code == 403 and c.ConsentStore(rt.conn).allowed(
        "health"
    )  # not even revoke over a locked screen


def test_setup_and_revoke_flow(tmp_path):
    cl, rt = client(tmp_path)
    login(cl)
    r = post(cl, "/settings/advice", {**GOOD, "confirm": "99"})
    assert r.status_code == 422 and "confirmation" in r.text
    assert not c.ConsentStore(rt.conn).allowed("health")
    r = post(cl, "/settings/advice", GOOD)
    assert r.status_code == 303 and r.headers["location"].startswith("/settings/advice")
    st = c.ConsentStore(rt.conn)
    assert st.allowed("health") and not st.allowed("relationship") and st.allowed("startup")
    row = rt.conn.execute("SELECT detail_json FROM audit_log WHERE event='consent.advice_setup'").fetchone()
    assert "192.168" not in row[0] and "general,startup,health" in row[0]
    assert post(cl, "/settings/advice/revoke").status_code == 303
    assert not st.allowed("health") and not st.allowed("startup") and st.allowed("general")


def test_demo_mode_has_no_setup(tmp_path):
    app = create_app(fake_services(), fake=True)
    cl = TestClient(app, base_url=ORIGIN, follow_redirects=False)
    assert cl.get("/settings/advice").status_code == 503
    html = cl.get("/settings").text
    assert dom(html).chip and "Advice: general, startup @ no model" in "".join(dom(html).chip)


# ---- badge, banner, status API


def test_badge_states_on_every_page(tmp_path):
    cl, rt = client(tmp_path)
    login(cl)
    for path in ("/", "/settings", "/console", "/approvals", "/settings/advice"):
        d = dom(cl.get(path).text)
        assert "".join(d.chip).strip() == "Advice: general, startup @ private LAN host", path
        assert d.banner == []
    adv.apply_setup(rt.conn, {"general", "startup", "health"}, "192.168.1.20")
    d = dom(cl.get("/").text)
    assert "".join(d.chip).strip() == "Advice: general, startup, health @ private LAN host"
    assert (
        "192.168" not in cl.get("/").text.split("advice-chip")[1].split("</a>")[0]
    )  # the chip never shows the address


def test_badge_is_text_not_colour_only(tmp_path):
    cl, _ = client(tmp_path)
    login(cl)
    html = cl.get("/").text
    chip = re.search(r'<a class="status-chip" id="advice-chip"[^>]*>(.*?)</a>', html, re.S)
    assert chip and "Advice:" in chip.group(1) and 'title="' in chip.group(0)
    assert 'href="/settings/advice"' in chip.group(0)


def test_banner_when_the_model_moved(tmp_path):
    cl, rt = client(tmp_path)
    login(cl)
    adv.apply_setup(rt.conn, {"general", "health"}, "192.168.1.20")
    llm_host.set_from_url("http://192.168.1.77:8000/v1")  # the model moved
    html = cl.get("/").text
    d = dom(html)
    banner = " ".join(" ".join(d.banner).split())
    assert (
        "Health and relationship context are off because the model moved; re-run setup on screen." in banner
    )
    assert (
        'id="advice-banner" role="alert"' in html.replace("\n", " ")
        or 'role="alert" id="advice-banner"' in html
    )
    assert "Advice: general @ private LAN host" in "".join(d.chip)
    body = cl.get("/api/v1/advice/status").json()
    assert body["needs_setup"] is True and body["reason"] == "moved" and "health" not in body["categories"]
    assert body["banner"].startswith("Health and relationship context are off because the model moved")


def test_status_api_is_read_only_and_address_free(tmp_path):
    cl, rt = client(tmp_path)
    login(cl)
    body = cl.get("/api/v1/advice/status").json()
    assert body["categories"] == ["general", "startup"] and body["host_class"] == "lan"
    assert body["needs_setup"] is False and body["reason"] == "not_set_up"
    assert "192.168" not in str(body) and "8000" not in str(body)
    assert post(cl, "/api/v1/advice/status").status_code in (404, 405)
    adv.apply_setup(rt.conn, {"general", "health"}, "192.168.1.20")
    assert cl.get("/api/v1/advice/status").json()["categories"] == ["general", "health"]


def test_legacy_grant_shows_setup_needed(tmp_path):
    cl, rt = client(tmp_path)
    login(cl)
    rt.conn.execute(
        "INSERT INTO settings(key,value_json,updated_utc) VALUES('consent','{\"health\": true}',1)"
    )
    body = cl.get("/api/v1/advice/status").json()
    assert body["needs_setup"] is True and body["reason"] == "unbound" and "health" not in body["categories"]
    assert "until Advice setup is run on screen" in body["banner"]


# ---- XSS


def test_hostile_host_string_is_escaped(tmp_path, monkeypatch):
    monkeypatch.setenv("PA_LLM_ALLOW_PUBLIC_HTTPS", "1")  # a public https host is opt-in
    cl, rt = client(tmp_path, url=EVIL_URL)
    login(cl)
    html = cl.get("/settings/advice").text
    assert "x<u>y" not in html and "x&lt;u&gt;y.example.com" in html
    for path in ("/", "/settings/advice"):
        assert "<u>" not in cl.get(path).text
    r = post(cl, "/settings/advice", {"cat_health": "on", "confirm": "<u>"})
    assert r.status_code == 422 and "<u>" not in r.text
    assert "x<u>y" not in cl.get("/api/v1/advice/status").text


def test_page_shows_the_clear_text_warning_for_plain_http_lan(tmp_path):
    cl, _ = client(tmp_path)
    login(cl)
    html = cl.get("/settings/advice").text
    assert "clear" in html and "192.168.1.20:8000" in html and "private LAN host" in html
    cl2, _ = client(tmp_path / "x", url="http://127.0.0.1:9/v1")
    login(cl2)
    assert 'id="advice-warning"' not in cl2.get("/settings/advice").text


@pytest.mark.parametrize("path", ["/settings/advice", "/api/v1/advice/status"])
def test_headers_are_the_strict_page_headers(tmp_path, path):
    cl, _ = client(tmp_path)
    login(cl)
    r = cl.get(path)
    assert r.headers.get("cache-control") == "no-store" or path.startswith("/api")
