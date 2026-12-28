"""app QA D1: the Jarvis window never signed in.

`pa app` (and `pa console window`) hand the one-time login link to Chrome through a local file:// page. The browser
counts the navigation that follows as cross-site, and a redirect that is part of a cross-site navigation does not carry
a SameSite=Strict cookie: /auth answered 303, the cookie was stored, and /console then said "Login required" (seen in a
real Chrome app window on a virtual display; a reload did not help). The sign-in answer for such a request is now a
small page of our own origin that moves on by itself: that second navigation is same-site, so the cookie is sent.
"""

import pytest
from fastapi.testclient import TestClient
from tests.core.helpers import FakeModel, make_runtime, text_chunks

from personal_assistant import paths
from personal_assistant.app import create_app
from personal_assistant.security import auth

ORIGIN = "http://127.0.0.1:8780"


@pytest.fixture(autouse=True)
def state_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "state_dir", lambda: tmp_path / "state")


def client(tmp_path):
    rt = make_runtime(tmp_path, FakeModel(text_chunks("hello")), None)
    return TestClient(create_app(rt.services, runtime=rt, auth=True), base_url=ORIGIN)


@pytest.mark.parametrize("site", ["cross-site", "same-site", "same-origin"])
def test_sign_in_from_the_handoff_page_answers_a_page_not_a_redirect(tmp_path, site):
    c = client(tmp_path)
    tok = auth.create_login_token()
    r = c.get(f"/auth?t={tok}&next=/console", headers={"Sec-Fetch-Site": site}, follow_redirects=False)
    assert r.status_code == 200, "a redirect inside a cross-site navigation loses the SameSite=Strict cookie"
    assert r.headers["content-type"].startswith("text/html")
    assert '<meta http-equiv="refresh" content="0;url=/console">' in r.text
    assert 'href="/console"' in r.text  # a link too, for a browser with refresh turned off
    cookie = r.headers["set-cookie"].lower()
    assert "pa_session" in cookie and "httponly" in cookie and "samesite=strict" in cookie  # never weakened
    assert r.headers.get("cache-control") == "no-store"
    assert tok not in r.text
    assert c.get("/console", follow_redirects=False).status_code == 200  # the session is real


def test_hop_page_lands_only_on_allowed_paths(tmp_path):
    c = client(tmp_path)
    tok = auth.create_login_token()
    r = c.get(
        "/auth",
        params={"t": tok, "next": '//evil.example/"><script>'},
        headers={"Sec-Fetch-Site": "cross-site"},
    )
    assert r.status_code == 200 and 'content="0;url=/"' in r.text
    assert "evil" not in r.text and "<script" not in r.text


def test_a_wrong_token_from_another_site_is_still_refused(tmp_path):
    c = client(tmp_path)
    auth.create_login_token()
    r = c.get("/auth?t=wrong", headers={"Sec-Fetch-Site": "cross-site"}, follow_redirects=False)
    assert r.status_code == 401 and "set-cookie" not in r.headers


@pytest.mark.parametrize("headers", [{}, {"Sec-Fetch-Site": "none"}])
def test_pa_open_still_redirects(tmp_path, headers):
    c = client(tmp_path)
    tok = auth.create_login_token()
    r = c.get(f"/auth?t={tok}&next=/console", headers=headers, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/console"
