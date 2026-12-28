import json
import os
import time

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from personal_assistant import paths
from personal_assistant.app import create_app
from personal_assistant.contracts.fakes import fake_services
from personal_assistant.security import auth
from personal_assistant.tools.base import ToolEnv

from .helpers import FakeModel, call_chunks, make_runtime, text_chunks

ORIGIN = "http://127.0.0.1:8780"


@pytest.fixture(autouse=True)
def state_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "state_dir", lambda: tmp_path / "state")


def real_client(tmp_path, model=None, env=None):
    rt = make_runtime(tmp_path, model or FakeModel(text_chunks("hello")), env)
    app = create_app(rt.services, runtime=rt, auth=True)
    return TestClient(app, base_url=ORIGIN), rt


def login(c):
    tok = auth.create_login_token()
    r = c.get(f"/auth?t={tok}", follow_redirects=False)
    assert r.status_code == 303 and "pa_session" in r.headers["set-cookie"]
    assert (
        "httponly" in r.headers["set-cookie"].lower() and "samesite=strict" in r.headers["set-cookie"].lower()
    )
    c.cookies.set("pa_csrf", "csrfval")
    return tok


def test_unauthenticated_is_refused_but_health_open(tmp_path):
    c, _ = real_client(tmp_path)
    assert c.get("/api/v1/ops").status_code == 401
    assert c.get("/").status_code == 401
    assert c.get("/api/v1/health").status_code == 200


def test_one_time_token(tmp_path):
    c, _ = real_client(tmp_path)
    tok = auth.create_login_token()
    assert os.stat(auth.token_path()).st_mode & 0o077 == 0
    assert c.get("/auth?t=wrong", follow_redirects=False).status_code == 401
    # a wrong guess (cross-site img tag) must NOT burn the pending token
    assert c.get(f"/auth?t={tok}", follow_redirects=False).status_code == 303
    assert c.get(f"/auth?t={tok}", follow_redirects=False).status_code == 401  # reuse refused


def test_expired_token(tmp_path):
    c, _ = real_client(tmp_path)
    tok = auth.create_login_token(now=time.time() - 120)
    assert c.get(f"/auth?t={tok}", follow_redirects=False).status_code == 401


def test_csrf_and_origin_on_unsafe_requests(tmp_path):
    c, _ = real_client(tmp_path)
    login(c)
    assert c.get("/api/v1/ops").status_code == 200
    body = {"on": True}
    assert c.post("/api/v1/kill", json=body).status_code == 403  # no origin
    assert (
        c.post(
            "/api/v1/kill", json=body, headers={"Origin": "http://evil.example", "Host": "127.0.0.1:8780"}
        ).status_code
        == 403
    )
    assert (
        c.post("/api/v1/kill", json=body, headers={"Origin": ORIGIN, "Host": "127.0.0.1:8780"}).status_code
        == 403
    )  # no csrf header
    assert (
        c.post("/api/v1/kill", json=body, headers={"Origin": ORIGIN, "X-CSRF-Token": "nope"}).status_code
        == 403
    )
    ok = c.post("/api/v1/kill", json=body, headers={"Origin": ORIGIN, "X-CSRF-Token": "csrfval"})
    assert ok.status_code == 200 and ok.json() == {"kill_switch": True}


def test_host_header_checked(tmp_path):
    c, _ = real_client(tmp_path)
    r = c.get("/api/v1/health", headers={"Host": "evil.example"})
    assert r.status_code == 400


def WH(c):
    return {"Origin": ORIGIN, "Host": "127.0.0.1:8780", "Cookie": f"pa_session={c.cookies.get('pa_session')}"}


def H():
    return {"Origin": ORIGIN, "X-CSRF-Token": "csrfval"}


def test_memory_and_settings_api(tmp_path):
    c, _ = real_client(tmp_path)
    login(c)
    r = c.post("/api/v1/memories", json={"text": "I like tea"}, headers=H())
    assert r.status_code == 201
    mid = r.json()["id"]
    assert c.patch(f"/api/v1/memories/{mid}", json={"pinned": True}, headers=H()).json()["pinned"] is True
    assert len(c.get("/api/v1/memories").json()) == 1
    assert c.delete(f"/api/v1/memories/{mid}", headers=H()).status_code == 204
    assert c.get("/api/v1/memories").json() == []
    s = c.get("/api/v1/settings").json()
    assert s["sources"]["vitalis"]["share_with_llm"] is False and s["countdowns"] == []  # neutral default


def test_ws_chat_rules_and_stream(tmp_path):
    c, _ = real_client(tmp_path)
    with pytest.raises(WebSocketDisconnect):  # no session
        with c.websocket_connect("/ws/chat", headers={"Origin": ORIGIN, "Host": "127.0.0.1:8780"}):
            pass
    login(c)
    with pytest.raises(WebSocketDisconnect):  # wrong origin
        with c.websocket_connect(
            "/ws/chat", headers={"Origin": "http://evil.example", "Host": "127.0.0.1:8780"}
        ):
            pass
    with c.websocket_connect("/ws/chat", headers=WH(c)) as ws:
        ws.send_text(
            json.dumps({"type": "user_message", "conversation_id": "c1", "text": "hi", "client_msg_id": "m1"})
        )
        seen = []
        while True:
            ev = ws.receive_json()
            seen.append(ev["type"])
            if ev["type"] == "turn_done":
                break
        assert seen[0] == "turn_started" and "text_delta" in seen
        ws.send_text("x" * 9000)
        assert ws.receive_json()["code"] == "too_long"  # said before the close
        with pytest.raises(WebSocketDisconnect):
            ws.receive_json()


def test_ws_rejects_bad_conversation_id(tmp_path):
    c, _ = real_client(tmp_path)
    login(c)
    with c.websocket_connect("/ws/chat", headers=WH(c)) as ws:
        ws.send_text(
            json.dumps(
                {"type": "user_message", "conversation_id": "../x", "text": "hi", "client_msg_id": "m"}
            )
        )
        assert ws.receive_json()["type"] == "error"


def test_approval_flow_over_api(tmp_path):
    class V:
        ran = False

        async def quick_log(self, k, f):
            V.ran = True
            return {}

    m = FakeModel(
        call_chunks("vitalis__quick_log", ['{"kind":"mood","fields":{"mood":"ok"}}']), text_chunks("queued")
    )
    c, rt = real_client(tmp_path, m, ToolEnv(vitalis=V()))
    login(c)
    with c.websocket_connect("/ws/chat", headers=WH(c)) as ws:
        ws.send_text(
            json.dumps(
                {"type": "user_message", "conversation_id": "c1", "text": "log my mood", "client_msg_id": "m"}
            )
        )
        types = []
        while (ev := ws.receive_json())["type"] != "turn_done":
            types.append(ev["type"])
    assert "approval_required" in types and not V.ran
    pend = c.get("/api/v1/approvals").json()
    assert len(pend) == 1
    r = c.post(f"/api/v1/approvals/{pend[0]['id']}/approve", headers=H())
    assert r.status_code == 200 and r.json()["status"] == "succeeded" and V.ran
    assert c.post(f"/api/v1/approvals/{pend[0]['id']}/approve", headers=H()).status_code == 409


def test_fake_mode_has_no_auth():
    c = TestClient(create_app(fake_services(), fake=True), base_url=ORIGIN)
    assert c.get("/api/v1/ops").status_code == 200


def test_bind_refuses_non_loopback():
    from personal_assistant.app import BindError, check_bind

    for h in ("0.0.0.0", "::", "192.168.1.5"):
        with pytest.raises(BindError):
            check_bind(h)


def test_login_lockout_after_repeated_failures(tmp_path):
    s = auth.SessionStore()
    tok = auth.create_login_token()
    t0 = time.time()
    for _ in range(auth.MAX_LOGIN_FAILURES):
        assert s.consume_login_token("nope", now=t0) is None
    assert s.consume_login_token(tok, now=t0 + 1) is None  # locked out, even with the right token
    assert s.consume_login_token(tok, now=t0 + auth.LOCKOUT_S + 1) is not None


def test_cross_site_bad_tokens_never_lock_out_the_user(tmp_path):
    s = auth.SessionStore()
    tok = auth.create_login_token()
    t0 = time.time()
    for _ in range(auth.MAX_LOGIN_FAILURES * 3):
        assert s.consume_login_token("nope", now=t0, cross_site=True) is None
    assert s.consume_login_token(tok, now=t0 + 1) is not None  # `pa open` still works


def test_auth_route_does_not_count_cross_site_failures(tmp_path):
    c, _ = real_client(tmp_path)
    tok = auth.create_login_token()
    for site in ("cross-site", "same-site", "same-origin"):
        for _ in range(auth.MAX_LOGIN_FAILURES + 1):
            r = c.get("/auth?t=wrong", headers={"Sec-Fetch-Site": site}, follow_redirects=False)
            assert r.status_code in (
                401,
                429,
            )  # the page itself is rate limited; the user is not (below)
    r = c.get(f"/auth?t={tok}", headers={"Sec-Fetch-Site": "none"}, follow_redirects=False)
    assert r.status_code == 303


def test_search_is_501_in_fake_mode_and_ui_layout_round_trips():
    from fastapi.testclient import TestClient

    from personal_assistant.app import create_app

    with TestClient(create_app(fake=True), base_url="http://127.0.0.1:8780") as c:
        r = c.get("/api/v1/search", params={"q": "x"})
        assert r.status_code == 501 and "fake mode" in r.json()["detail"]
        s = c.get("/api/v1/settings").json()
        assert s["ui_layout"] == {}


def test_expired_sessions_are_pruned_on_login():
    s = auth.SessionStore()
    s._sessions.update({"old1": 1.0, "old2": 2.0})
    auth.create_login_token()
    tok = json.loads(auth.token_path().read_text())["token"]
    assert s.consume_login_token(tok)
    assert len(s._sessions) == 1


def test_websocket_is_closed_when_its_session_expires(tmp_path, monkeypatch):
    monkeypatch.setattr(auth, "WS_RECHECK_S", 0.1)
    c, _ = real_client(tmp_path)
    login(c)
    sid = c.cookies.get("pa_session")
    with c.websocket_connect("/ws/chat", headers=WH(c)) as ws:
        c.app.state.sessions._sessions[sid] = time.time() + 0.3
        with pytest.raises(WebSocketDisconnect) as e:
            ws.receive_text()
        assert e.value.code == 1008


def test_signed_out_page_in_a_browser_says_what_to_do_without_a_terminal(tmp_path):
    """after the assistant restarted under the open app window, every page but /console showed the bare text
    "Login required. Run `pa open` to sign in." A menu-entry user has no terminal (and no `pa` on PATH)."""
    c, _ = real_client(tmp_path)
    r = c.get(
        "/chat?x=<script>alert(1)</script>", headers={"accept": "text/html,application/xhtml+xml,*/*;q=0.8"}
    )
    assert r.status_code == 401 and r.headers["content-type"].startswith("text/html")
    assert (
        r.headers["cache-control"] == "no-store"
        and "default-src 'none'" in r.headers["content-security-policy"]
    )
    assert "Login required" in r.text and "app menu" in r.text and "pa app" in r.text
    assert "<script" not in r.text and "alert" not in r.text  # nothing from the request is echoed
    # scripts, curl and the API keep the short answers
    plain = c.get("/chat", headers={"accept": "*/*"})
    assert plain.status_code == 401 and plain.headers["content-type"].startswith("text/plain")
    assert plain.text == "Login required. Run `pa open` to sign in."
    api = c.get("/api/v1/ops", headers={"accept": "text/html"})
    assert api.status_code == 401 and api.json() == {"error": "unauthorised"}
