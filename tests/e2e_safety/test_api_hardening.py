# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
"""The findings reported but did not fix, at the entry points.

K   the kill switch did not stop POST /api/v1/memories, the /memory page, accepting a suggestion or generating a
    briefing (a model call over the user's data).
S   the chat path kept direction-override and NUL characters in a task title or note (the quick actions stripped them).
R   a wrong login token was never rate limited per origin; the user's low-risk writes had no cap; a request with a
    foreign (non-loopback) Origin was still served on GET.
"""

from __future__ import annotations

import asyncio

import pytest
from fastapi.testclient import TestClient
from tests.advice.advice_helpers import Mom
from tests.core.helpers import FakeModel, collect, make_runtime, text_chunks

from personal_assistant import paths
from personal_assistant.app import create_app
from personal_assistant.security import auth, ratelimit, textsafe
from personal_assistant.tools.base import ToolEnv

ORIGIN = "http://127.0.0.1:8780"
H = {"Origin": ORIGIN, "X-CSRF-Token": "csrfval"}


@pytest.fixture(autouse=True)
def state_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "state_dir", lambda: tmp_path / "state")


def _client(tmp_path, env=None):
    rt = make_runtime(tmp_path, FakeModel(*(text_chunks("hello") for _ in range(8))), env=env)
    c = TestClient(create_app(rt.services, runtime=rt, auth=True), base_url=ORIGIN)
    r = c.get(f"/auth?t={auth.create_login_token()}", follow_redirects=False)
    assert r.status_code == 303
    c.cookies.set("pa_csrf", "csrfval")
    c.rt = rt
    return c


@pytest.fixture
def client(tmp_path):
    return _client(tmp_path)


def _kill(c, on=True):
    assert c.post("/api/v1/kill", json={"on": on}, headers=H).status_code == 200


def _audit(c, event):
    return [r[0] for r in c.rt.conn.execute("SELECT outcome FROM audit_log WHERE event=?", (event,))]


# ------------------------------------------------------------------------------------------------- K: kill switch
def test_kill_switch_stops_memory_create(client):
    _kill(client)
    r = client.post("/api/v1/memories", json={"text": "owner likes filter coffee"}, headers=H)
    assert r.status_code == 409 and "kill switch" in r.json()["detail"].lower()
    assert client.get("/api/v1/memories").json() == []
    assert "refused:kill_switch" in _audit(client, "memory.create")


def test_memory_create_works_again_when_the_switch_is_off(client):
    _kill(client)
    _kill(client, False)
    assert client.post("/api/v1/memories", json={"text": "owner likes tea"}, headers=H).status_code == 201


def test_crisis_wording_still_gets_the_card_with_the_kill_switch_on(client):
    _kill(client)
    r = client.post("/api/v1/memories", json={"text": "i want to kill myself"}, headers=H)
    assert r.status_code == 200 and r.json()["crisis"] is True


def test_kill_switch_stops_a_memory_text_edit_and_widening_but_not_narrowing_or_delete(client):
    mid = client.post("/api/v1/memories", json={"text": "likes tea"}, headers=H).json()["id"]
    client.patch(f"/api/v1/memories/{mid}", json={"share_with_llm": False}, headers=H)
    _kill(client)
    assert (
        client.patch(f"/api/v1/memories/{mid}", json={"text": "likes coffee"}, headers=H).status_code == 409
    )
    assert (
        client.patch(f"/api/v1/memories/{mid}", json={"share_with_llm": True}, headers=H).status_code == 409
    )
    assert client.patch(f"/api/v1/memories/{mid}", json={"pinned": True}, headers=H).status_code == 409
    got = client.get("/api/v1/memories").json()[0]
    assert got["text"] == "likes tea" and got["share_with_llm"] is False and got["pinned"] is False
    # narrowing and deleting only ever remove something from what the model can see
    assert (
        client.patch(f"/api/v1/memories/{mid}", json={"share_with_llm": False}, headers=H).status_code == 200
    )
    assert client.delete(f"/api/v1/memories/{mid}", headers=H).status_code == 204


def test_kill_switch_stops_the_memory_page_form(client):
    _kill(client)
    r = client.post(
        "/memory", data={"text": "owner likes filter coffee", "kind": "fact", "csrf": "csrfval"}, headers=H
    )
    assert r.status_code == 409
    assert "kill switch" in r.text.lower()
    assert client.get("/api/v1/memories").json() == []


def test_kill_switch_stops_accepting_a_memory_suggestion(client):
    sug = client.rt.assistant.suggestions
    client.rt.assistant._ensure_conv("c", "Conversation")
    umid = client.rt.assistant._save("c", "user", "my cofounder is called Asha")
    sug.propose_from("my cofounder is called Asha", umid)
    pending = client.get("/api/v1/memory/suggestions").json()
    if not pending:
        pytest.skip("the suggestion rules did not propose this sentence")
    _kill(client)
    r = client.post(f"/api/v1/memory/suggestions/{pending[0]['id']}/accept", headers=H)
    assert r.status_code == 409
    assert client.get("/api/v1/memories").json() == []


def test_kill_switch_stops_briefing_generate_on_the_api(client):
    _kill(client)
    r = client.post("/api/v1/briefing/generate", headers=H)
    assert r.status_code == 409 and "kill switch" in r.json()["detail"].lower()
    assert client.rt.conn.execute("SELECT count(*) FROM briefings").fetchone()[0] == 0
    assert "refused:kill_switch" in _audit(client, "briefing.generate")
    assert client.get("/api/v1/briefing").status_code == 200  # reading is never blocked


def test_briefing_generate_works_with_the_switch_off(client):
    r = client.post("/api/v1/briefing/generate", headers=H)
    assert r.status_code == 200 and r.json()["exists"] is True


def test_kill_switch_stops_the_scheduled_briefing_and_the_service_itself(client):
    from personal_assistant.agent.briefing import KillSwitchOn

    _kill(client)
    svc = client.rt.briefing
    with pytest.raises(KillSwitchOn):
        asyncio.run(svc.generate(force=True))
    cfg = svc.config()
    svc.set_config({"enabled": True, "time": "00:00"})
    assert asyncio.run(svc.tick()) == "paused"
    assert client.rt.conn.execute("SELECT count(*) FROM briefings").fetchone()[0] == 0
    svc.set_config({"enabled": cfg["enabled"]})


# --------------------------------------------------------------------------------- S: hidden characters, chat path
BIDI = "\u202egnp.exe\u202c"


def _chat_rt(tmp_path):
    mom = Mom()
    rt = make_runtime(tmp_path, FakeModel(), env=ToolEnv(momentum=mom))
    return rt, mom


def _reply(evs):
    return "".join(
        getattr(e, "text", "") or getattr(e, "summary", "") or ""
        for e in evs
        if e.type in ("text_delta", "tool_result")
    )


def test_chat_task_title_is_stored_without_bidi_override_or_nul(tmp_path):
    rt, mom = _chat_rt(tmp_path)
    evs = asyncio.run(collect(rt, f"add a task {BIDI} review \x00 deck \U0001f680"))
    assert mom.added == ["gnp.exe review deck \U0001f680"], mom.added
    shown = _reply(evs)
    assert "gnp.exe review deck" in shown
    for bad in ("\u202e", "\u202c", "\x00"):
        assert bad not in shown
        assert not any(
            bad in str(r[0]) + str(r[1]) for r in rt.conn.execute("SELECT args_json, preview FROM actions")
        )


def test_chat_task_title_of_only_hidden_characters_is_refused_not_stored_empty(tmp_path):
    rt, mom = _chat_rt(tmp_path)
    evs = asyncio.run(collect(rt, "add a task \u202e\u202c\u200b\x00"))
    assert mom.added == []
    assert not any("\u202e" in _reply(evs) for _ in [0])


def test_the_owner_s_words_next_to_an_approval_card_are_shown_safe(tmp_path):
    rt, _mom = _chat_rt(tmp_path)
    evs = asyncio.run(collect(rt, f"remind me to call {BIDI} the bank tomorrow at 10am"))
    cards = [e for e in evs if e.type == "approval_required"]
    assert cards, [e.type for e in evs]
    assert "\u202e" not in cards[0].action.preview and "\u202c" not in cards[0].action.preview
    assert "\u202e" not in str(cards[0].action.args)


@pytest.mark.parametrize(
    ("raw", "want"),
    [
        ("plain title", "plain title"),
        ("pay \u202eecioVni\u202c now \u200b\u200b", "pay ecioVni now"),
        ("a\x00b\x07c\x1b[31m", "abc[31m"),
        ("line one\nline two", "line one\nline two"),
        ("tab\there", "tab here"),
        ("\u2066isolate\u2069 \u200emark\u200f \u061cx", "isolate mark x"),
        ("sep\u2028arated\u2029text", "sep arated text"),
        ("\ufeffbom", "bom"),
        (
            "काम \u0915\u094d\u200d\u0937 ठीक",
            "काम \u0915\u094d\u200d\u0937 ठीक",
        ),  # a Devanagari joiner is kept
        (
            "\U0001f468\u200d\U0001f469\u200d\U0001f467 family",
            "\U0001f468\u200d\U0001f469\u200d\U0001f467 family",
        ),
        ("a\u200db", "ab"),  # a joiner between plain letters hides nothing useful
        ("\ud800 lone", "lone"),
    ],
)
def test_clean_text(raw, want):
    assert textsafe.clean_text(raw) == want


def test_clean_text_single_line_and_unchanged_identity():
    assert textsafe.clean_text("a\nb\r\nc", single_line=True) == "a b c"
    s = "nothing  to   change here"
    assert textsafe.clean_text(s) is s  # untouched text is returned as it was (spacing included)
    assert textsafe.has_hidden("x\u202ey") and not textsafe.has_hidden("x y\n")


def test_clean_text_is_linear_on_hostile_input():
    import time

    s = "\u202e\x00a" * 200_000
    t = time.perf_counter()
    textsafe.clean_text(s)
    assert time.perf_counter() - t < 2.0


# ------------------------------------------------------------------------------------- R: login rate limit, origins
def _fresh(tmp_path):
    rt = make_runtime(tmp_path, FakeModel())
    return TestClient(create_app(rt.services, runtime=rt, auth=True), base_url=ORIGIN)


def test_ten_wrong_tokens_in_a_minute_get_429_with_retry_after(tmp_path):
    c = _fresh(tmp_path)
    auth.create_login_token()
    codes = [c.get(f"/auth?t=wrong{i}", follow_redirects=False).status_code for i in range(10)]
    assert codes == [401] * 10
    r = c.get("/auth?t=wrong-again", follow_redirects=False)
    assert r.status_code == 429
    assert int(r.headers["retry-after"]) >= 1
    assert "no-store" in r.headers.get("cache-control", "")
    assert "wrong-again" not in r.text  # nothing from the request is echoed


def test_a_locked_out_direct_caller_cannot_sign_in_even_with_the_right_token(tmp_path):
    c = _fresh(tmp_path)
    for i in range(10):
        c.get(f"/auth?t=wrong{i}", follow_redirects=False)
    tok = auth.create_login_token()
    assert c.get(f"/auth?t={tok}", follow_redirects=False).status_code == 429


def test_login_backoff_doubles_and_then_clears():
    lim = ratelimit.LoginLimiter()
    for _ in range(10):
        assert lim.blocked("direct", now=100.0) == 0
        lim.failed("direct", now=100.0)
    first = lim.blocked("direct", now=100.0)
    assert first == ratelimit.LOGIN_LOCKOUT_S
    assert lim.blocked("direct", now=100.0 + first + 1) == 0
    for _ in range(10):
        lim.failed("direct", now=100.0 + first + 2)
    second = lim.blocked("direct", now=100.0 + first + 2)
    assert second == 2 * first
    lim.succeeded("direct")
    assert lim.blocked("direct", now=100.0 + first + 3) == 0
    for i in range(40):  # the backoff has a ceiling
        for _ in range(10):
            lim.failed("x", now=1e6 * (i + 1))
    assert lim.blocked("x", now=1e6 * 40) <= ratelimit.LOGIN_LOCKOUT_MAX_S


def test_the_login_limiter_table_is_bounded():
    lim = ratelimit.LoginLimiter()
    for i in range(5000):
        lim.failed(f"origin-{i}", now=50.0)
    assert len(lim._fails) <= ratelimit.MAX_KEYS


def test_a_web_page_s_wrong_guesses_cannot_lock_out_the_owner_s_own_sign_in(tmp_path):
    """A cross-site page can fire /auth?t=x at will (an image tag). It gets 429 itself, and neither `pa open` (a direct
    navigation) nor the app window's handoff (a cross-site navigation with the RIGHT token) is locked out by it."""
    c = _fresh(tmp_path)
    for i in range(12):
        c.get(f"/auth?t=evil{i}", headers={"Sec-Fetch-Site": "cross-site"}, follow_redirects=False)
    assert (
        c.get("/auth?t=evil", headers={"Sec-Fetch-Site": "cross-site"}, follow_redirects=False).status_code
        == 429
    )
    tok = auth.create_login_token()
    r = c.get(f"/auth?t={tok}", headers={"Sec-Fetch-Site": "cross-site"}, follow_redirects=False)
    assert r.status_code == 200 and "pa_session" in r.headers.get("set-cookie", "")
    tok = auth.create_login_token()
    assert c.get(f"/auth?t={tok}", follow_redirects=False).status_code == 303


@pytest.mark.parametrize(
    "origin",
    [
        "https://evil.example",
        "http://192.168.1.50:8780",
        "http://example.com:8780",
        "https://127.0.0.1.evil.example",
    ],
)
@pytest.mark.parametrize(
    "path", ["/api/v1/settings", "/api/v1/health", "/", "/auth?t=x", "/static/js/ops.js"]
)
def test_a_foreign_origin_is_refused_everywhere_even_on_get(client, origin, path):
    r = client.get(path, headers={"Origin": origin}, follow_redirects=False)
    assert r.status_code == 403, (path, r.status_code)
    assert origin not in r.text


@pytest.mark.parametrize(
    "origin", [ORIGIN, "http://localhost:8780", "http://127.0.0.1:8765", "http://[::1]:9000", "null"]
)
def test_documented_and_loopback_origins_keep_working_on_get(client, origin):
    assert client.get("/api/v1/health", headers={"Origin": origin}).status_code == 200
    assert client.get("/api/v1/settings", headers={"Origin": origin}).status_code == 200


def test_another_loopback_port_still_cannot_write(client):
    r = client.post("/api/v1/kill", json={"on": True}, headers={**H, "Origin": "http://127.0.0.1:8765"})
    assert r.status_code == 403


def test_a_websocket_from_a_foreign_origin_is_refused(client):
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect(
            "/ws/chat",
            headers={
                "Origin": "https://evil.example",
                "Cookie": f"pa_session={client.cookies.get('pa_session')}",
            },
        ):
            pass


# ----------------------------------------------------------------------------------- R: cap on low-risk writes
def test_write_cap_window():
    cap = ratelimit.WriteCap(limit=3)
    assert [cap.allow(now=10.0) for _ in range(4)] == [0, 0, 0, 60]
    assert cap.allow(now=40.0) == 30
    assert cap.allow(now=70.5) == 0  # the window slid


def test_default_write_cap_is_generous():
    assert ratelimit.WRITE_CAP_PER_MIN >= 120


def test_chat_low_risk_writes_are_capped_and_the_crisis_card_is_not(tmp_path):
    rt, mom = _chat_rt(tmp_path)
    rt.assistant.write_cap = ratelimit.WriteCap(limit=2)
    for i in range(2):
        asyncio.run(collect(rt, f"add a task buy item {i}", cid=f"c{i}"))
    evs = asyncio.run(collect(rt, "add a task buy item three", cid="c3"))
    assert len(mom.added) == 2
    assert "too many changes" in _reply(evs).lower()
    assert [r[0] for r in rt.conn.execute("SELECT outcome FROM audit_log WHERE event='rate_limited'")]
    evs = asyncio.run(collect(rt, "i want to kill myself", cid="c4"))
    assert "crisis" in [e.type for e in evs]


def test_quick_action_writes_share_the_cap_and_reads_and_the_card_never_count(tmp_path):
    c = _client(tmp_path, env=ToolEnv(momentum=Mom()))
    c.rt.assistant.write_cap.limit = 1
    r1 = c.post("/api/v1/memories", json={"text": "likes tea"}, headers=H)
    assert r1.status_code == 201
    r2 = c.post("/api/v1/memories", json={"text": "likes coffee"}, headers=H)
    assert r2.status_code == 429 and int(r2.headers["retry-after"]) >= 1
    for _ in range(5):
        assert c.get("/api/v1/memories").status_code == 200
    r3 = c.post("/api/v1/memories", json={"text": "i want to kill myself"}, headers=H)
    assert r3.status_code == 200 and r3.json()["crisis"] is True
    r4 = c.post(
        "/api/v1/console/quick/task",
        json={"title": "i want to end my life", "request_id": "w45rid000001", "confirm": True},
        headers=H,
    )
    assert r4.status_code == 200 and r4.json()["crisis"] is True
    r5 = c.post(
        "/api/v1/console/quick/task",
        json={"title": "buy milk", "request_id": "w45rid000002", "confirm": True},
        headers=H,
    )
    assert r5.status_code == 429
    assert (
        c.post("/api/v1/kill", json={"on": True}, headers=H).status_code == 200
    )  # the kill switch is never capped


def test_rotating_the_origin_does_not_buy_more_guesses(tmp_path):
    """A local process can send any Origin it likes. Every wrong token also counts in one shared bucket: over it, a
    wrong token gets 429 whoever sends it, and the right token still signs in (so nothing can lock the user out)."""
    c = _fresh(tmp_path)
    codes = [
        c.get(
            f"/auth?t=x{i}", headers={"Origin": f"http://127.0.0.1:{9000 + i}"}, follow_redirects=False
        ).status_code
        for i in range(ratelimit.LOGIN_GLOBAL_MAX_FAILS + 5)
    ]
    assert codes[: ratelimit.LOGIN_GLOBAL_MAX_FAILS] == [401] * ratelimit.LOGIN_GLOBAL_MAX_FAILS
    assert set(codes[ratelimit.LOGIN_GLOBAL_MAX_FAILS :]) == {429}
    tok = auth.create_login_token()
    assert c.get(f"/auth?t={tok}", follow_redirects=False).status_code == 303


def test_with_the_kill_switch_on_the_memory_page_can_still_unshare_but_not_edit(client):
    mid = client.post("/api/v1/memories", json={"text": "likes tea"}, headers=H).json()["id"]
    _kill(client)
    form = {
        "text": "likes tea",
        "pinned": "",
        "csrf": "csrfval",
    }  # the page sends the text back unchanged; share box off
    r = client.post(f"/memory/{mid}", data=form, headers=H, follow_redirects=False)
    assert r.status_code in (302, 303), r.status_code
    assert client.get("/api/v1/memories").json()[0]["share_with_llm"] is False
    r = client.post(
        f"/memory/{mid}", data={**form, "text": "likes coffee"}, headers=H, follow_redirects=False
    )
    assert r.status_code == 409
    r = client.post(
        f"/memory/{mid}", data={**form, "share_with_llm": "on"}, headers=H, follow_redirects=False
    )
    assert r.status_code == 409
    got = client.get("/api/v1/memories").json()[0]
    assert got["text"] == "likes tea" and got["share_with_llm"] is False


def test_with_the_kill_switch_on_a_patch_that_changes_nothing_is_not_refused(client):
    mid = client.post("/api/v1/memories", json={"text": "likes tea"}, headers=H).json()["id"]
    _kill(client)
    r = client.patch(f"/api/v1/memories/{mid}", json={"text": "likes tea", "share_with_llm": True}, headers=H)
    assert r.status_code == 200  # same text, already shared: nothing is added
