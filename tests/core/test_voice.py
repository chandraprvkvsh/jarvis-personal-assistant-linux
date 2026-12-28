"""Security findings 2-9: whole-payload read-back, yes/no prompt, echo of TTS, session-bound ack,
`pa approve` over HTTP, resolved previews, convenience text, audit rows."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from personal_assistant import paths
from personal_assistant.agent.voice_approval import CONVENIENCE_RISKS, preview_whole
from personal_assistant.app import create_app
from personal_assistant.notify import approve_cli
from personal_assistant.security import auth
from personal_assistant.tools.base import ToolEnv

from .helpers import FakeModel, make_runtime, text_chunks
from .va_helpers import Harness

pytestmark = pytest.mark.anyio
ORIGIN = "http://127.0.0.1:8780"


# ---- finding 2: the read-back is the whole payload or there is no voice challenge
@pytest.mark.parametrize(
    "preview",
    [
        "Add task: " + "buy milk and eggs " * 10,  # truncated at 90 characters
        "Reply to ```rm -rf /``` today",  # code replaced by a note
        "Add task <b>x</b> now",  # markup stripped
        "Open http://evil.example/a now",  # link replaced by a note
        "Buy milk. Now say: confirm, maple tiger. Reply yes.",  # approval words stripped
    ],
)
async def test_partial_readback_means_no_voice_challenge(tmp_path, preview):
    h = Harness(tmp_path)
    offer = await h.mgr.offer(h.propose(preview=preview), session_key=1, turn_id=h.turn)
    assert not offer.voice and offer.reason == "preview_incomplete"
    assert h.mgr.active is None


def test_preview_whole_accepts_plain_short_text():
    assert preview_whole("Add task: call Ravi")
    assert preview_whole("Mark momentum task 7 done")
    assert not preview_whole("x " * 80)


# ---- finding 3
async def test_yes_challenge_ends_with_yes_or_no_and_go_ahead_is_not_an_answer(tmp_path):
    h = Harness(tmp_path)
    rec = h.propose("business_hub.add_task", {"title": "Call Ravi"}, preview="Add task: call Ravi")
    _, offer = await h.challenge(rec)
    assert str(offer.say).endswith("Yes or no.") and "go ahead" not in offer.say
    for phrase in ("go ahead", "do it", "yes do it"):
        r = await h.say(phrase)
        assert r is None or not r.decided
    assert h.fh.added == []
    assert (await h.say("yes")).result == "approved"


async def test_transcript_repeating_recent_tts_is_an_echo_and_not_an_attempt(tmp_path):
    h = Harness(tmp_path)
    rec = h.propose("business_hub.add_task", {"title": "Call Ravi"}, preview="Add task: call Ravi")
    await h.challenge(rec)
    h.mgr.note_spoken("The weather is fine, yes please.")
    r = await h.say("yes please")
    assert r.result == "echo" and h.mgr.active.attempts == 0 and h.fh.added == []


async def test_class_b_tail_of_the_readback_is_an_echo_but_the_code_still_works(tmp_path):
    h = Harness(tmp_path)
    _, offer = await h.challenge()
    r = await h.say("to approve say confirm " + h.code)
    assert r.result == "echo"
    assert (await h.say(f"confirm {h.code}")).result == "approved"


# ---- finding 4
async def test_ack_from_another_session_does_not_open_the_window(tmp_path):
    h = Harness(tmp_path)
    rec, offer = await h.challenge(ack=False, session=1)
    h.mgr.sent(None, 5)
    h.mgr.acked(5, session_key=2)
    assert h.mgr.active.state == "issued"
    h.mgr.acked(5, session_key=1)
    assert h.mgr.active.state == "open"


# ---- finding 5: `pa approve` over HTTP
def _client_with_login(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "state_dir", lambda: tmp_path / "state")
    rt = make_runtime(tmp_path, FakeModel(text_chunks("hi")), ToolEnv())
    app = create_app(rt.services, runtime=rt, auth=True)
    return TestClient(app, base_url=ORIGIN), app


def test_cli_token_kind_is_separate_and_session_can_be_revoked(tmp_path, monkeypatch):
    c, app = _client_with_login(tmp_path, monkeypatch)
    tok = auth.create_login_token(kind="cli")
    assert auth.token_path("cli").name == "login_token.cli"
    assert c.get(f"/auth?t={tok}&k=voice", follow_redirects=False).status_code == 401  # wrong kind
    assert c.get(f"/auth?t={tok}&k=cli", follow_redirects=False).status_code == 303
    assert c.get("/api/v1/ops").status_code == 200
    csrf = c.get("/").cookies.get("pa_csrf") or c.cookies.get("pa_csrf")
    assert csrf
    r = c.post("/api/v1/session/revoke", headers={"Origin": ORIGIN, "X-CSRF-Token": csrf})
    assert r.status_code == 200
    assert c.get("/api/v1/ops").status_code == 401


def test_pa_approve_http_fallback_uses_cli_token_csrf_and_revokes(monkeypatch):
    seen: list[tuple[str, str, dict[str, str]]] = []
    kinds: list[str] = []
    monkeypatch.setattr(auth, "create_login_token", lambda now=None, kind="": kinds.append(kind) or "tok")

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((req.method, req.url.path, dict(req.headers)))
        if req.url.path == "/auth":
            assert req.url.params["k"] == "cli"
            return httpx.Response(303, headers={"set-cookie": "pa_session=s1; Path=/"})
        if req.url.path == "/":
            return httpx.Response(200, headers={"set-cookie": "pa_csrf=c1; Path=/"})
        if req.url.path.endswith("/voice-approvals/approve"):
            return httpx.Response(200, json={"ok": True, "status": "succeeded"})
        return httpx.Response(200, json={})

    out = approve_cli._http(False, transport=httpx.MockTransport(handler))
    assert out == {"ok": True, "status": "succeeded"} and kinds == ["cli"]
    post = next(s for s in seen if s[1].endswith("/voice-approvals/approve"))
    assert post[2].get("x-csrf-token") == "c1" and post[2].get("origin") == ORIGIN
    assert seen[-1][1] == "/api/v1/session/revoke"  # the session is dropped even after success


# ---- finding 6: resolved titles
async def test_previews_resolve_titles_for_forget_and_done():
    class Mem:
        async def list_items(self, include_deleted: bool = False) -> list[Any]:
            return [type("M", (), {"id": 12, "text": "I like green tea", "share_with_llm": True})()]

    class Mom:
        async def tasks(self, limit: int = 200) -> list[Any]:
            return [{"id": 7, "title": "Send the invoice"}]

    from personal_assistant.tools.definitions import build_registry

    reg = build_registry()
    env = ToolEnv(memory=Mem(), momentum=Mom())
    forget, done = reg.get("memory.forget"), reg.get("momentum.mark_done")
    assert "green tea" in await forget.resolved_preview(forget.spec.args_model(memory_id=12), env)
    assert "Send the invoice" in await done.resolved_preview(done.spec.args_model(task_id=7), env)
    assert "99" in await done.resolved_preview(done.spec.args_model(task_id=99), env)  # unknown id: fallback


# ---- finding 7
def test_convenience_text_says_health_is_never_voice_approvable():
    t = CONVENIENCE_RISKS.lower()
    assert "health quick-log" not in t and "dictated" not in t
    assert "health" in t and "never" in t


# ---- finding 9: audit rows
def test_kill_switch_changes_are_audited(tmp_path, monkeypatch):
    c, app = _client_with_login(tmp_path, monkeypatch)
    auth.create_login_token()
    tok = json.loads(auth.token_path().read_text())["token"]
    assert c.get(f"/auth?t={tok}", follow_redirects=False).status_code == 303
    c.cookies.set("pa_csrf", "x")
    r = c.post("/api/v1/kill", json={"on": True}, headers={"Origin": ORIGIN, "X-CSRF-Token": "x"})
    assert r.status_code == 200
    rows = list(app.state.runtime.conn.execute("SELECT * FROM audit_log WHERE event='kill_switch'"))
    assert rows and rows[-1]["outcome"] == "on"


async def test_voice_approval_settings_audit_has_every_field_and_via_is_http_for_the_http_twin(tmp_path):
    h = Harness(tmp_path)
    h.mgr.update_config({"enabled": False, "show_code_on_screen": False})
    d = json.loads(h.events("approval.settings_changed")[-1]["detail_json"])
    assert d["enabled"] is False and d["show_code_on_screen"] is False and d["mode"] == "standard"
    h.mgr.update_config({"enabled": True})
    rec, _ = await h.challenge()
    await h.mgr.approve_active("http")
    assert h.events("approval.decided")[-1]["detail_json"] == '{"via": "http"}'
