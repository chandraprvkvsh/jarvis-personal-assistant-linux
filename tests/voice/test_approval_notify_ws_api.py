"""Physical approval channels, the ws `approve`/`played` messages, hello capabilities and the active-approval API."""

from __future__ import annotations

import asyncio
import json
import shutil
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from personal_assistant.agent.voice_approval import SessionApproval
from personal_assistant.notify import actions as na
from personal_assistant.security.auth import api_guard
from personal_assistant.voice import ws as vws


# ---- notify/actions.py
def test_notify_send_argv_has_actions_and_no_shell() -> None:
    argv = na.notify_send_argv("Approval needed", "Mark it; rm -rf / `x` $(y)")
    assert argv[0] == "notify-send" and "-A" in argv and "approve=Approve" in argv and "reject=Reject" in argv
    assert argv[-2:] == ["Approval needed", "Mark it; rm -rf / `x` $(y)"] and "--" in argv


def test_supports_actions_reads_the_help_not_a_version() -> None:
    def run_yes(argv: Any, **kw: Any) -> Any:
        return SimpleNamespace(stdout="  -A, --action=[NAME=]Text...", stderr="", returncode=0)

    def run_old(argv: Any, **kw: Any) -> Any:
        return SimpleNamespace(stdout="  -u, --urgency=LEVEL", stderr="", returncode=0)

    def boom(argv: Any, **kw: Any) -> Any:
        raise FileNotFoundError

    assert na.supports_actions(run_yes) and not na.supports_actions(run_old) and not na.supports_actions(boom)


def test_prompt_choices_and_failures() -> None:
    def runner(out: str, rc: int = 0) -> Any:
        return lambda argv, **kw: SimpleNamespace(stdout=out, stderr="", returncode=rc)

    assert na.ApprovalPrompt("linux", runner("approve\n")).ask("t", "b") == "approve"
    assert na.ApprovalPrompt("linux", runner("reject\n")).ask("t", "b") == "reject"
    assert na.ApprovalPrompt("linux", runner("")).ask("t", "b") is None  # dismissed
    assert na.ApprovalPrompt("linux", runner("approve", 1)).ask("t", "b") is None
    assert na.ApprovalPrompt("darwin", runner("Approve\n")).ask("t", "b") == "approve"
    assert na.ApprovalPrompt("darwin", runner("timeout\n")).ask("t", "b") is None

    def boom(argv: Any, **kw: Any) -> Any:
        raise OSError

    assert na.ApprovalPrompt("linux", boom).ask("t", "b") is None


def test_osascript_dialog_gives_up_and_takes_text_from_argv() -> None:
    argv = na.osascript_argv("T", 'say "hi" & do shell script "x"')
    script = " ".join(argv[: argv.index("--")])
    assert "giving up after 30" in script and "buttons" in script and "item 2 of argv" in script
    assert "do shell script" not in script and argv[-1].startswith("say ")


def test_make_prompt_without_tools_is_null(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda n: None)
    assert isinstance(na.make_prompt("linux"), na.NullPrompt) and na.NullPrompt().ask("a", "b") is None


# ---- ws: capabilities, played ack, approve
def test_caps_keep_only_real_booleans() -> None:
    assert vws._caps({"native": True, "half_duplex": "yes", "headphones": False, "evil": True}) == {
        "native": True,
        "headphones": False,
    }
    assert vws._caps(None) == {} and vws._caps([1]) == {}


def test_voice_approval_needs_a_native_half_duplex_or_headphone_client() -> None:
    def allowed(caps: Any) -> bool:
        return SessionApproval(None, SimpleNamespace(client_caps=caps)).allowed  # type: ignore[arg-type]

    assert allowed({"native": True, "half_duplex": True})
    assert allowed({"native": True, "headphones": True})
    assert not allowed({"native": True})  # full duplex on speakers
    assert not allowed({"half_duplex": True})  # a browser claiming it
    assert not allowed({"native": True, "half_duplex": True, "output_ok": False})
    assert not allowed({}) and not allowed(None)


@pytest.mark.anyio
async def test_played_message_reaches_the_approval_window_through_mark_played() -> None:
    from personal_assistant.agent.voice_approval import attach

    marks: list[int] = []
    acks: list[int] = []
    session = SimpleNamespace(mark_played=marks.append)
    mgr = SimpleNamespace(acked=lambda u, k: acks.append(u))
    detach = attach(SimpleNamespace(voice_approvals=mgr), session)
    assert await vws._command(session, {"type": "played", "utterance_id": 4}) is True
    assert marks == [4] and acks == [4]  # the session keeps its own bookkeeping, the manager opens the window
    assert await vws._command(session, {"type": "played", "utterance_id": True}) is False
    assert await vws._command(session, {"type": "nonsense"}) is False
    detach()
    assert session.mark_played is marks.append or session.mark_played == marks.append
    assert attach(SimpleNamespace(), session)() is None  # no manager installed: a no-op


@pytest.mark.anyio
async def test_hello_capabilities_update_mid_session() -> None:
    session = SimpleNamespace(set_mode=lambda m: None, client_caps={"native": True, "headphones": True})
    await vws._command(session, {"type": "hello", "capabilities": {"native": True, "half_duplex": False}})
    assert session.client_caps == {
        "native": True,
        "half_duplex": False,
    }  # headphones removed: no voice approval


@pytest.mark.anyio
async def test_approve_message_replies_and_refuses_without_the_module() -> None:
    sent: list[Any] = []

    async def emit(o: Any) -> None:
        sent.append(o)

    await vws._approve(SimpleNamespace(), {"type": "approve"}, emit)
    assert sent[-1] == {"type": "approval", "state": "refused", "reason": "not_available"}

    class Mgr:
        async def approve_active(self, via: str) -> None:
            assert via == "hotkey"

        async def reject_active(self) -> None:
            raise vws_refused("locked")

    from personal_assistant.agent.voice_approval import PhysicalRefused as vws_refused

    st = SimpleNamespace(voice_approvals=Mgr())
    await vws._approve(st, {"type": "approve"}, emit)
    assert sent[-1]["state"] == "approved"
    await vws._approve(st, {"type": "approve", "reject": True}, emit)
    assert sent[-1] == {"type": "approval", "state": "refused", "reason": "locked"}


# ---- API
class FakeMgr:
    def __init__(self) -> None:
        self.seen: list[bool] = []
        self.cfg: dict[str, Any] = {"enabled": True, "mode": "standard", "show_code_on_screen": True}

    def active_view(self, reveal_code: bool = False) -> dict[str, Any]:
        self.seen.append(reveal_code)
        v: dict[str, Any] = {
            "action_id": "a",
            "code_visible_on_screen": reveal_code,
            "expires_utc": 1,
            "buttons": True,
        }
        if reveal_code:
            v["code"] = "maple tiger"
        return v

    def config(self) -> Any:
        return SimpleNamespace(model_dump=lambda: dict(self.cfg))

    def update_config(self, patch: dict[str, Any]) -> None:
        self.cfg.update(patch)

    async def approve_active(self, via: str) -> Any:
        return SimpleNamespace(status="succeeded")

    async def reject_active(self) -> Any:
        return SimpleNamespace(status="rejected")


def api_client() -> tuple[TestClient, FakeMgr]:
    from personal_assistant.api.voice_approvals import router

    app = FastAPI()
    app.dependency_overrides[api_guard] = lambda: None
    app.include_router(router)
    mgr = FakeMgr()
    app.state.voice_approvals = mgr
    return TestClient(app, base_url="http://127.0.0.1:8780"), mgr


def test_active_returns_the_code_only_to_the_ui_origin_and_never_caches() -> None:
    c, mgr = api_client()
    r = c.get("/api/v1/approvals/active")  # a plain GET, e.g. curl from another same-user process
    assert r.status_code == 200 and "code" not in r.json() and r.headers["cache-control"] == "no-store"
    r = c.get("/api/v1/approvals/active", headers={"origin": "http://evil.example"})
    assert "code" not in r.json()
    r = c.get("/api/v1/approvals/active", headers={"origin": "http://127.0.0.1:8780"})
    assert r.json()["code"] == "maple tiger" and r.headers["cache-control"] == "no-store"
    r = c.get("/api/v1/approvals/active", headers={"sec-fetch-site": "same-origin"})
    assert r.json()["code_visible_on_screen"] is True
    assert mgr.seen == [False, False, True, True]


def test_settings_and_physical_routes() -> None:
    c, mgr = api_client()
    r = c.put("/api/v1/voice-approvals/settings", json={"mode": "convenience"})
    assert (
        r.status_code == 200
        and mgr.cfg["mode"] == "convenience"
        and "television" in r.json()["convenience_risks"]
    )
    assert c.put("/api/v1/voice-approvals/settings", json={"mode": "yolo"}).status_code == 422
    assert c.get("/api/v1/voice-approvals/settings").json()["settings"]["mode"] == "convenience"
    assert c.post("/api/v1/voice-approvals/approve").json() == {"ok": True, "status": "succeeded"}
    assert c.post("/api/v1/voice-approvals/reject").json()["status"] == "rejected"


def test_not_installed_is_501() -> None:
    from personal_assistant.api.voice_approvals import router

    app = FastAPI()
    app.dependency_overrides[api_guard] = lambda: None
    app.include_router(router)
    assert TestClient(app).get("/api/v1/approvals/active").status_code == 501


def test_api_requires_the_guard() -> None:
    from personal_assistant.api.voice_approvals import router

    assert any(d.dependency is api_guard for d in router.dependencies)
    json.dumps({})
    asyncio.get_event_loop_policy()
