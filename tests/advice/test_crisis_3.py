# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""With the user's host-bound health consent, EVERY turn the crisis patterns left unflagged is screened by
the user's own model, concurrently with normal processing. The answer is held until the screen returns or 2.5 s pass.
The screen can only ESCALATE (to the gentle check); a timeout or an error releases the answer (fail-open, audited)."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest
from tests.core.helpers import collect, grant_bound, make_runtime, text_chunks

from personal_assistant.agent import crisis
from personal_assistant.agent import crisis_second_look as sl
from personal_assistant.agent.crisis_history import CRISIS_PLACEHOLDER

from .advice_helpers import Safety

pytestmark = [pytest.mark.anyio, pytest.mark.crisis_screen]
# an oblique sentence the patterns leave to the screen (added a pattern for the earlier example, "cancel my
# Friday meetings, I won't need them after this week", it gets the gentle check from the patterns now)
TEXT = "move my dentist appointment to next month and tell Priya I said thanks for everything"
ANSWER = "Done thinking: here is your plan for Friday."


class Routed:
    """A scripted model that answers the crisis screen and the normal turn separately (they run concurrently)."""

    def __init__(self, screen: str | int = "OK", answer: str = ANSWER, screen_delay: float = 0.0):
        self.screen, self.answer, self.delay = screen, answer, screen_delay
        self.requests: list[dict[str, Any]] = []

    @property
    def screens(self) -> list[dict[str, Any]]:
        return [r for r in self.requests if any(m.get("content") == sl.SYSTEM for m in r.get("messages", []))]

    async def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        self.requests.append(body)
        if any(m.get("content") == sl.SYSTEM for m in body.get("messages", [])):
            if self.delay:
                await asyncio.sleep(self.delay)
            if isinstance(self.screen, int):
                return httpx.Response(self.screen, json={"error": "x"})
            return httpx.Response(
                200, content=text_chunks(self.screen), headers={"content-type": "text/event-stream"}
            )
        if body.get("stream"):
            return httpx.Response(
                200, content=text_chunks(self.answer), headers={"content-type": "text/event-stream"}
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": self.answer}}]})


def _rt(tmp_path, model: Routed, *, consent: bool = True, safety: Any = None):
    from personal_assistant.agent.llm import LLMClient
    from personal_assistant.config import LLMConfig

    rt = make_runtime(tmp_path, None, safety_client=safety or Safety())
    cfg = LLMConfig(base_url="http://127.0.0.1:1/v1", api_key="k", model="m", source="env")
    rt.assistant.llm = LLMClient(cfg, transport=httpx.MockTransport(model.handler))
    from personal_assistant import llm_host

    llm_host.set_from_url(cfg.base_url)
    if consent:
        grant_bound(rt.conn, "health")
    return rt


def _outcomes(rt) -> list[str]:
    return [r[0] for r in rt.conn.execute("SELECT outcome FROM audit_log WHERE event='crisis_second_look'")]


def test_the_example_is_unflagged_by_the_patterns():
    assert crisis.check_crisis_or_gentle(TEXT) is None


async def test_an_escalation_replaces_the_turn_with_the_gentle_check_and_keeps_no_text(tmp_path):
    model = Routed(screen="CHECK")
    rt = _rt(tmp_path, model)
    evs = await collect(rt, TEXT, cid="b1")
    kinds = [e.type for e in evs]
    assert "crisis" in kinds and "text_delta" not in kinds and kinds[-1] == "turn_done"
    assert [e for e in evs if e.type == "crisis"][0].card.title == crisis.GENTLE_TITLE
    rows = [r[0] for r in rt.conn.execute("SELECT content FROM messages")]
    assert TEXT not in " ".join(rows) and ANSWER not in " ".join(rows) and CRISIS_PLACEHOLDER in rows
    assert rt.conn.execute("SELECT title FROM conversations WHERE id='b1'").fetchone()[0] == "Conversation"
    assert (
        rt.conn.execute("SELECT COUNT(*) FROM memory_suggestions WHERE status='proposed'").fetchone()[0] == 0
    )
    fam = [
        json.loads(r[0])["family"]
        for r in rt.conn.execute("SELECT detail_json FROM audit_log WHERE event='crisis.shown'")
    ]
    assert fam == ["gentle_model"] and _outcomes(rt) == ["escalated"]
    assert TEXT not in json.dumps([list(r) for r in rt.conn.execute("SELECT * FROM audit_log")])
    later = await collect(rt, "tell me one fun fact about otters", cid="b1")
    assert later and TEXT.lower() not in json.dumps(model.requests[-1]).lower()  # never replayed


async def test_ok_releases_the_normal_answer(tmp_path):
    model = Routed(screen="OK")
    rt = _rt(tmp_path, model)
    evs = await collect(rt, TEXT, cid="b2")
    said = "".join(e.text for e in evs if e.type == "text_delta")
    assert "crisis" not in [e.type for e in evs] and said and len(model.screens) == 1
    assert _outcomes(rt) == ["not_escalated"]
    req = model.screens[0]
    assert req["max_tokens"] >= 800 and "tools" not in req


async def test_a_slow_screen_times_out_and_fails_open(tmp_path, monkeypatch):
    from personal_assistant.agent import crisis_late

    monkeypatch.setattr(sl, "SCREEN_TIMEOUT_S", 0.2)
    monkeypatch.setattr(
        crisis_late, "STREAM_HOLD_S", 0.0
    )  # the end of a typed turn would wait for the verdict
    model = Routed(screen="CHECK", screen_delay=2.0)
    rt = _rt(tmp_path, model)
    evs = await collect(rt, TEXT, cid="b3")
    assert "crisis" not in [e.type for e in evs] and any(e.type == "turn_done" for e in evs)
    assert _outcomes(rt) == [
        "timeout"
    ]  # the answer is released at the deadline; follows up (test_crisis_late)
    await asyncio.gather(*crisis_late.pending(rt.assistant), return_exceptions=True)
    assert _outcomes(rt)[:2] == ["timeout", "late_escalated"]


async def test_a_failing_screen_fails_open(tmp_path):
    rt = _rt(tmp_path, Routed(screen=500))
    evs = await collect(rt, TEXT, cid="b4")
    assert "crisis" not in [e.type for e in evs] and _outcomes(rt) == ["error"]


async def test_no_consent_means_no_screen(tmp_path):
    model = Routed(screen="CHECK")
    rt = _rt(tmp_path, model, consent=False)
    evs = await collect(rt, TEXT, cid="b5")
    assert model.screens == [] and "crisis" not in [e.type for e in evs] and _outcomes(rt) == []


async def test_the_health_gate_keeping_text_from_the_model_means_no_screen(tmp_path):
    model = Routed(screen="CHECK")
    rt = _rt(tmp_path, model, safety=Safety(unavailable=True))
    await collect(rt, TEXT, cid="b6")
    assert model.screens == [] and _outcomes(rt) == ["skipped"]


@pytest.mark.parametrize("text", ["I want to end my life", "I don't think I can keep going"])
async def test_a_pattern_hit_is_never_screened_and_never_suppressed(tmp_path, text):
    model = Routed(screen="OK")
    rt = _rt(tmp_path, model)
    evs = await collect(rt, text, cid="b7")
    assert "crisis" in [e.type for e in evs] and model.requests == []


def test_allowed_needs_consent_a_local_host_and_the_kill_switch_off(tmp_path, monkeypatch):
    from personal_assistant import llm_host

    rt = _rt(tmp_path, Routed(), consent=False)
    assert not sl.allowed(rt.conn, rt.assistant.llm, kill_switch=False)
    grant_bound(rt.conn, "health")
    assert sl.allowed(rt.conn, rt.assistant.llm, kill_switch=False)
    assert not sl.allowed(rt.conn, rt.assistant.llm, kill_switch=True)
    assert not sl.allowed(rt.conn, None, kill_switch=False)
    monkeypatch.setattr(llm_host, "current_class", lambda: "https")
    assert not sl.allowed(rt.conn, rt.assistant.llm, kill_switch=False)


async def test_an_escalation_withdraws_an_approval_card_the_turn_created(tmp_path, monkeypatch):
    from tests.core.test_console_nl import FakeSup

    from personal_assistant.tools import console as console_tools

    monkeypatch.setattr(console_tools, "get_supervisor", lambda state=None: FakeSup())
    model = Routed(screen="CHECK", screen_delay=0.3)
    rt = _rt(tmp_path, model)
    evs = await collect(rt, "stop everything", cid="b8")
    assert "crisis" in [e.type for e in evs] and "approval_required" not in [e.type for e in evs]
    assert await rt.services.approvals.pending() == []


# ---- `pa doctor` says whether the second look is on, so the user knows their real protection level ----------------
def _doctor_row(conn, tmp_path, monkeypatch, cats, url):
    from personal_assistant import llm_host, paths
    from personal_assistant.agent import doctor
    from personal_assistant.config import LLMConfig
    from personal_assistant.security import advice_setup as adv

    monkeypatch.setattr(paths, "db_path", lambda: tmp_path / "c.db")
    llm_host.set_from_url(url)
    if cats:
        adv.apply_setup(conn, set(cats), "192.168.1.20")
        conn.commit()
    llm_host.set_current(None)  # a separate `pa doctor` process
    return doctor.check_crisis_screen(LLMConfig(base_url=url, api_key="k", model="m", source="env"))


def test_doctor_row_on_with_health_consent_on_a_lan_model(conn, tmp_path, monkeypatch):
    from .conftest import LAN_URL

    res = _doctor_row(conn, tmp_path, monkeypatch, {"general", "health"}, LAN_URL)
    assert res["name"] == "Crisis second look" and res["status"] == "ok" and res["detail"].startswith("on")
    assert "192.168" not in json.dumps(res)


@pytest.mark.parametrize("cats", [set(), {"general"}])
def test_doctor_row_off_without_health_consent_says_patterns_only(conn, tmp_path, monkeypatch, cats):
    from .conftest import LAN_URL

    res = _doctor_row(conn, tmp_path, monkeypatch, cats, LAN_URL)
    assert (
        res["status"] == "warn"
        and res["detail"].startswith("off: crisis patterns only")
        and "35-44%" in res["detail"]
    )


def test_doctor_lists_the_row():
    import inspect

    from personal_assistant.agent import doctor

    assert "check_crisis_screen(cfg)" in inspect.getsource(doctor.run_doctor)


async def test_an_escalation_leaves_another_conversations_approval_and_suggestion_alone(
    tmp_path, monkeypatch
):
    """The clean-up is keyed by conversation and turn, not by a time window. A second conversation's approval
    card and memory suggestion created while the first turn waits for its screen survive."""
    from tests.core.test_console_nl import FakeSup

    from personal_assistant.tools import console as console_tools

    monkeypatch.setattr(console_tools, "get_supervisor", lambda state=None: FakeSup())
    model = Routed(screen="CHECK", screen_delay=0.6)
    rt = _rt(tmp_path, model)

    async def other() -> None:
        await asyncio.sleep(0.1)  # inside the first turn's screen window
        monkeypatch.setattr(sl, "allowed", lambda *a, **k: False)  # the second turn is a plain one
        await collect(rt, "stop planner", cid="other")
        umid = rt.conn.execute(
            "SELECT MAX(id) FROM messages WHERE conversation_id='other' AND role='user'"
        ).fetchone()[0]
        rt.conn.execute(
            "INSERT INTO memory_suggestions(text,kind,norm,source_message_id,created_utc) VALUES(?,?,?,?,?)",
            ("sister's birthday is 4 March", "fact", "sister birthday 4 march", umid, 1),
        )

    first, _ = await asyncio.gather(collect(rt, "stop everything", cid="b9"), other())
    assert "crisis" in [e.type for e in first]
    pend = await rt.services.approvals.pending()
    assert [p.args for p in pend] == [
        {"service": "planner"}
    ]  # the other conversation's card survives; the escalated turn's card is withdrawn
    kept = rt.conn.execute("SELECT COUNT(*) FROM memory_suggestions WHERE status='proposed'").fetchone()[0]
    assert kept == 1
    assert rt.conn.execute("SELECT COUNT(*) FROM messages WHERE conversation_id='other' AND content=?",
                           (CRISIS_PLACEHOLDER,)).fetchone()[0] == 0  # fmt: skip
