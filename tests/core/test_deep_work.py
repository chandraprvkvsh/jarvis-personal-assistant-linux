# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""(part 1): "log deep work 90 minutes" was saved as a NOTE, and "logged 90 min deep work" as a DISTRACTION.
Deep work is a Balance entry in the Planner (`balance.log`, kind deep_work, class A like "log gym 45 minutes")."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

import httpx
import pytest

from personal_assistant.adapters.balance import BalanceAdapter
from personal_assistant.adapters.base import SourceCfg, SourceUnavailable
from personal_assistant.agent import log_intent, router
from personal_assistant.agent.policy import VOICE_CLASS, VoiceClass
from personal_assistant.tools.definitions import build_registry

TODAY = date(2026, 12, 23)
NOW = datetime(2026, 12, 23, 10, 0)


@pytest.mark.parametrize(
    "text,mins",
    [
        ("log deep work 90 minutes", 90),
        ("Log deep work for 2 hours", 120),
        ("deep work 45 min", 45),
        ("logged 90 min deep work", 90),
        ("log 90 minutes of deep work", 90),
        ("I did 90 minutes of deep work", 90),
        ("did 1.5 hours of deep work today", 90),
        ("spent 2 hours on deep work", 120),
        ("aaj 2 ghante deep work kiya", 120),
        ("deep work 90 minutes ho gaya", 90),
    ],
)
def test_deep_work_routes_to_the_balance_log(text, mins):
    m = router.route(text, today=TODAY, now=NOW)
    assert isinstance(m, router.Match), (text, m)
    assert (m.tool, m.args) == ("balance.log", {"kind": "deep_work", "minutes": mins}), (text, m)


def test_gym_still_goes_to_focus_shield():
    m = router.route("log gym 45 minutes", today=TODAY, now=NOW)
    assert isinstance(m, router.Match) and m.tool == "focus_shield.log_life"


def test_a_real_distraction_still_logs_as_one():
    m = router.route("logged 30 min youtube", today=TODAY, now=NOW)
    assert isinstance(m, router.Match) and m.tool == "focus_shield.log_distraction"


def test_voice_log_proposal_is_not_a_note():
    p = log_intent.propose_log("log deep work 90 minutes", today=TODAY)
    assert isinstance(p, log_intent.LogProposal)
    assert (
        p.tool == "balance.log" and p.args == {"kind": "deep_work", "minutes": 90} and p.approval_class == "A"
    )


def test_tool_is_registered_confirm_and_class_a():
    t = build_registry().get("balance.log")
    assert t is not None and t.spec.tier.name == "CONFIRM"  # read-back, then the user's yes
    assert VOICE_CLASS["balance.log"] is VoiceClass.A


def _planner(header: dict[str, str], seen: list[Any]):
    def app(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, headers={"set-cookie": "momentum_csrf=tok; HttpOnly"})
        seen.append(req.content.decode())
        return httpx.Response(303, headers={"location": "/balance?flash=x", **header})

    return httpx.MockTransport(app)


@pytest.mark.anyio
async def test_adapter_posts_the_planner_form_and_needs_the_id():
    seen: list = []
    cfg = SourceCfg("momentum", "http://127.0.0.1:28912")
    a = BalanceAdapter(cfg, transport=_planner({"X-Balance-Log-Id": "5"}, seen))
    assert await a.log("deep_work", 90, "2026-12-23") == {
        "id": 5,
        "kind": "deep_work",
        "minutes": 90,
        "date": "2026-12-23",
    }
    assert "kind=deep_work" in seen[0] and "minutes=90" in seen[0] and "date=2026-12-23" in seen[0]
    refused = BalanceAdapter(cfg, transport=_planner({}, []))
    with pytest.raises(SourceUnavailable):
        await refused.log("deep_work", 90, "2026-12-23")
    with pytest.raises(SourceUnavailable):
        await a.log("exercise", 30, "2026-12-23")
