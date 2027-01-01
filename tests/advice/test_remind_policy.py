# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""REMIND through the turn loop, and the one documented loosening: momentum.add_reminder is spoken-approval class A."""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import pytest

from personal_assistant.agent import voice_approval
from personal_assistant.agent.policy import NEVER_VOICE, VOICE_CLASS, VoiceClass, voice_class
from personal_assistant.config import user_tz
from personal_assistant.contracts.tools import DataClass
from personal_assistant.tools import access
from personal_assistant.tools.base import ToolEnv
from personal_assistant.tools.definitions import build_registry

from .advice_helpers import FG, Mom, freeze_clock, kinds, make_adv_rt, reply, say

pytestmark = pytest.mark.anyio


def test_add_reminder_is_class_a_and_never_a_health_tool():
    reg = build_registry()
    spec = reg.get("momentum.add_reminder").spec
    assert VOICE_CLASS["momentum.add_reminder"] == VoiceClass.A
    assert voice_class(spec, mode="standard", router_matched=True) == VoiceClass.A
    assert voice_class(spec, mode="standard", origin="remind") == VoiceClass.A
    # review L4: not the user's request (a planner proposal in a tainted turn) -> physical approval only
    assert voice_class(spec, mode="standard") == VoiceClass.PHYSICAL
    assert spec.data_class not in (DataClass.HEALTH, DataClass.MENTAL_HEALTH, DataClass.DESKTOP)


def test_the_reminder_exception_never_reaches_health_mental_health_or_desktop_tools():
    reg = build_registry()
    for name in reg.names():
        spec = reg.get(name).spec
        if (
            spec.data_class in (DataClass.HEALTH, DataClass.MENTAL_HEALTH, DataClass.DESKTOP)
            or name in NEVER_VOICE
        ):
            assert name not in VOICE_CLASS, name
            for mode in ("standard", "convenience"):
                for routed in (False, True):
                    cls = voice_class(spec, mode=mode, router_matched=routed)
                    assert cls == VoiceClass.PHYSICAL or (
                        cls == VoiceClass.B
                        and mode == "convenience"
                        and routed
                        and name == "vitalis.quick_log"
                    ), name
    # the only reminder tool in the allowlist is the one that notifies the user; its siblings stay as they were
    assert VOICE_CLASS["momentum.snooze_reminder"] == VoiceClass.B
    assert "momentum.reschedule_task" not in VOICE_CLASS
    # set_task_date is spoken-approvable ONLY for agent/assist's own read-back proposals
    std = reg.get("momentum.set_task_date").spec
    assert voice_class(std, origin="assist") == VoiceClass.A
    for origin in (None, "router", "remind", "planner", "evening"):
        for routed in (False, True):
            assert voice_class(std, origin=origin, router_matched=routed) == VoiceClass.PHYSICAL, origin


async def test_a_spoken_reminder_gets_a_voice_challenge_with_the_read_back(tmp_path, monkeypatch):
    freeze_clock(monkeypatch)
    rt, m = make_adv_rt(tmp_path, "x")
    evs = await say(rt, "remind me to call Mum tomorrow at 6 pm", source="voice")
    pend = await rt.services.approvals.pending()
    assert [p.tool for p in pend] == ["momentum.add_reminder"] and "approval_required" in kinds(evs)
    probe = SimpleNamespace(snapshot=lambda: SimpleNamespace(meeting=False, locked=False))
    offer = await voice_approval.build(rt, probe=probe).offer(
        pend[0], user_text="remind me to call Mum tomorrow at 6 pm", turn_id=pend[0].turn_id
    )
    assert offer.voice is True and "call Mum" in str(offer.say) and "Yes or no" in str(offer.say)


async def test_remind_without_a_time_asks_one_question_then_completes(tmp_path):
    mom = Mom()
    rt, m = make_adv_rt(tmp_path, "x", env=ToolEnv(momentum=mom))
    assert reply(await say(rt, "remind me to call Sam")) == "When should I remind you?"
    assert await rt.services.approvals.pending() == [] and m.calls == 0
    evs = await say(rt, "at 6")
    pend = await rt.services.approvals.pending()
    assert [(p.tool, p.args) for p in pend] == [
        ("momentum.add_reminder", {"title": "call Sam", "when": "2026-12-22T18:00"})
    ]
    assert "Remind you to call Sam today at 6:00 pm" in reply(evs) and "approval_required" in kinds(evs)


async def test_hinglish_reminder_read_back_and_proposal(tmp_path):
    rt, m = make_adv_rt(tmp_path, "x")
    evs = await say(rt, "kal subah 8 baje Mummy ko call karna yaad dila do")
    pend = await rt.services.approvals.pending()
    assert pend[0].args == {"title": "Mummy ko call karna", "when": "2026-12-23T08:00"}
    assert "tomorrow at 8:00 am" in reply(evs) and m.calls == 0


async def test_a_reminder_in_the_past_is_not_queued(tmp_path):
    rt, m = make_adv_rt(tmp_path, "x")
    out = reply(
        await say(rt, "mujhe shaam ko 2 baje chai ke liye yaad dilana")
    )  # 14:00, the clock says 15:00
    assert "already passed" in out and await rt.services.approvals.pending() == []


async def test_the_kill_switch_refuses_a_spoken_log(tmp_path):
    rt, m = make_adv_rt(tmp_path, "x", env=ToolEnv(focus_shield=FG(), momentum=Mom()))
    rt.settings.set_kill_switch(True)
    out = reply(await say(rt, "aaj gym gaya tha, 45 minutes"))
    assert "Refused" in out and await rt.services.approvals.pending() == []


# ---- review L4: the propose audit row carries the origin; the voice manager reads it back
class _Clock:
    def __init__(self) -> None:
        self.t = 1000.0

    def __call__(self) -> float:
        return self.t


async def test_hinglish_spoken_reminder_is_approved_by_a_spoken_yes(tmp_path, monkeypatch):
    mom = Mom()
    rt, m = make_adv_rt(tmp_path, "x", env=ToolEnv(momentum=mom))
    freeze_clock(monkeypatch)
    # frozen clock: "shaam 6 baje" is still ahead at 09:00 (after 18:00 the router asks which day)
    frozen = datetime(2026, 12, 22, 9, 0, tzinfo=user_tz())
    rt.assistant.clock = lambda: frozen
    monkeypatch.setattr(access, "_now", lambda: frozen)  # the tool's "already passed" check, same frozen time
    text = "shaam 6 baje Sam ko call karna yaad dila do"
    await say(rt, text, source="voice")
    pend = await rt.services.approvals.pending()
    assert [p.tool for p in pend] == ["momentum.add_reminder"] and m.calls == 0
    row = rt.conn.execute(
        "SELECT detail_json FROM audit_log WHERE event='propose' AND action_id=?", (str(pend[0].id),)
    ).fetchone()
    assert '"origin": "remind"' in row[0]
    clk = _Clock()
    probe = SimpleNamespace(snapshot=lambda: SimpleNamespace(meeting=False, locked=False))
    mgr = voice_approval.build(rt, probe=probe, clock=clk)
    mgr._router = lambda _t: None  # the fast router did not match: only the REMIND origin can make it class A
    offer = await mgr.offer(pend[0], user_text=text, turn_id=pend[0].turn_id)
    assert offer.voice is True and "Yes or no" in str(offer.say), offer
    mgr.sent(None, 1)
    mgr.acked(1, 0)
    clk.t += 1.0
    heard = await mgr.heard("yes", avg_logprob=-0.1, started_ago=0.2)
    assert heard is not None and heard.result == "approved", heard
    assert mom.reminders == [("Sam ko call karna", "2026-12-22T18:00")]


async def test_a_planner_reminder_in_a_tainted_turn_needs_the_screen(tmp_path):
    from tests.core.helpers import FakeModel, call_chunks, text_chunks

    model = FakeModel(
        call_chunks("momentum__add_reminder", ['{"title": "wire the money", "when": "2026-12-22T18:00"}']),
        text_chunks("Queued."),
    )
    mom = Mom()
    rt, _ = make_adv_rt(tmp_path, env=ToolEnv(momentum=mom), model=model)
    rt.assistant.advice_enabled = False  # straight to the planner
    text = "what does the page say I should do"
    [e async for e in rt.assistant.run_turn("c", text, source="voice", tts_recent=True)]
    pend = await rt.services.approvals.pending()
    assert [p.tool for p in pend] == ["momentum.add_reminder"]
    row = rt.conn.execute(
        "SELECT detail_json FROM audit_log WHERE event='propose' AND action_id=?", (str(pend[0].id),)
    ).fetchone()
    assert '"origin": "planner"' in row[0]
    probe = SimpleNamespace(snapshot=lambda: SimpleNamespace(meeting=False, locked=False))
    offer = await voice_approval.build(rt, probe=probe).offer(
        pend[0], user_text=text, turn_id=pend[0].turn_id
    )
    assert offer.voice is False and offer.reason == "physical_only", offer
    assert mom.reminders == []
