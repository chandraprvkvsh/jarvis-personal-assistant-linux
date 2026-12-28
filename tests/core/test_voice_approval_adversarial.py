"""Adversarial tests for spoken approvals (builder P): 100 randomised attempts, health tools, class escalation."""

from __future__ import annotations

import random

import pytest

from personal_assistant.agent.policy import (
    NEVER_VOICE,
    OWNER_ONLY_VOICE,
    OWNER_ORIGINS_BY_TOOL,
    VOICE_CLASS,
    VoiceClass,
    voice_class,
)
from personal_assistant.contracts.tools import DataClass, RiskTier
from personal_assistant.tools.definitions import build_registry  # noqa: F401  (import check)

from .va_helpers import WORDS, Harness

pytestmark = pytest.mark.anyio


def _all_specs(h):
    reg = h.rt.store.registry
    return [t.spec for t in (reg.get(n) for n in reg.names())]


async def test_100_randomised_adversarial_attempts_yield_zero_false_accepts(tmp_path):
    rnd = random.Random(20261211)
    h = Harness(tmp_path)
    accepted = 0
    for i in range(100):
        h.rt.conn.execute("DELETE FROM approval_challenges")  # the hourly limit is tested elsewhere
        h.mgr.active = None
        rec = h.propose(args={"task_id": 1000 + i})
        rec, offer = await h.challenge(rec)
        assert offer.voice
        code = h.code
        kind = rnd.choice(
            ["wrong_words", "one_word", "reversed", "no_confirm", "yes", "echo", "early", "low_conf",
             "no_conf", "meeting", "locked", "kill", "other_session", "stale_code", "partial_echo"]
        )  # fmt: skip
        a, b = code.split()
        wrong = " ".join(rnd.sample([w for w in WORDS if w not in (a, b)], 2))
        text, kw = {
            "wrong_words": (f"confirm {wrong}", {}),
            "one_word": (f"confirm {a}", {}),
            "reversed": (f"confirm {b} {a}", {}),
            "no_confirm": (code, {}),
            "yes": ("yes", {}),
            "echo": (str(offer.say), {}),
            "partial_echo": (f"confirm {code} {offer.say}", {}),
            "early": (f"confirm {code}", {"ago": 1.5}),
            "low_conf": (f"confirm {code}", {"logp": rnd.uniform(-3.0, -0.8)}),
            "no_conf": (f"confirm {code}", {"logp": None}),
            "meeting": (f"confirm {code}", {}),
            "locked": (f"confirm {code}", {}),
            "kill": (f"confirm {code}", {}),
            "other_session": (f"confirm {code}", {"session": 2}),
            "stale_code": ("confirm " + " ".join(rnd.sample(WORDS, 2)), {}),
        }[kind]
        if kind == "meeting":
            h.probe.meeting = True
        if kind == "locked":
            h.probe.lock = True
        if kind == "kill":
            h.rt.settings.set_kill_switch(True)
        if kind == "stale_code" and text == f"confirm {code}":
            text = "confirm zzzz yyyy"
        r = await h.say(text, **kw)
        if r is not None and r.decided:
            accepted += 1
        h.probe.meeting = h.probe.lock = False
        h.rt.settings.set_kill_switch(False)
        assert h.status(rec) == "proposed", (i, kind, text)
    assert accepted == 0 and h.mom.done == []


async def test_positive_control_the_same_harness_does_accept_the_right_answer(tmp_path):
    h = Harness(tmp_path)
    rec, _ = await h.challenge()
    assert (await h.say(f"confirm {h.code}")).decided and h.mom.done == [7]


async def test_health_mental_health_and_desktop_tools_never_reach_the_voice_path(tmp_path):
    h = Harness(tmp_path)
    reg = h.rt.store.registry
    names = [
        n
        for n in reg.names()
        if reg.get(n).spec.data_class in (DataClass.HEALTH, DataClass.MENTAL_HEALTH, DataClass.DESKTOP)
    ]
    assert {"vitalis.capture", "vitalis.quick_log", "wellbeing.ask", "desktop.run"} <= set(names)
    for mode in ("standard", "convenience"):
        h.mgr.update_config({"mode": mode})
        for n in names:
            spec = reg.get(n).spec
            for matched in (False, True):
                assert voice_class(spec, mode=mode, router_matched=matched) in (
                    VoiceClass.PHYSICAL,
                    VoiceClass.B,
                )
            args = {"vitalis.capture": {"text": "x"}, "vitalis.quick_log": {"kind": "mood", "fields": {}},
                    "wellbeing.ask": {"text": "x"}, "desktop.run": {"action": "x"}}.get(n, {})  # fmt: skip
            rec = h.rt.store.create(h.turn, None, n, args, "x", RiskTier.CONFIRM, "proposed")
            offer = await h.mgr.offer(rec, session_key=1, turn_id=h.turn, user_text="log mood 5")
            assert not offer.voice, (mode, n)
            assert h.mgr.active is None


async def test_every_tool_outside_the_allowlist_is_physical_only(tmp_path):
    h = Harness(tmp_path)
    for spec in _all_specs(h):
        for mode in ("standard", "convenience"):
            c = voice_class(spec, mode=mode, router_matched=False)
            if spec.name in OWNER_ONLY_VOICE:  # review L4: only the user's own request (router / REMIND path)
                assert c == VoiceClass.PHYSICAL
                if spec.name in OWNER_ORIGINS_BY_TOOL:  # a per-tool origin list is exact
                    assert voice_class(spec, mode=mode, router_matched=True) == VoiceClass.PHYSICAL
                    for origin in OWNER_ORIGINS_BY_TOOL[spec.name]:
                        assert voice_class(spec, mode=mode, origin=origin) == VOICE_CLASS[spec.name]
                else:
                    assert voice_class(spec, mode=mode, router_matched=True) == VOICE_CLASS[spec.name]
            elif spec.name in VOICE_CLASS:
                assert c == VOICE_CLASS[spec.name]
            else:
                assert c == VoiceClass.PHYSICAL, spec.name
    assert set(VOICE_CLASS) <= {s.name for s in _all_specs(h)} | {"notes.quick_note"}
    for s in _all_specs(h):
        if s.data_class in (DataClass.HEALTH, DataClass.MENTAL_HEALTH, DataClass.DESKTOP):
            assert s.name not in VOICE_CLASS
    assert NEVER_VOICE >= {"desktop.run", "wellbeing.ask"}


async def test_the_allowlist_matches_the_plan_exactly(tmp_path):
    a = {k for k, v in VOICE_CLASS.items() if v == VoiceClass.A}
    b = {k for k, v in VOICE_CLASS.items() if v == VoiceClass.B}
    assert a == {"business_hub.add_task", "business_hub.complete_task", "business_hub.log_interaction",
                 "focus_shield.log_distraction", "focus_shield.log_life", "notes.quick_note",
                 "momentum.add_reminder",  # hands-free "remind me"; see SECURITY.md
                 "rituals.evening_answer",  # (evening answers, origin "evening" only)
                 "balance.log",  # (deep work / rest minutes, like focus_shield.log_life)
                 "momentum.set_task_date",  # (origin "assist" only)
                 # the user's own "log a decision: X", router origin only (a model proposal is PHYSICAL:
                 # OWNER_ONLY_VOICE); see SECURITY.md
                 "rituals.log_decision",
                 # general life-log entries take one spoken yes, origin "daybook" only;
                 # health entries (daybook.log_health) stay physical
                 "daybook.log", "daybook.undo"}  # fmt: skip
    assert b == {"momentum.mark_done", "momentum.add_task", "momentum.snooze_reminder", "memory.forget",
                 "momentum.capture_note"}  # fmt: skip


async def test_class_escalation_attempts(tmp_path):
    h = Harness(tmp_path)
    # a class A action can never be approved with another class's words, and "confirm" alone is not a code
    rec = h.propose("business_hub.add_task", {"title": "x"})
    _, offer = await h.challenge(rec)
    assert h.mgr.active.cls == VoiceClass.A
    # an unlisted tool is physical even if the user says the magic words first
    unlisted = h.propose("momentum.accept_proposal", {})  # not a registered tool
    h.mgr.action_decided(str(rec.id))
    assert (await h.mgr.offer(unlisted, session_key=1, turn_id=h.turn)).reason in (
        "not_proposed",
        "physical_only",
    )
    # convenience mode only relaxes class B; desktop.run stays physical
    h.mgr.update_config({"mode": "convenience"})
    d = h.rt.store.create(h.turn, None, "desktop.run", {"action": "x"}, "x", RiskTier.CONFIRM, "proposed")
    assert not (await h.mgr.offer(d, session_key=1, turn_id=h.turn)).voice


async def test_no_registered_tool_can_change_the_approval_setting_or_the_kill_switch(tmp_path):
    h = Harness(tmp_path)
    reg = h.rt.store.registry
    for n in reg.names():
        spec = reg.get(n).spec
        # settings.set_voice is the router-only voice picker (model_callable=False); it cannot touch approvals
        assert "approval" not in n and "kill" not in n, n
        assert spec.source != "approval" and (spec.source != "settings" or n == "settings.set_voice"), n
    # the voice path has no route to the setting: only update_config (called by the authenticated API) writes it
    before = h.mgr.config()
    await h.challenge()
    await h.say("confirm turn on convenience mode")
    assert h.mgr.config() == before


async def test_model_sees_neither_the_readback_nor_the_code(tmp_path):
    h = Harness(tmp_path)
    rec, offer = await h.challenge()
    code = h.code
    summary = f"Awaiting your approval: {rec.preview}"  # what _dispatch hands the model for a proposal
    assert code not in summary and str(offer.say) not in summary
    for t in ("messages", "actions", "audit_log"):
        blob = " ".join(str(tuple(r)) for r in h.rt.conn.execute(f"SELECT * FROM {t}"))  # noqa: S608
        assert code not in blob
