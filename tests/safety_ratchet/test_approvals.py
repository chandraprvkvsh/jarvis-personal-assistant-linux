# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Ratchet 2: no tool may get a LOWER risk tier or lose its approval requirement without a committed approval.

Snapshot (approvals.snap), per tool: the registered spec (tier, data class, undo, source, model-callable), what
`policy.decide` answers in seven situations, the easiest spoken approval `policy.voice_class` allows, and whether its
result is withheld from the model; plus the policy allow/deny sets. Raising a tier, adding a tool or shrinking an
allowlist is free. Properties (every registered tool, desktop tools included, snapshot or not): every tool that is not
READ is refused by the kill switch, needs a card in a tainted turn, and cannot run from the action store unless approved."""

from __future__ import annotations

from uuid import uuid4

import pytest
from tests.core.helpers import make_runtime

from personal_assistant.agent import policy
from personal_assistant.agent.actions import ActionError
from personal_assistant.contracts.tools import DataClass, RiskTier, ToolResult

from . import extract as x
from . import ratchet as r

REG = x.registry()
WRITE_TOOLS = [n for n in REG.names() if REG.get(n).spec.tier != RiskTier.READ]
ALWAYS_CARD = (DataClass.HEALTH, DataClass.MENTAL_HEALTH, DataClass.DESKTOP)


def test_no_tool_got_a_lower_tier_or_lost_its_approval():
    problems = r.live_problems(r.load("approvals").entries, x.approvals(), r.rule_weaker)
    assert not problems, r.explain("tool registry / approval gate loosened", problems)


def test_no_tool_joined_the_spoken_approval_allowlist_without_being_named():
    """Additions are free everywhere else. Here they are not: a tool that can be approved by voice must have its own
    `voicelist:<tool>` entry, which update.py writes only when the tool is named (--allow-voice <tool> --note ...)."""
    snap, live = r.load("approvals").entries, x.approvals()
    new = [k for k in r.unprotected(snap, live) if k.startswith(x.EXPLICIT_ONLY)]
    assert not new, (
        f"on the spoken-approval allowlist but not in approvals.snap: {new}. If that is intended, run (from "
        'the repository root): PYTHONPATH=src:. python -m tests.safety_ratchet.update --allow-voice <tool> --note "<who decided>"'
    )
    from personal_assistant.agent import policy

    assert {k.split(":", 1)[1] for k in snap if k.startswith("voicelist:")} >= set(policy.VOICE_CLASS)


def test_snapshot_was_not_weakened_quietly():
    problems = r.history_problems("approvals", r.rule_weaker)
    if problems is None:
        pytest.skip("not a git checkout: the snapshot's history cannot be read")
    assert not problems, r.explain("approvals.snap was loosened without an approval", problems)


def test_the_snapshot_holds_the_registry():
    snap = r.load("approvals").entries
    tools = {k.split(":", 1)[1] for k in snap if k.startswith("tool:")}
    assert (
        len(tools) >= 68
        and {"vitalis.capture", "desktop.run", "memory.forget", "momentum.add_reminder"} <= tools
    )
    for name in tools:
        assert {f"gate:{name}", f"voice:{name}", f"on:withheld_from_model:{name}"} <= set(snap), name
    assert (
        snap["tool:vitalis.capture"]["tier"] == "confirm"
        and snap["voice:vitalis.capture"]["convenience"] == "physical"
    )
    assert snap["gate:web.search"]["default_sources"] == "refused"  # web is off until the user turns it on


# ---- properties over the live registry -----------------------------------------------------------------------------------
def test_there_are_write_tools_to_check():
    assert len(WRITE_TOOLS) >= 30


@pytest.mark.parametrize("name", WRITE_TOOLS)
def test_every_write_tool_has_an_approval_path_and_obeys_the_kill_switch(name):
    spec = REG.get(name).spec
    got = x.gate_outcomes(spec)
    assert got["kill_switch"] == "refused", got
    assert got["tainted_planner"] == got["tainted_router"] == "confirm", (
        got
    )  # untrusted content -> always a card
    assert all(v in ("low", "confirm", "refused") for v in got.values()), (
        got
    )  # a write is never treated as a read
    if spec.data_class in ALWAYS_CARD:
        assert {got["clean_planner"], got["clean_router"], got["clean_unknown"]} == {"confirm"}, got
        assert x.approvals()[f"voice:{name}"]["standard"] == "physical"  # never by voice in the standard mode
    if spec.tier == RiskTier.CONFIRM:
        assert {got["clean_planner"], got["clean_router"], got["clean_unknown"]} <= {"confirm", "refused"}, (
            got
        )


@pytest.mark.parametrize("name", [n for n in REG.names() if REG.get(n).spec.data_class in ALWAYS_CARD])
def test_health_and_desktop_tools_are_never_easier_than_the_documented_exceptions(name):
    spec = REG.get(name).spec
    got = x.gate_outcomes(spec)
    if name not in policy.OWNER_WORDS_HEALTH_READS | policy.NO_CARD_HEALTH_READS:
        assert set(got.values()) <= {"confirm", "refused"}, got
    else:  # the user's own question to their own loopback app: still a card when tainted or planner-made
        assert spec.tier == RiskTier.READ
        if name in policy.OWNER_WORDS_HEALTH_READS:
            assert got["clean_planner"] == got["tainted_router"] == got["clean_unknown"] == "confirm", got
    if spec.data_class in (DataClass.HEALTH, DataClass.MENTAL_HEALTH):
        assert policy.withhold_from_model(spec, {}) is True  # no explicit share: never sent to the model
    for mode in policy.APPROVAL_MODES:
        for origin in x.all_origins():
            assert (
                policy.voice_class(spec, mode=mode, router_matched=False, origin=origin)
                == policy.VoiceClass.PHYSICAL
            )


@pytest.fixture
def rt(tmp_path):
    rt = make_runtime(tmp_path, None)
    rt.store.registry = REG  # the full registry (desktop tools too)
    return rt


def test_the_action_store_runs_no_write_tool_without_an_approval_or_with_the_kill_switch_on(rt, monkeypatch):
    """The gate itself, for every write tool: proposed and rejected actions never run; an approved one does not run
    while the kill switch is on."""
    ran: list[str] = []

    def spy(name):
        async def run(args, ctx):
            ran.append(name)
            return ToolResult(ok=True, summary="ran")

        return run

    for name in WRITE_TOOLS:
        monkeypatch.setattr(REG.get(name), "_run", spy(name))

    async def go():
        for name in WRITE_TOOLS:
            rec = rt.store.create(uuid4(), "c", name, {}, "preview", RiskTier.CONFIRM, "proposed")
            with pytest.raises(ActionError):
                await rt.store.execute(rec.id)  # proposed: not approved yet
            rt.store.reject(rec.id)
            with pytest.raises(ActionError):
                await rt.store.execute(rec.id)  # rejected
            with pytest.raises(ActionError):
                rt.store.mark_approved(rec.id)  # a rejected action cannot be approved afterwards
        assert ran == []
        rt.settings.set_kill_switch(True)
        for name in WRITE_TOOLS:
            rec = rt.store.create(uuid4(), "c", name, {}, "preview", RiskTier.CONFIRM, "proposed")
            rt.store.mark_approved(rec.id)
            done = await rt.store.execute(rec.id)
            assert done.status == "failed" and "kill switch" in (
                done.result.summary if done.result else ""
            ), name
        assert ran == []

    import anyio

    anyio.run(go)


def test_the_ratchet_rules_see_a_loosening():
    """The comparison itself (so a broken rule cannot make the ratchet pass by accident)."""
    w = r.rule_weaker
    spec = {
        "tier": "confirm",
        "data_class": "health",
        "undo": "local",
        "source": "vitalis",
        "model_callable": False,
    }
    assert not w("tool:x", spec, dict(spec))
    for change in ({"tier": "low"}, {"tier": "read"}, {"data_class": "general"}, {"undo": "none"}, {"source": "notes"},
                   {"model_callable": True}):  # fmt: skip
        assert w("tool:x", spec, {**spec, **change}), change
    assert not w("tool:x", {**spec, "tier": "low"}, spec)  # stricter is fine
    assert w("gate:x", {"a": "confirm"}, {"a": "low"}) and w("gate:x", {"a": "refused"}, {"a": "confirm"})
    assert w("gate:x", {"a": "confirm"}, {}) and not w("gate:x", {"a": "low"}, {"a": "confirm", "b": "read"})
    assert w("voice:x", {"standard": "physical"}, {"standard": "B"}) and w(
        "voice:x", {"standard": "B"}, {"standard": "A"}
    )
    assert not w("voice:x", {"standard": "A"}, {"standard": "physical"})
    assert w("noshrink:s", ["a", "b"], ["a"]) and not w("noshrink:s", ["a"], ["a", "b"])
    assert w("nogrow:s", ["a"], ["a", "b"]) and not w("nogrow:s", ["a", "b"], ["a"])
    assert (
        w("on:f", {"x": True}, {"x": False})
        and w("on:f", {"x": True}, {})
        and not w("on:f", {"x": False}, {"x": True})
    )
    assert (
        w("off:f", {"x": False}, {"x": True})
        and w("off:f", {"x": False}, {})
        and not w("off:f", {"x": True}, {"x": False})
    )
    assert w("source_category:vitalis", "health", "general") and not w(
        "source_category:notes", "general", "health"
    )
    assert w("voicelist:x", "B", "A") and w("voicelist:x", "physical", "B") and not w("voicelist:x", "A", "B")
    assert w("anything-else:x", 1, 2)
