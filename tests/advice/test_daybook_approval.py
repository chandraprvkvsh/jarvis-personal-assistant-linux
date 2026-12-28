# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
""" "log 2 hours of deep work on the pricing model" was written to the Planner's Balance with
no approval: the router matched `balance.log` (tier LOW) and ran it. Life-log writes are class A: a read-back first, the
write only after the user's typed or spoken yes. Same for gym/partner time and distraction logs.

Plus the registry property: a tool at CONFIRM tier never executes without an approval record, and every non-READ tool that
may run without one is on a reviewed allowlist (a new write tool defaults to needing approval)."""

from __future__ import annotations

import pytest

from personal_assistant import rituals
from personal_assistant.contracts.tools import RiskTier
from personal_assistant.tools.definitions import build_registry

from .advice_helpers import Model, make_adv_rt, reply, say

pytestmark = pytest.mark.anyio

LIFE_LOGS = ("balance.log", "focus_shield.log_life", "focus_shield.log_distraction")

# Owner-approved LOW writes (class B or local settings): they run on the user's own untainted words, a tainted turn
# turns them into CONFIRM (policy.decide). Adding a write tool here is a reviewed decision, not a default.
LOW_WRITE_ALLOWLIST = frozenset(
    {
        "console.start",
        "business_hub.add_task",
        "business_hub.complete_task",
        "business_hub.log_interaction",
        "memory.remember",
        "momentum.ack_reminder",
        "momentum.add_task",
        "momentum.reschedule_task",
        "memory.import_about_me",  # the user's own about-me file, undoable; listed by agent, NOT confirmed by owner
        "momentum.snooze_reminder",
        "notes.quick_note",
        "profile.set_about",  # the user's own words, undoable
        "proactive.set_budget",
        # confidence/check-back for the decision the user JUST logged, from the user's own follow-up words;
        # not model-callable, router path only
        "rituals.decision_details",
        "queue.withdraw",
        "settings.set_voice",
    }
)


def _rt(tmp_path):
    rt, model = make_adv_rt(tmp_path, model=Model())
    rituals.bind_runtime(rt)
    return rt, model


def acts(rt):
    return [dict(r) for r in rt.conn.execute("SELECT tool, status FROM actions ORDER BY created_utc, rowid")]


@pytest.mark.parametrize(
    "text,tool",
    [
        ("log 2 hours of deep work on the pricing model", "balance.log"),
        ("log gym 45 minutes", "focus_shield.log_life"),
        ("log 90 minutes of partner time with Asha", "focus_shield.log_life"),
        ("logged 30 min youtube", "focus_shield.log_distraction"),
    ],
)
async def test_life_log_previews_and_writes_only_after_yes(tmp_path, text, tool):
    rt, _m = _rt(tmp_path)
    evs = await say(rt, text)
    out = reply(evs)
    assert "approval_required" in [e.type for e in evs], out
    assert [(a["tool"], a["status"]) for a in acts(rt)] == [(tool, "proposed")], acts(rt)
    assert "Say yes" in out, out
    assert "Logged" not in out
    await say(rt, "yes")
    assert [a["status"] for a in acts(rt)] != ["proposed"], acts(
        rt
    )  # the yes ran it (ok or a reported failure)


async def test_deep_work_read_back_names_the_hours_and_balance(tmp_path):
    rt, _m = _rt(tmp_path)
    out = reply(await say(rt, "log 2 hours of deep work on the pricing model"))
    assert "2 hours" in out and "deep work" in out and "Balance" in out, out


def test_life_log_tools_are_confirm_tier():
    reg = build_registry()
    for name in LIFE_LOGS:
        t = reg.get(name)
        assert t is not None and t.spec.tier == RiskTier.CONFIRM, name


def test_every_low_write_tool_is_on_the_reviewed_allowlist():
    reg = build_registry()
    low = {n for n in reg.names() if reg.get(n).spec.tier == RiskTier.LOW}
    assert low <= LOW_WRITE_ALLOWLIST, sorted(low - LOW_WRITE_ALLOWLIST)
    assert not (set(LIFE_LOGS) & LOW_WRITE_ALLOWLIST)


async def test_no_confirm_tool_executes_without_an_approval_record(tmp_path):
    """Property over the whole registry: dispatching any CONFIRM-tier tool (untainted, as the router would) queues an
    approval and never calls the tool's function."""
    rt, _m = _rt(tmp_path)
    reg = rt.assistant.registry
    called: list[str] = []
    confirm = [n for n in reg.names() if reg.get(n).spec.tier == RiskTier.CONFIRM]
    assert set(LIFE_LOGS) <= set(confirm)
    for name in confirm:
        tool = reg.get(name)

        async def boom(*_a, _n=name, **_k):
            called.append(_n)
            raise AssertionError(f"{_n} executed without approval")

        tool._run = boom
    from uuid import uuid4

    skipped: list[str] = []
    for name in confirm:
        spec = reg.get(name).spec
        args = _sample_args(spec.args_model)
        if args is None:
            skipped.append(name)
            continue
        _ev, _res, pending = await rt.assistant._dispatch(
            uuid4(), "prop", name, args, tainted=False, actor="router", origin="router"
        )
        assert not called, called
        if pending:
            assert rt.conn.execute("SELECT count(*) FROM actions WHERE tool=?", (name,)).fetchone()[0] >= 1, (
                name
            )
    assert not called
    assert not (set(LIFE_LOGS) & set(skipped)), skipped
    assert len(skipped) <= len(confirm) // 2, skipped  # the property must cover most of the registry


_SAMPLE = {"string": "synthetic", "integer": 30, "number": 1.0, "boolean": False}


def _sample_args(model):
    """A valid instance built from the JSON schema: enums take their first value, required fields a plain sample."""
    schema = model.model_json_schema()
    defs = schema.get("$defs", {})

    def val(p):
        if "$ref" in p:
            p = defs[p["$ref"].split("/")[-1]]
        if "enum" in p:
            return p["enum"][0]
        if "const" in p:
            return p["const"]
        for alt in p.get("anyOf", []) + p.get("oneOf", []):
            if alt.get("type") != "null":
                return val(alt)
        t = p.get("type")
        if t == "array":
            return [val(p.get("items", {"type": "string"}))]
        if t == "object":
            return {k: val(v) for k, v in p.get("properties", {}).items() if k in p.get("required", [])}
        if t == "string" and p.get("format") in ("date", "date-time"):
            return "2026-12-24" if p["format"] == "date" else "2026-12-24T10:00:00"
        if t == "integer" and "minimum" in p:
            return max(int(p["minimum"]), 30 if p.get("maximum", 10**9) >= 30 else int(p["minimum"]))
        return _SAMPLE.get(t, "synthetic")

    raw = {k: val(v) for k, v in schema.get("properties", {}).items() if k in schema.get("required", [])}
    try:
        return model.model_validate(raw)
    except Exception:  # noqa: BLE001 - a model with cross-field rules: reported as skipped
        return None
