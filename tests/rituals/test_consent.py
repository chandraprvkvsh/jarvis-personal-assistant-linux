# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Relationship items never reach a model: not through the context pack, not through any registered tool."""

import re
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest

from personal_assistant.agent import context_pack as cp
from personal_assistant.contracts.tools import RiskTier
from personal_assistant.memory.store import MemoryStore
from personal_assistant.tools.base import Ctx, ToolEnv
from personal_assistant.tools.definitions import build_registry

from .conftest import CANARY

pytestmark = pytest.mark.anyio
TOOLS_DIR = Path(cp.__file__).resolve().parent.parent / "tools"


def seed(svc):
    svc.rel.add_date("Mum", "birthday", 12, 24)
    svc.rel.add_pref("Mum", "likes", f"marigolds {CANARY}")
    svc.rel.add_appreciation(f"thanks {CANARY}", name="Mum")
    svc.rel.log_moment(f"call {CANARY}", name="Mum")
    svc.rel.add_ifthen(f"when {CANARY}", f"call {CANARY}", name="Mum")
    svc.week.answer("drained", f"family {CANARY}", category="relationship")
    svc.week.answer("worked", f"slept {CANARY}", category="health")
    svc.decisions.add_decision(f"move {CANARY}", ["a"], 60, "2026-12-22", category="relationship")
    svc.decisions.add_premortem(f"move {CANARY}", [f"reason {CANARY}"], "2026-12-30", category="relationship")


@pytest.mark.parametrize(
    "grant",
    [
        {"general": True, "startup": True},
        {"general": True, "startup": True, "relationship": True, "health": True},
    ],
)
async def test_canary_never_in_context_pack_even_when_general_is_granted(svc, conn, clock, grant):
    seed(svc)
    sources = cp.adapter_sources(memory=MemoryStore(conn))
    pack = await cp.build_pack(None, "Mum birthday marigolds call family", grant, clock, sources)
    assert CANARY not in cp.render_for_model(pack, "nonce")
    assert CANARY not in cp.render_owner_view(pack)


def test_canary_lives_only_in_the_ritual_tables_and_not_in_audit_or_memories(svc, conn):
    seed(svc)
    svc.rel.forget_person("nobody")
    hits = set()
    for (t,) in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall():
        for r in conn.execute(f'SELECT * FROM "{t}"').fetchall():
            if CANARY in " ".join(str(v) for v in tuple(r)):
                hits.add(t)
    assert hits and all(t.startswith(("rel_", "rit_")) for t in hits), hits
    assert not hits & {"audit_log", "memories", "messages", "settings", "model_audit", "briefings"}


def test_registry_has_exactly_the_four_safe_ritual_tools_with_expected_tiers():
    reg = build_registry()
    names = [n for n in reg.names() if n.startswith("rituals") and reg.get(n).spec.model_callable]
    assert names == ["rituals.add_decision", "rituals.due", "rituals.evening", "rituals.week_review"]
    # the user's evening answers are proposed by the loop's evening path only; the model never sees this tool
    owner_only = [n for n in reg.names() if n.startswith("rituals") and not reg.get(n).spec.model_callable]
    # the user's own "log a decision: X" (CONFIRM, one yes) and its follow-up details (LOW, local)
    assert owner_only == ["rituals.decision_details", "rituals.evening_answer", "rituals.log_decision"]
    assert reg.get("rituals.evening_answer").spec.tier is RiskTier.CONFIRM
    assert reg.get("rituals.log_decision").spec.tier is RiskTier.CONFIRM
    assert reg.get("rituals.decision_details").spec.tier is RiskTier.LOW
    tiers = {n: reg.get(n).spec.tier for n in names}
    assert tiers == {
        "rituals.add_decision": RiskTier.CONFIRM,
        "rituals.due": RiskTier.READ,
        "rituals.evening": RiskTier.READ,
        "rituals.week_review": RiskTier.READ,
    }


def test_no_tool_source_file_can_touch_relationship_data():
    for f in TOOLS_DIR.glob("*.py"):
        text = f.read_text()
        assert not re.search(r"rel_(people|dates|prefs|appreciations|moments|ifthen)", text), f
        assert "rituals.relationships" not in text and "service.rel" not in text and ".rel." not in text, f


async def test_running_every_ritual_tool_never_reads_a_relationship_table(svc, conn):
    seed(svc)
    reads = []

    def auth(action, arg1, arg2, dbname, source):
        if action == sqlite3.SQLITE_READ and arg1 and arg1.startswith("rel_"):
            reads.append(arg1)
        return sqlite3.SQLITE_OK

    reg = build_registry()
    env = ToolEnv(memory=SimpleNamespace(conn=conn))
    env.rituals = svc
    ctx = Ctx(turn_id=uuid4(), idempotency_key="k", tainted=False, env=env)
    conn.set_authorizer(auth)
    try:
        outs = []
        for name in ("rituals.week_review", "rituals.due"):
            t = reg.get(name)
            outs.append(await t.run(t.spec.args_model(), ctx))
        t = reg.get("rituals.add_decision")
        outs.append(
            await t.run(
                t.spec.args_model(decision="x", options=["a"], confidence=60, check_back_date="2027-01-10"),
                ctx,
            )
        )
    finally:
        conn.set_authorizer(None)
    assert reads == []
    assert CANARY not in " ".join(o.model_dump_json() for o in outs)


def test_no_model_callable_tool_argument_model_names_a_person_or_relationship_item():
    reg = build_registry()
    for name in reg.names():
        t = reg.get(name)
        if t.spec.source == "rituals":
            fields = set(t.spec.args_model.model_fields)
            assert not fields & {"person", "name", "nickname", "partner", "relationship"}, name
