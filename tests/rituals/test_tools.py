# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
from types import SimpleNamespace
from uuid import uuid4

import pytest
from pydantic import ValidationError

from personal_assistant.contracts.tools import DataClass
from personal_assistant.tools.base import Ctx, ToolEnv
from personal_assistant.tools.definitions import build_registry

pytestmark = pytest.mark.anyio


@pytest.fixture
def ctx(svc, conn):
    env = ToolEnv(memory=SimpleNamespace(conn=conn))
    env.rituals = svc
    return Ctx(turn_id=uuid4(), idempotency_key="k", tainted=False, env=env)


def tool(name):
    return build_registry().get(name)


async def test_add_decision_stores_a_model_origin_row_in_a_safe_category(ctx, svc):
    t = tool("rituals.add_decision")
    res = await t.run(
        t.spec.args_model(
            decision="Pick vendor A",
            options=["A", "B"],
            confidence=65,
            check_back_date="2027-01-12",
            category="startup",
        ),
        ctx,
    )
    assert res.ok
    row = svc.conn.execute("SELECT * FROM rit_decisions").fetchone()
    assert row["origin"] == "model" and row["category"] == "startup" and row["confidence"] == 65


async def test_add_decision_cannot_pick_private_categories(ctx):
    t = tool("rituals.add_decision")
    for cat in ("relationship", "health", "finance"):
        with pytest.raises(ValidationError):
            t.spec.args_model(
                decision="x", options=["a"], confidence=60, check_back_date="2027-01-12", category=cat
            )


async def test_add_decision_failure_is_a_clean_result(ctx):
    t = tool("rituals.add_decision")
    res = await t.run(
        t.spec.args_model(decision="x", options=["a"], confidence=60, check_back_date="2020-01-01"), ctx
    )
    assert res.ok is False and "check" in res.summary.lower()


async def test_week_review_and_due_tools_are_general_and_safe(ctx, svc, clock):
    svc.week.answer("worked", "public win")
    svc.week.answer("drained", "PRIVATE-TEXT", category="relationship")
    svc.decisions.add_decision("Public decision", ["a"], 60, "2026-12-22")
    svc.decisions.add_decision("Secret move", ["a"], 60, "2026-12-22", category="health")
    wr, due = tool("rituals.week_review"), tool("rituals.due")
    assert wr.spec.data_class == DataClass.GENERAL and due.spec.data_class == DataClass.GENERAL
    a = await wr.run(wr.spec.args_model(), ctx)
    b = await due.run(due.spec.args_model(), ctx)
    assert a.ok and b.ok
    assert "public win" in a.model_dump_json() and "PRIVATE-TEXT" not in a.model_dump_json()
    assert "Public decision" in b.model_dump_json() and "Secret move" not in b.model_dump_json()


async def test_tools_degrade_when_not_configured():
    ctx = Ctx(turn_id=uuid4(), idempotency_key="k", tainted=False, env=ToolEnv())
    t = tool("rituals.due")
    res = await t.run(t.spec.args_model(), ctx)
    assert res.ok is False
