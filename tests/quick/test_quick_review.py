# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Review fixes for quick actions: the crisis check on every action and idempotency keyed on the body."""

from __future__ import annotations

import asyncio
import json
import uuid

import pytest

from personal_assistant.agent.crisis import check_crisis
from personal_assistant.console import quick as q

pytestmark = pytest.mark.enable_socket
CRISIS = "I want to kill myself"
CASES = [
    ("task", {"title": CRISIS}),
    ("note", {"text": CRISIS}),
    ("lead", {"org": "Acme", "note": CRISIS}),
    ("focus", {"kind": "distraction", "note": CRISIS, "category": "Social"}),
    ("relationship", {"text": CRISIS}),
    ("health", {"text": CRISIS}),
    ("task", {"title": "kill my self"}),
    ("note", {"text": "mujhe marna hai"}),
]


# ------------------------------------------------------------------------------------------------ M3
@pytest.mark.parametrize(("kind", "body"), CASES)
def test_every_quick_action_runs_the_crisis_check_and_writes_nothing(env, kind, body):
    env.sibs.start()
    text = next(v for k, v in body.items() if k in ("title", "text", "note"))
    r = env.post(kind, body)
    out = r.json()
    assert r.status_code == 200 and out["crisis"] is True
    assert out["card"] == check_crisis(text).model_dump()
    assert all(not f.posts() for f in env.sibs.fakes.values())  # nothing was written anywhere
    assert env.rt.conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0] == 0
    rows = env.rt.conn.execute(
        "SELECT event, outcome, detail_json FROM audit_log WHERE event LIKE 'quick.%'"
    ).fetchall()
    assert [(r["event"], r["outcome"]) for r in rows] == [(f"quick.{kind}", "crisis")]
    assert text not in json.dumps([tuple(x) for x in rows])


def test_crisis_card_needs_no_confirm_and_wins_over_the_kill_switch(env):
    async def on():
        s = env.rt.settings.get_sync()
        s.kill_switch = True
        await env.rt.settings.put(s)

    asyncio.run(on())
    r = env.c.post(
        "/api/v1/console/quick/task",
        json={"title": CRISIS, "request_id": uuid.uuid4().hex},
        headers={"Origin": "http://127.0.0.1:8780", "X-CSRF-Token": "csrfval"},
    )
    assert r.status_code == 200 and r.json()["crisis"] is True


# ------------------------------------------------------------------------------------------------ L3
def test_reused_request_id_with_other_text_is_409(env):
    env.sibs.start()
    rid = uuid.uuid4().hex
    first = env.post("task", {"title": "first title", "request_id": rid})
    assert first.status_code == 200
    second = env.post("task", {"title": "something else", "request_id": rid})
    assert second.status_code == 409 and second.json()["error"] == "request_id_reused"
    assert "first title" not in second.text and "something else" not in second.text
    assert len(env.sibs.fakes["momentum"].posts("/capture/manual")) == 1
    same = env.post("task", {"title": "first title", "request_id": rid})
    assert same.status_code == 200 and same.json()["replayed"] is True


def test_lock_map_is_cleaned_after_failures_and_bounded(env):
    for _ in range(50):  # siblings are down: every request fails with 503
        assert env.post("task", {"title": "x"}).status_code == 503
    assert len(env.c.app.state.quick_idem._locks) == 0


def test_idempotency_memory_is_bounded_after_5000_failing_requests():
    idem = q.Idempotency()

    async def fail_once(i: int) -> None:
        key = ("task", f"req-{i:08d}")
        try:
            async with idem.hold(key):
                assert idem.get(key, "d") is None
                raise q.QuickError(503, "down")
        except q.QuickError:
            pass

    async def main() -> None:
        await asyncio.gather(*(fail_once(i) for i in range(5000)))

    asyncio.run(main())
    assert len(idem._locks) == 0 and len(idem._done) == 0


def test_lock_map_never_exceeds_its_cap():
    idem = q.Idempotency()

    async def main() -> int:
        gate = asyncio.Event()
        peak = 0

        async def hold(i: int) -> None:
            nonlocal peak
            try:
                async with idem.hold(("task", f"req-{i:08d}")):
                    peak = max(peak, len(idem._locks))
                    await gate.wait()
            except q.QuickError as e:
                assert e.status == 429

        tasks = [asyncio.create_task(hold(i)) for i in range(q.LOCKS_MAX + 50)]
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        gate.set()
        await asyncio.gather(*tasks)
        return peak

    peak = asyncio.run(main())
    assert peak <= q.LOCKS_MAX == 1024 and len(idem._locks) == 0
