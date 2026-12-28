import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from personal_assistant.adapters.base import SourceUnavailable
from personal_assistant.adapters.breaker import CircuitBreaker, guard
from personal_assistant.adapters.ops import OpsServiceImpl
from personal_assistant.app import create_app
from personal_assistant.tools.base import ToolEnv

from .helpers import FakeModel, call_chunks, collect, make_runtime, text_chunks
from .test_api_auth import ORIGIN, login

pytestmark = pytest.mark.anyio


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class Flaky:
    def __init__(self):
        self.calls = 0
        self.fail = True
        self.mode = "down"
        self.delay = 0.0

    async def tasks(self, limit=20):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.fail:
            if self.mode == "client":
                raise SourceUnavailable("app returned 422 bad")
            raise SourceUnavailable("the app is not reachable")
        return [{"id": 1, "title": "t"}]

    def schema_version(self):
        return 2


async def _until(cond, seconds: float = 5.0) -> None:
    end = asyncio.get_running_loop().time() + seconds
    while not cond():
        assert asyncio.get_running_loop().time() < end, "condition never became true"
        await asyncio.sleep(0.01)


async def test_breaker_opens_backs_off_and_recovers():
    clk = Clock()
    f = Flaky()
    g = guard(f, "business_hub", burst_s=0, clock=clk)
    for _ in range(3):
        with pytest.raises(SourceUnavailable, match="not reachable"):
            await g.tasks()
    assert f.calls == 3 and g.breaker.state() == "open"
    with pytest.raises(SourceUnavailable, match=r"^business-hub is not reachable right now$"):
        await g.tasks()
    assert f.calls == 3  # no call went out
    clk.t += 16
    assert g.breaker.state() == "half_open"
    with pytest.raises(SourceUnavailable, match="not reachable"):  # the probe fails: window doubles
        await g.tasks()
    assert g.breaker.snapshot()["retry_in_s"] in (29, 30)
    clk.t += 31
    f.fail = False
    assert await g.tasks() == [{"id": 1, "title": "t"}]
    assert {k: v for k, v in g.breaker.snapshot().items() if k != "write"} == {
        "state": "closed",
        "failures": 0,
        "retry_in_s": 0,
    }


async def test_backoff_is_capped():
    clk = Clock()
    f = Flaky()
    g = guard(f, "momentum", burst_s=0, clock=clk, base_s=100, max_s=300)
    for _ in range(3):
        with pytest.raises(SourceUnavailable):
            await g.tasks()
    for _ in range(4):
        clk.t += 1000
        with pytest.raises(SourceUnavailable):
            await g.tasks()
    assert g.breaker.snapshot()["retry_in_s"] <= 300


async def test_client_errors_do_not_trip_the_breaker():
    f = Flaky()
    f.mode = "client"
    g = guard(f, "momentum", burst_s=0, clock=Clock())
    for _ in range(6):
        with pytest.raises(SourceUnavailable, match="422"):
            await g.tasks()
    assert g.breaker.state() == "closed" and f.calls == 6


async def test_sync_attributes_pass_through_and_half_open_allows_one_probe():
    clk = Clock()
    f = Flaky()
    g = guard(f, "momentum", burst_s=0, clock=clk)
    assert g.schema_version() == 2
    for _ in range(3):
        with pytest.raises(SourceUnavailable):
            await g.tasks()
    clk.t += 16

    f.fail = False
    f.delay = 0.05
    probe = asyncio.create_task(g.tasks())
    await asyncio.sleep(0.01)
    with pytest.raises(SourceUnavailable, match="not reachable right now"):  # one probe at a time
        await g.tasks()
    assert await probe
    assert g.breaker.state() == "closed"


def test_breaker_http_errors_count():
    from personal_assistant.adapters.breaker import counts_as_failure

    assert counts_as_failure(httpx.ConnectError("x")) and counts_as_failure(TimeoutError())
    assert not counts_as_failure(ValueError("x"))


# ---- partial failure answer
async def test_down_source_gives_partial_answer_not_a_dead_end(tmp_path):
    class DownFH:
        async def summary(self):
            raise SourceUnavailable("the app is not reachable")

    class Mom:
        async def tasks(self, limit=20):
            return [{"id": 1, "title": "Send invoice", "due_date": None}]

    model = FakeModel(
        call_chunks("business_hub__summary", ["{}"]),
        call_chunks("momentum__tasks", ["{}"], cid="c2"),
        text_chunks("business-hub is down; you have 1 open task: Send invoice."),
    )
    rt = make_runtime(
        tmp_path, model, env=ToolEnv(business_hub=guard(DownFH(), "business_hub"), momentum=Mom())
    )
    evs = await collect(rt, "how is the pipeline and what tasks are open?")
    results = [e for e in evs if e.type == "tool_result"]
    assert [r.ok for r in results] == [False, True]
    assert results[0].summary == "Business-hub is not reachable right now."
    # the model was told, in the tool result, which source failed
    assert "Business-hub is not reachable right now." in str(model.requests[1]["messages"])
    assert "business-hub is down" in "".join(e.text for e in evs if e.type == "text_delta")


async def test_ops_cards_degrade_per_source_with_breaker(tmp_path):
    clk = Clock()

    class Mom:
        async def tasks(self, limit=8):
            return [{"title": "A", "due_date": None, "next_action": None}]

        async def time_blocks_today(self):
            return []

        async def proposals(self):
            return []

        async def goals(self):
            return []

        async def reminders(self):
            return []

    class FHdown:
        async def summary(self):
            raise ConnectionError("refused")

        async def applications(self, limit=50):
            raise ConnectionError("refused")

    fh = guard(FHdown(), "business_hub", burst_s=0, clock=clk)
    rt = make_runtime(tmp_path, None, env=ToolEnv(momentum=Mom(), business_hub=fh))
    ops = OpsServiceImpl(rt.env, rt.conn, rt.settings, cache_ttl_s=0)
    snap = await ops.snapshot()
    by = {c.id: c for c in snap.cards}
    assert by["today"].state == "ok" and by["pipeline"].state == "unavailable"


# ---- ops cache
async def test_ops_snapshot_cache_and_refresh(tmp_path):
    clk = Clock()
    calls = {"n": 0}

    class Mom:
        async def tasks(self, limit=8):
            calls["n"] += 1
            return []

        async def time_blocks_today(self):
            return []

        async def proposals(self):
            return []

        async def goals(self):
            return []

        async def reminders(self):
            return []

    rt = make_runtime(tmp_path, None, env=ToolEnv(momentum=Mom()))
    ops = OpsServiceImpl(rt.env, rt.conn, rt.settings, cache_ttl_s=15, clock=clk)
    await ops.snapshot()
    await ops.snapshot()
    assert calls["n"] == 1
    await ops.snapshot(refresh=True)
    assert calls["n"] == 2
    clk.t += 16
    await ops.snapshot()
    assert calls["n"] == 3


# ---- queue visibility
async def test_queue_status_shows_current_and_waiting(tmp_path):
    gate = asyncio.Event()

    def slow(req):
        async def gen():
            await gate.wait()
            yield b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
            yield b"data: [DONE]\n\n"

        return httpx.Response(200, content=gen(), headers={"content-type": "text/event-stream"})

    rt = make_runtime(tmp_path, FakeModel(slow, text_chunks("second")))
    q0 = rt.assistant.queue_status()
    assert q0["busy"] is False and q0["waiting"] == 0 and q0["current"] is None
    t1 = asyncio.create_task(collect(rt, "first question please", cid="a"))
    await _until(lambda: rt.assistant.queue_status()["current"] is not None)
    t2 = asyncio.create_task(collect(rt, "second question please", cid="b"))
    await _until(lambda: rt.assistant.queue_status()["waiting"] == 1)
    q = rt.assistant.queue_status()
    assert q["busy"] is True and q["waiting"] == 1 and q["current"]["conversation_id"] == "a"
    gate.set()
    evs2 = await asyncio.wait_for(t2, 5)
    await t1
    assert any(e.type == "thinking" and e.queued for e in evs2)
    q2 = rt.assistant.queue_status()
    assert q2["busy"] is False and q2["waiting"] == 0 and q2["current"] is None


async def test_queue_counter_survives_cancellation(tmp_path):
    def hang(req):
        async def gen():
            await asyncio.sleep(30)
            yield b"data: [DONE]\n\n"

        return httpx.Response(200, content=gen(), headers={"content-type": "text/event-stream"})

    rt = make_runtime(tmp_path, FakeModel(hang))
    t1 = asyncio.create_task(collect(rt, "will hang for a long while", cid="a"))
    await _until(lambda: rt.assistant.queue_status()["current"] is not None)
    t2 = asyncio.create_task(collect(rt, "waiting behind it okay", cid="b"))
    await _until(lambda: rt.assistant.queue_status()["waiting"] == 1)
    assert rt.assistant.queue_status()["waiting"] == 1
    t2.cancel()
    t1.cancel()
    await asyncio.gather(t1, t2, return_exceptions=True)
    await _until(lambda: rt.assistant.queue_status()["waiting"] == 0)
    assert rt.assistant.queue_status()["waiting"] == 0


def test_queue_endpoint(tmp_path):
    rt = make_runtime(tmp_path, None, env=ToolEnv(momentum=object()))
    rt.env.breakers["momentum"] = CircuitBreaker("momentum")
    app = create_app(rt.services, runtime=rt, auth=True)
    c = TestClient(app, base_url=ORIGIN)
    login(c)
    r = c.get("/api/v1/queue").json()
    assert set(r) == {"busy", "waiting", "current", "model", "sources"}
    assert r["sources"]["momentum"] == {"state": "closed", "failures": 0, "retry_in_s": 0}


async def test_one_call_hitting_a_down_app_several_times_does_not_open_the_breaker():
    class Down:
        async def tasks(self):
            raise SourceUnavailable("the app is not reachable")

    g = guard(Down(), "momentum")
    for _ in range(5):  # a burst inside one second counts as one failure
        with pytest.raises(SourceUnavailable, match="^the app is not reachable$"):
            await g.tasks()
    assert g.breaker.state() == "closed" and g.breaker.failures == 1


def test_plain_reasons_and_enums_are_speakable():
    from personal_assistant.adapters.base import plain_enum, plain_reason

    assert (
        plain_reason("database file not found", "momentum")
        == "Momentum's data file was not found. Is it installed?"
    )
    assert plain_reason("momentum did not accept the task", "momentum") == "Momentum did not accept the task."
    assert (
        plain_reason("business-hub is not reachable right now", "business-hub")
        == "Business-hub is not reachable right now."
    )
    assert [plain_enum(x) for x in ("on_track", "behind", "target_met", "met")] == [
        "on track", "behind", "target met", "target met"]  # fmt: skip


class _Flaky2:
    def __init__(self):
        self.calls = 0
        self.mode = "timeout"

    async def tasks(self):
        raise SourceUnavailable("the app is not reachable")

    async def add_task(self, title):
        self.calls += 1
        if self.mode == "timeout":
            raise SourceUnavailable("the app did not answer in time")
        if self.mode == "401":
            raise SourceUnavailable("token rejected (401)")
        return {"id": 1}


async def test_write_timeouts_do_not_open_the_read_breaker_and_reads_do_not_open_the_write_breaker():
    f = _Flaky2()
    g = guard(f, "momentum", burst_s=0)
    for i in range(4):
        with pytest.raises(SourceUnavailable):
            await g.add_task(f"t{i}")  # slow writes, different titles: slow is not down
    assert g.breaker.state() == "closed" and g.write_breaker.state() == "closed"
    for _ in range(3):
        with pytest.raises(SourceUnavailable):
            await g.tasks()
    assert g.breaker.state() == "open" and g.write_breaker.state() == "closed"
    assert g.breaker.snapshot()["write"]["state"] == "closed"


async def test_a_write_with_an_unknown_outcome_is_never_repeated():
    f = _Flaky2()
    g = guard(f, "momentum", burst_s=0)
    with pytest.raises(SourceUnavailable, match="did not answer"):
        await g.add_task("call Bob")
    f.mode = "ok"
    with pytest.raises(SourceUnavailable, match="did not confirm that earlier request"):
        await g.add_task("call Bob")  # the model retrying: refused, the first may have gone through
    assert f.calls == 1
    assert await g.add_task("a different task") == {"id": 1}


async def test_rejected_token_is_not_an_outage():
    f = _Flaky2()
    f.mode = "401"
    g = guard(f, "momentum", burst_s=0)
    for i in range(5):
        with pytest.raises(SourceUnavailable):
            await g.add_task(f"t{i}")
    assert g.write_breaker.state() == "closed"
