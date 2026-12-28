import pytest

from personal_assistant.adapters.ops import OpsServiceImpl
from personal_assistant.agent import doctor, status
from personal_assistant.tools.base import ToolEnv

from .balance_fakes import FakePlanner
from .helpers import make_runtime

pytestmark = pytest.mark.anyio


async def test_doctor_row_ok_and_unavailable(monkeypatch):
    monkeypatch.delenv("PA_DOCTOR_SANDBOX")  # fake transport below: no port is reached
    ok = await doctor.check_balance(FakePlanner().transport())
    assert ok["status"] == "ok" and "6 measures" in ok["detail"]
    bad = await doctor.check_balance(FakePlanner(status=404).transport())
    assert (
        bad["status"] == "warn"
        and bad["detail"].startswith("unavailable: ")
        and "no Balance feature" in bad["detail"]
    )


def test_status_row_shows_availability_and_the_reason():
    rows = status.build({"balance": {"available": True, "detail": "available, 3 measures tracked"}})
    assert [(r.label, r.level) for r in rows if r.label == "balance"] == [("balance", "ok")]
    rows = status.build({"balance": {"available": False, "reason": "the planner is not reachable right now"}})
    r = next(r for r in rows if r.label == "balance")
    assert r.level == "warn" and r.text == "unavailable: the planner is not reachable right now" and r.fix
    assert not [r for r in status.build({}) if r.label == "balance"]  # unchanged when not probed


async def test_local_ops_card_shows_all_counts_and_unavailable_reason(tmp_path):
    rt = make_runtime(tmp_path, None, env=ToolEnv(balance=FakePlanner().adapter()))
    ops = OpsServiceImpl(rt.env, rt.conn, rt.settings)
    card = next(c for c in (await ops.snapshot()).cards if c.id == "balance")
    vals = {i.label: i.value for i in card.items}
    assert (
        card.state == "ok" and vals["Relationship time"] == "1 of 2" and vals["Exercise sessions"] == "0 of 3"
    )
    rt.env.balance = FakePlanner(status=404).adapter()
    card = next(c for c in (await ops.snapshot(refresh=True)).cards if c.id == "balance")
    assert card.state in {"unavailable", "stale"} and card.reason
    plain = OpsServiceImpl(ToolEnv(), rt.conn, rt.settings)
    assert "balance" not in [c.id for c in (await plain.snapshot()).cards]
