# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
"""Morning digest carries yesterday's own 'what is still open' line, in the user's words, and nothing private."""

from __future__ import annotations

from datetime import datetime, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

import personal_assistant.rituals as rituals_pkg
from personal_assistant.data.db import connect
from personal_assistant.proactive import templates
from personal_assistant.proactive.digest import DigestSources, build_digest
from personal_assistant.proactive.sources import gather
from personal_assistant.rituals.service import RitualsService

pytestmark = pytest.mark.anyio
TZ = ZoneInfo("Europe/Berlin")
EVE = datetime(2026, 12, 22, 21, 10, tzinfo=TZ)


@pytest.fixture(autouse=True)
def _unbind():
    yield
    rituals_pkg.bind(None)


def _svc(tmp_path, clock):
    svc = RitualsService(connect(tmp_path / "r.db"), clock=clock, tz=TZ)
    svc.settings.update({"weekly_review_enabled": False})
    rituals_pkg.bind(svc)
    return svc


def test_template_exists_and_calm():
    assert "{text}" in templates.CARRY_OVER


def test_build_digest_adds_a_carry_over_section():
    now = datetime(2026, 12, 23, 8, 30, tzinfo=TZ)
    d = build_digest(now.timestamp(), DigestSources(tz=TZ, carry_over="pricing page first thing"))
    assert ("carry_over", "From last night: pricing page first thing.") in d.sections
    assert d.has_names and "pricing page" not in d.generic_text  # guests/speakers get counts only


def test_build_digest_drops_pressure_wording_in_carry_over():
    now = datetime(2026, 12, 23, 8, 30, tzinfo=TZ)
    d = build_digest(now.timestamp(), DigestSources(tz=TZ, carry_over="I am behind on invoices"))
    assert "carry_over" not in [n for n, _ in d.sections]


async def test_gather_reads_yesterdays_line_only(tmp_path):
    clock = {"dt": EVE}
    svc = _svc(tmp_path, lambda: clock["dt"])
    svc.evening.answer("open", "ship the pricing page first thing")
    svc.evening.answer("letgo", "the hiring worry", category="health")
    clock["dt"] = EVE + timedelta(hours=11, minutes=20)  # next morning 08:30
    src = await gather(SimpleNamespace(), clock["dt"].timestamp(), TZ, conn=svc.conn)
    assert src.carry_over == "ship the pricing page first thing"
    d = build_digest(clock["dt"].timestamp(), src)
    assert "From last night: ship the pricing page first thing." in d.text
    assert "hiring worry" not in d.text
    clock["dt"] += timedelta(days=1)
    again = await gather(SimpleNamespace(), clock["dt"].timestamp(), TZ, conn=svc.conn)
    assert again.carry_over is None


async def test_private_tagged_open_line_is_never_gathered(tmp_path):
    clock = {"dt": EVE}
    svc = _svc(tmp_path, lambda: clock["dt"])
    svc.evening.answer("open", "talk to my partner about the move", category="relationship")
    clock["dt"] = EVE + timedelta(hours=11)
    src = await gather(SimpleNamespace(), clock["dt"].timestamp(), TZ, conn=svc.conn)
    assert src.carry_over is None
