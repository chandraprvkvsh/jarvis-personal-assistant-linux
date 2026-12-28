# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
"""D-E5-6: the digest reaches the bound rituals service with a datetime, errors are named (never swallowed silently),
and the app, the digest, `pa rituals` and advice share ONE service."""

from __future__ import annotations

import logging
from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest

import personal_assistant.rituals as rituals_pkg
from personal_assistant.data.db import connect
from personal_assistant.proactive import view
from personal_assistant.proactive.digest import build_digest
from personal_assistant.proactive.sources import gather
from personal_assistant.rituals.service import RitualsService

pytestmark = pytest.mark.anyio
TZ = ZoneInfo("Europe/Berlin")
NOW = datetime(2026, 12, 24, 10, 0, tzinfo=TZ)
SECRET = "CANARY_DECISION_9e1"  # secret-scan: allow


def _svc(tmp_path, clock=lambda: NOW):
    svc = RitualsService(connect(tmp_path / "r.db"), clock=clock, tz=TZ)
    svc.settings.update({"weekly_review_enabled": False})
    return svc


async def test_a_due_decision_reaches_the_digest_sources(tmp_path):
    svc = _svc(tmp_path)
    svc.decisions.add_decision("Raise the seed round now", ["now", "later"], 60, "2026-12-24")
    rituals_pkg.bind(svc)
    src = await gather(SimpleNamespace(), NOW.timestamp(), TZ, conn=svc.conn)
    assert src.rituals and src.rituals[0].kind == "decision.review"
    assert "rituals" not in src.skipped


async def test_log_a_decision_then_the_digest_text_names_the_checkback(tmp_path):
    svc = _svc(tmp_path)
    rituals_pkg.bind(svc)
    svc.decisions.add_decision("Raise the seed round now", ["now", "later"], 60, "2026-12-24")
    src = await gather(SimpleNamespace(), NOW.timestamp(), TZ, conn=svc.conn)
    d = build_digest(NOW.timestamp(), src)
    assert "rituals" in [n for n, _ in d.sections]
    assert "seed round" in d.text or "check-back" in d.text


async def test_preview_does_not_use_up_the_prompt(tmp_path):
    svc = _svc(tmp_path)
    rituals_pkg.bind(svc)
    svc.decisions.add_decision("Raise the seed round now", ["now", "later"], 60, "2026-12-24")
    src = await gather(SimpleNamespace(), NOW.timestamp(), TZ, conn=svc.conn, mark=False)
    assert src.rituals
    assert [p.kind for p in svc.due_today(NOW)] == ["decision.review"]  # still deliverable once


async def test_not_bound_is_a_named_skip(tmp_path):
    rituals_pkg.bind(None)
    src = await gather(SimpleNamespace(), NOW.timestamp(), TZ)
    assert src.rituals is None and src.skipped.get("rituals") == "not_bound"


async def test_an_error_is_logged_in_one_line_without_content_and_named(tmp_path, caplog):
    class Broken:
        def due_today(self, now=None, **_kw):
            raise RuntimeError(SECRET)

    rituals_pkg.bind(Broken())  # type: ignore[arg-type]
    with caplog.at_level(logging.WARNING):
        src = await gather(SimpleNamespace(), NOW.timestamp(), TZ)
    assert src.rituals is None and src.skipped.get("rituals") == "error"
    lines = [r.getMessage() for r in caplog.records if "rituals" in r.getMessage()]
    assert len(lines) == 1 and SECRET not in lines[0] and "\n" not in lines[0]
    assert SECRET not in caplog.text
    d = build_digest(NOW.timestamp(), src)
    assert dict(d.skipped).get("rituals") == "error"
    assert view.digest_json(d)["skipped"] == {"rituals": "error"}


async def test_app_startup_binds_one_service_shared_by_api_tools_digest_and_advice(tmp_path, monkeypatch):
    from personal_assistant import paths
    from personal_assistant.agent import services
    from personal_assistant.agent.services import build_runtime
    from personal_assistant.app import create_app
    from personal_assistant.contracts.fakes import FakeIngestService, FakeOpsService
    from personal_assistant.tools.base import ToolEnv

    monkeypatch.setattr(services, "load_llm_config", lambda *a, **k: None)
    monkeypatch.setattr(paths, "state_dir", lambda: tmp_path / "state")
    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path / "data")
    rt = build_runtime(db_path=tmp_path / "a.db", env=ToolEnv(), llm=None, ops=FakeOpsService(),
                       ingest=FakeIngestService())  # fmt: skip
    rituals_pkg.bind(None)
    app = create_app(services=rt.services, runtime=rt, auth=False)
    svc = rituals_pkg.bound()
    assert isinstance(svc, RitualsService)
    assert app.state.rituals is svc and rt.env.rituals is svc
    from personal_assistant.agent import advise

    got = advise.advice_sources(rt.env, rt.assistant.settings, rt.assistant.memory, rt.assistant.profile)
    assert "rituals" in got
    st = view.status(rt.conn)
    assert st["rituals_bound"] is True
