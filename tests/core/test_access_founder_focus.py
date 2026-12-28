from uuid import uuid4

import httpx
import pytest

from personal_assistant.adapters.base import SourceCfg, SourceUnavailable
from personal_assistant.adapters.business_hub import BusinessHubAdapter
from personal_assistant.adapters.focus_shield import FocusShieldAdapter
from personal_assistant.contracts.tools import DataClass, RiskTier
from personal_assistant.tools.base import Ctx, ToolEnv
from personal_assistant.tools.definitions import build_registry

pytestmark = pytest.mark.anyio
REG = build_registry()
SETTINGS = (
    '<select name="notify_via" aria-label="Notify via"><option value="desktop" {d}>x</option>'
    '<option value="assistant" {a}>y</option></select>'
)


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def fh(handler, home):
    cfg = SourceCfg.default("business_hub")
    tok = home / "tok"
    tok.write_text("secret")
    tok.chmod(0o600)
    cfg.write_token_file = tok
    return BusinessHubAdapter(cfg, transport=httpx.MockTransport(handler))


def fg(html, status=200):
    return FocusShieldAdapter(
        SourceCfg.default("focus_shield"),
        transport=httpx.MockTransport(lambda r: httpx.Response(status, text=html)),
    )


def ctx(**env):
    return Ctx(turn_id=uuid4(), idempotency_key="k", tainted=False, env=ToolEnv(**env))


def test_tiers_are_read_only():
    for n in ("business_hub.pipeline", "business_hub.deadlines", "focus_shield.notify_via"):
        assert REG.get(n).spec.tier == RiskTier.READ
    assert REG.get("business_hub.pipeline").spec.data_class == DataClass.BUSINESS


async def test_pipeline_and_deadlines_use_get_with_bearer(home):
    seen = []

    def h(req):
        seen.append((req.method, req.url.path, req.headers["authorization"]))
        if req.url.path.endswith("/pipeline"):
            return httpx.Response(
                200,
                json={
                    "stages": {"lead": 2},
                    "open_deals": 2,
                    "outreach": {"done": 3, "target": 5},
                    "followups_due": 1,
                    "stale_deals": 0,
                    "deadlines_14d": 1,
                },
            )
        return httpx.Response(
            200,
            json={
                "deadlines": [
                    {
                        "application_id": 1,
                        "program": "Fellowship",
                        "due": "2026-12-20",
                        "days_left": -1,
                        "overdue": True,
                    }
                ]
            },
        )

    a = fh(h, home)
    res = await REG.get("business_hub.pipeline").run({}, ctx(business_hub=a))
    assert res.ok and "2 open deals" in res.summary and "outreach 3 of 5" in res.summary
    res = await REG.get("business_hub.deadlines").run({}, ctx(business_hub=a))
    assert res.ok and "Fellowship (overdue by 1 d)" in res.summary and "1 overdue" in res.summary
    assert [s[:2] for s in seen] == [
        ("GET", "/api/assistant/v1/pipeline"),
        ("GET", "/api/assistant/v1/deadlines"),
    ]
    assert all(s[2] == "Bearer secret" for s in seen)


async def test_founder_app_down_is_a_clean_failure(home):
    a = fh(lambda r: httpx.Response(503, json={}), home)
    with pytest.raises(SourceUnavailable):
        await a.pipeline()


async def test_notify_via_parsed():
    assert await fg(SETTINGS.format(d="selected", a="")).notify_via() == "desktop"
    assert await fg(SETTINGS.format(d="", a="selected")).notify_via() == "assistant"


@pytest.mark.parametrize(
    "html,status", [("<p>no select</p>", 200), (SETTINGS.format(d="", a=""), 200), ("", 500)]
)
async def test_notify_via_unreadable_raises(html, status):
    with pytest.raises(SourceUnavailable):
        await fg(html, status).notify_via()


async def test_notify_tool_summary():
    res = await REG.get("focus_shield.notify_via").run(
        {}, ctx(focus_shield=fg(SETTINGS.format(d="", a="selected")))
    )
    assert res.ok and res.data == {"notify_via": "assistant"} and "announces" in res.summary
