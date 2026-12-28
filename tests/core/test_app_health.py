"""`pa status` / `pa doctor` prefer a sibling's /api/health and fall back to the plain page probe (fake transports only)."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from personal_assistant.adapters.base import SourceCfg
from personal_assistant.adapters.health import probe
from personal_assistant.agent import doctor
from personal_assistant.agent import status as st

CFG = SourceCfg("vitalis", "http://127.0.0.1:8766")


def transport(routes, seen=None):
    def handler(req: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(req.url.path)
        r = routes.get(req.url.path)
        if r is None:
            raise httpx.ConnectError("refused")
        return r if isinstance(r, httpx.Response) else r(req)

    return httpx.MockTransport(handler)


def test_health_ok_is_preferred_and_the_page_is_not_fetched():
    seen: list[str] = []
    t = transport({"/api/health": httpx.Response(200, json={"status": "ok", "db": "ok"})}, seen)
    h = probe(CFG, t)
    assert (h.state, h.via, h.up) == ("ok", "health", True)
    assert seen == ["/api/health"]


@pytest.mark.parametrize(
    "resp",
    [
        httpx.Response(503, json={"status": "degraded", "db": "unreachable"}),
        httpx.Response(200, json={"status": "degraded"}),
    ],
)
def test_degraded_health_is_up_but_unhealthy(resp):
    h = probe(CFG, transport({"/api/health": resp}))
    assert (h.state, h.via, h.up) == ("degraded", "health", True)


@pytest.mark.parametrize(
    "health",
    [
        httpx.Response(404, text="nope"),
        httpx.Response(200, text="<html>spa</html>", headers={"content-type": "text/html"}),
        httpx.Response(200, json=["not", "a", "dict"]),
        httpx.Response(200, json={"no": "status"}),
        httpx.Response(200, content=b"{broken", headers={"content-type": "application/json"}),
    ],
)
def test_no_usable_health_endpoint_falls_back_to_the_page(health):
    seen: list[str] = []
    t = transport({"/api/health": health, "/": httpx.Response(200, text="hi")}, seen)
    h = probe(CFG, t)
    assert (h.state, h.via) == ("reachable", "root")
    assert seen == ["/api/health", "/"]


def test_a_non_ok_page_still_counts_as_reachable_like_before():
    t = transport(
        {"/api/health": httpx.Response(404), "/": httpx.Response(302, headers={"location": "/login"})}
    )
    assert probe(CFG, t).state == "reachable"


def test_nothing_answering_is_down_and_never_raises():
    assert probe(CFG, transport({})).state == "down"
    assert probe(CFG, transport({})).up is False


def test_health_timeout_falls_back_to_the_page():
    def slow(req):
        if req.url.path == "/api/health":
            raise httpx.ReadTimeout("slow")
        return httpx.Response(200)

    assert probe(CFG, httpx.MockTransport(slow)).state == "reachable"


def test_status_rows_report_degraded_apps_and_keep_the_old_shape():
    base = {"web": {"up": True, "detail": "x"}}
    good = st.build({**base, "apps": {"momentum": "ok", "vitalis": "reachable"}})
    assert next(r for r in good if r.label == "apps").level == "ok"
    sick = next(
        r
        for r in st.build({**base, "apps": {"momentum": "ok", "vitalis": "degraded", "wellbeing": "down"}})
        if r.label == "apps"
    )
    assert (
        sick.level == "warn"
        and "vitalis" in sick.text
        and "wellbeing" in sick.text
        and "health check" in sick.text
    )
    old = next(
        r for r in st.build({**base, "apps": {"momentum": True, "vitalis": False}}) if r.label == "apps"
    )
    assert old.level == "warn" and "down: vitalis" in old.text  # the previous bool shape still renders


def test_status_gather_uses_the_probe(monkeypatch):
    from personal_assistant.adapters import health

    monkeypatch.setattr(health, "probe", lambda cfg, transport=None: health.Health("ok", "health"))
    assert set(st._apps().values()) == {"ok"} and "vitalis" in st._apps()


def test_doctor_rows(monkeypatch):
    from personal_assistant.adapters import health

    monkeypatch.delenv("PA_DOCTOR_SANDBOX")  # the probe is faked below: no port is reached

    states = {
        "momentum": "ok",
        "vitalis": "degraded",
        "business_hub": "reachable",
        "focus_shield": "down",
        "wellbeing": "ok",
        "daybook": "ok",
    }
    monkeypatch.setattr(health, "probe", lambda cfg, transport=None: health.Health(states[cfg.name], "x"))
    rows = {r["name"]: r for r in doctor.check_app_health()}
    assert rows["momentum health"]["status"] == "ok"
    assert rows["vitalis health"]["status"] == "warn" and "degraded" in rows["vitalis health"]["detail"]
    assert (
        rows["business_hub health"]["status"] == "ok"
        and "no /api/health" in rows["business_hub health"]["detail"]
    )
    assert (
        rows["focus_shield health"]["status"] == "warn"
        and "not reachable" in rows["focus_shield health"]["detail"]
    )


def test_run_doctor_adds_app_rows_only_when_asked(home=None):
    t = transport({"/api/health": httpx.Response(200, json={"status": "ok"})})
    with_apps = asyncio.run(doctor.run_doctor(sources=False, apps=True, app_transport=t))
    assert sum(1 for r in with_apps if r["name"].endswith(" health")) == 6  # daybook
    without = asyncio.run(doctor.run_doctor(sources=False))
    assert not [r for r in without if r["name"].endswith(" health")]


def test_an_ok_boolean_health_body_is_read_as_health():
    # daybook answers {"ok": true, "app": "daybook", ...} without a "status" key
    assert (
        probe(CFG, transport({"/api/health": httpx.Response(200, json={"ok": True, "app": "daybook"})})).state
        == "ok"
    )
    assert probe(CFG, transport({"/api/health": httpx.Response(200, json={"ok": False})})).state == "degraded"
