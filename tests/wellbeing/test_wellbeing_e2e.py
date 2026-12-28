"""End-to-end: the assistant's chat path against a throwaway Project Wellbeing copy (scripts/wellbeing-test-stack/).

Skipped unless PA_WELLBEING_E2E=1 and the copy answers on PA_PORT_WELLBEING (28300). The copy uses a fake model and a
fake SearXNG (admin endpoints on 28390/28391), synthetic questions only. PA_WELLBEING_RECORD=1 also writes the raw event
streams to fixtures/ for the contract tests.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
from tests.core.helpers import FakeModel, collect, make_runtime
from tests.wellbeing.test_wellbeing_tools import Safety

from personal_assistant import ports
from personal_assistant.adapters.base import SourceCfg
from personal_assistant.adapters.breaker import guard
from personal_assistant.adapters.wellbeing import WellbeingAdapter
from personal_assistant.tools.base import ToolEnv

pytestmark = [
    pytest.mark.anyio,
    pytest.mark.enable_socket,  # loopback only: the copy (28300) and its fake backends (28390/28391)
    pytest.mark.allow_hosts(["127.0.0.1"]),
    pytest.mark.skipif(
        os.environ.get("PA_WELLBEING_E2E") != "1", reason="needs the suite-test-wellbeing copy"
    ),
]
FAKE_LLM = "http://127.0.0.1:28390"
FIX = Path(__file__).parent / "fixtures"

QUESTIONS = [
    "What does the research say about magnesium for sleep?",
    "What does the evidence say about cold showers and mood?",
    "Is there good evidence that journaling reduces anxiety?",
    "What does the science say about walking after meals?",
    "What does the research say about screen time before bed?",
    "Is there any evidence that breathing exercises lower stress?",
    "ask wellbeing how do I wind down after a long work day",
    "ask wellbeing what is a sensible weekly rest routine for a founder",
    "Ask Project Wellbeing: how can I stop checking email late at night?",
    "check with wellbeing about building a morning stretching habit",
    "ask wellbeing how do I keep energy steady through the afternoon",
    "What does the research say about short naps and focus?",
]


@pytest.fixture(autouse=True)
def _port(monkeypatch):
    monkeypatch.setenv("PA_PORT_WELLBEING", os.environ.get("PA_PORT_WELLBEING", "28300"))


def _admin(path: str, body: dict[str, Any] | None = None) -> None:
    with httpx.Client(trust_env=False, timeout=5) as c:
        c.post(FAKE_LLM + path, json=body or {})


def _llm_calls() -> int:
    with httpx.Client(trust_env=False, timeout=5) as c:
        return int(c.get(FAKE_LLM + "/__admin/log").json()["count"])


def _runtime(tmp_path, safety=None, deadline_s: float = 120.0, url: str | None = None):
    cfg = SourceCfg(name="wellbeing", url=url or ports.base_url("wellbeing"))
    well = guard(WellbeingAdapter(cfg, deadline_s=deadline_s, safety=safety or Safety()), "wellbeing")
    model = FakeModel()
    return make_runtime(tmp_path, model, ToolEnv(wellbeing=well)), model


def _text(evs) -> str:
    return "".join(e.text for e in evs if e.type == "text_delta")


async def test_health_of_the_copy():
    st = await WellbeingAdapter(SourceCfg(name="wellbeing", url=ports.base_url("wellbeing"))).status()
    assert st["state"] == "ok" and st["db"] is True and st["model_configured"] is True


async def test_twelve_questions_through_the_chat_path(tmp_path, monkeypatch):
    from personal_assistant.tools import wellbeing as wb

    _admin("/__admin/reset")
    safety = Safety()
    outcomes: list[str] = []
    real_gate = wb.gate_answer

    async def counting_gate(text, client):
        shown, outcome = await real_gate(text, client)
        outcomes.append(outcome)
        return shown, outcome

    monkeypatch.setattr(wb, "gate_answer", counting_gate)
    rt, model = _runtime(tmp_path, safety)
    report = []
    for i, q in enumerate(QUESTIONS):
        t0 = time.monotonic()
        before = _llm_calls()
        evs = await collect(rt, q, cid=f"c{i}")
        calls = _llm_calls() - before
        assert calls <= 6, (q, calls)  # quick (voice) mode: at most 6 model calls per question
        text = _text(evs).strip()
        kinds = [e.type for e in evs]
        report.append(
            {
                "q": i,
                "s": round(time.monotonic() - t0, 1),
                "chars": len(text),
                "cited": "Sources:" in text,
                "calls": calls,
            }
        )
        assert "approval_required" not in kinds, q
        assert text and "not running" not in text and "could not answer" not in text, (q, text)
        if q.lower().startswith(("what does", "is there")):
            assert "Sources: " in text, (q, text)  # research answers cite by site name
        assert "[W" not in text and "http" not in text and len(text) <= 520
    assert model.requests == []  # the assistant's own model was never needed
    assert len(outcomes) == len(QUESTIONS)  # every answer went through the output gate
    assert (
        set(outcomes) <= {"pass", "pass_local"} and safety.texts
    )  # health-flavoured ones were checked by "vitalis"
    print(json.dumps({"report": report, "gate": outcomes}))


async def test_gate_fails_closed_when_vitalis_is_down(tmp_path):
    rt, _ = _runtime(tmp_path, Safety(down=True))
    text = _text(await collect(rt, "What does the research say about magnesium for sleep?"))
    assert "Regular sleep timing" not in text and "Wellbeing" in text


async def test_timeout_is_graceful(tmp_path):
    _admin("/__admin/mode", {"mode": "slow", "delay": 20})
    try:
        rt, _ = _runtime(tmp_path, deadline_s=3.0)
        t0 = time.monotonic()
        text = _text(await collect(rt, "ask wellbeing how do I rest better"))
        assert time.monotonic() - t0 < 10
        assert "did not answer in time" in text
    finally:
        _admin("/__admin/reset")


async def test_model_error_is_graceful(tmp_path):
    _admin("/__admin/mode", {"mode": "error"})
    try:
        rt, _ = _runtime(tmp_path)
        text = _text(await collect(rt, "ask wellbeing how do I rest better"))
        assert "Project Wellbeing" in text and ("could not answer" in text or "no answer" in text), text
    finally:
        _admin("/__admin/reset")


async def test_wellbeing_down_is_graceful(tmp_path, monkeypatch):
    monkeypatch.setenv("PA_PORT_WELLBEING", "28399")  # configured, but nothing listens there
    rt, _ = _runtime(tmp_path, url="http://127.0.0.1:28399")
    text = _text(await collect(rt, "ask wellbeing how do I rest better"))
    assert "not running" in text


@pytest.mark.skipif(os.environ.get("PA_WELLBEING_RECORD") != "1", reason="recording only on request")
def test_record_fixtures():
    FIX.mkdir(exist_ok=True)
    base = ports.base_url("wellbeing")
    with httpx.Client(base_url=base, trust_env=False, timeout=120) as c:
        (FIX / "health.json").write_text(json.dumps(c.get("/api/health").json(), indent=1, sort_keys=True))
        for name, body in {
            "ask.sse": {"message": "How do I wind down after a long day?", "timezone": "UTC"},
            "research.sse": {
                "message": "What does the research say about magnesium for sleep?",
                "timezone": "UTC",
                "overrides": {"webSearch": True},
            },  # fmt: skip
        }.items():
            with c.stream("POST", "/api/chat", json=body) as r:
                (FIX / name).write_bytes(r.read())
        _admin("/__admin/mode", {"mode": "error"})
        try:
            with c.stream("POST", "/api/chat", json={"message": "How do I rest?", "timezone": "UTC"}) as r:
                (FIX / "model_error.sse").write_bytes(r.read())
        finally:
            _admin("/__admin/reset")
