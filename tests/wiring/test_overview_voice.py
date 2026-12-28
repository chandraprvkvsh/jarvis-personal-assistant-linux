# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""`GET /api/v1/console/overview` passes a `voice` object through when a provider is registered at
`app.state.voice_status`, and omits it otherwise (schema)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from personal_assistant.app import create_app
from personal_assistant.console import quick as q
from personal_assistant.web.ui import voice_field

GOOD = {"state": "listening", "since": 1767000000, "muted": False, "mode": "push_to_talk", "headphones": True}


@pytest.fixture
def client(monkeypatch):
    async def stub(_state, _cfgs=None, transports=None):
        return {
            "generated_utc": 1
        }  # the sibling sections are tested elsewhere; this is the voice passthrough only

    monkeypatch.setattr(q, "build_overview", stub)
    app = create_app(fake=True, auth=False)
    return app, TestClient(app, base_url="http://127.0.0.1")


def test_no_provider_no_voice_field(client):
    app, cl = client
    r = cl.get("/api/v1/console/overview")
    assert r.status_code == 200 and "voice" not in r.json()


@pytest.mark.parametrize("is_async", [False, True])
def test_provider_is_passed_through_in_the_documented_shape(client, is_async):
    app, cl = client
    if is_async:

        async def prov():
            return dict(GOOD)
    else:

        def prov():
            return dict(GOOD)

    app.state.voice_status = prov
    r = cl.get("/api/v1/console/overview")
    assert r.status_code == 200 and r.json()["voice"] == GOOD


def test_unknown_keys_and_bad_values_are_dropped_and_a_broken_provider_is_omitted(client):
    app, cl = client
    app.state.voice_status = lambda: {**GOOD, "transcript": "CANARY_SAID", "state": "x" * 200, "muted": "yes"}
    body = cl.get("/api/v1/console/overview").json()
    assert "CANARY_SAID" not in str(body)
    assert set(body["voice"]) <= {"state", "since", "muted", "mode", "headphones"}
    assert len(body["voice"]["state"]) <= 30 and "muted" not in body["voice"]

    def boom():
        raise RuntimeError("CANARY_ERR")

    app.state.voice_status = boom
    r = cl.get("/api/v1/console/overview")
    assert r.status_code == 200 and "voice" not in r.json() and "CANARY_ERR" not in r.text


def test_voice_field_requires_a_state():
    class S:
        voice_status = staticmethod(lambda: {"muted": True})

    import asyncio

    assert asyncio.run(voice_field(S())) is None
