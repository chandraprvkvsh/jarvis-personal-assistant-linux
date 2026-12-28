# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from personal_assistant.rituals.api import router
from personal_assistant.security.auth import CSRF_COOKIE, CSRF_HEADER

from .conftest import CANARY

ORIGIN = "http://127.0.0.1:8780"
H = {"Origin": ORIGIN, CSRF_HEADER: "tok"}


@pytest.fixture
def client(svc):
    app = FastAPI()
    app.include_router(router)
    app.state.rituals = svc
    c = TestClient(app)
    c.cookies.set(CSRF_COOKIE, "tok")
    return c


def test_writes_need_origin_and_csrf(client):
    r = client.post("/api/v1/rituals/moments", json={"text": "x"})
    assert r.status_code == 403
    r = client.post(
        "/api/v1/rituals/moments",
        json={"text": "x"},
        headers={"Origin": "http://evil.example", CSRF_HEADER: "tok"},
    )
    assert r.status_code == 403


def test_501_when_nothing_is_wired():
    app = FastAPI()
    app.include_router(router)
    assert TestClient(app).get("/api/v1/rituals/due").status_code == 501


def test_due_week_and_settings_endpoints(client, svc, clock):
    svc.decisions.add_decision("Hire", ["a"], 60, "2026-12-22")
    r = client.get("/api/v1/rituals/due")
    assert r.status_code == 200 and r.json()["prompts"][0]["kind"] == "decision.review"
    assert client.get("/api/v1/rituals/due").json()["prompts"]  # listing does not consume
    r = client.get("/api/v1/rituals/settings")
    assert r.json()["recovery_enabled"] is False
    r = client.put("/api/v1/rituals/settings", json={"recovery_enabled": True}, headers=H)
    assert r.status_code == 422
    r = client.put(
        "/api/v1/rituals/settings",
        json={"recovery_enabled": True, "recovery_after_hour": 21, "recovery_max_days": 5},
        headers=H,
    )
    assert r.status_code == 200 and r.json()["recovery_enabled"] is True


def test_week_answer_and_history(client):
    r = client.post("/api/v1/rituals/week/answers", json={"question": "worked", "text": "shipped"}, headers=H)
    assert r.status_code == 200
    r = client.post(
        "/api/v1/rituals/week/answers",
        json={"question": "drained", "text": "x", "category": "finance"},
        headers=H,
    )
    assert r.status_code == 422
    h = client.get("/api/v1/rituals/week/history").json()
    assert h["weeks"][0]["answers"]["worked"]["text"] == "shipped"


def test_decision_flow_and_calibration(client):
    r = client.post(
        "/api/v1/rituals/decisions",
        headers=H,
        json={"decision": "Hire", "options": ["a", "b"], "confidence": 70, "check_back": "2027-01-10"},
    )
    assert r.status_code == 200
    did = r.json()["id"]
    assert (
        client.post(
            "/api/v1/rituals/decisions",
            headers=H,
            json={"decision": "x", "options": [], "confidence": 100, "check_back": "2027-01-10"},
        ).status_code
        == 422
    )
    assert (
        client.post(
            f"/api/v1/rituals/decisions/{did}/outcome", headers=H, json={"outcome": "worked"}
        ).status_code
        == 200
    )
    cal = client.get("/api/v1/rituals/calibration").json()
    assert cal["enough"] is False and "too few decisions yet" in cal["message"]
    assert (
        client.post(
            "/api/v1/rituals/decisions/999/outcome", headers=H, json={"outcome": "worked"}
        ).status_code
        == 404
    )


def test_relationship_endpoints_and_delete_in_one_call(client, svc):
    assert (
        client.post(
            "/api/v1/rituals/people/Mum/dates", headers=H, json={"kind": "birthday", "month": 12, "day": 24}
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/v1/rituals/people/Mum/prefs", headers=H, json={"kind": "likes", "text": "tea"}
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/v1/rituals/appreciations", headers=H, json={"text": "thanks", "name": "Mum"}
        ).status_code
        == 200
    )
    assert (
        client.post("/api/v1/rituals/moments", headers=H, json={"text": "called", "name": "Mum"}).status_code
        == 200
    )
    r = client.post(
        "/api/v1/rituals/ifthen", headers=H, json={"cue": "when home", "action": "call Mum", "name": "Mum"}
    )
    assert r.status_code == 200
    assert client.post(f"/api/v1/rituals/ifthen/{r.json()['id']}/done", headers=H).status_code == 200
    assert client.get("/api/v1/rituals/people").json()["people"][0]["name"] == "Mum"
    assert client.delete("/api/v1/rituals/people/Mum", headers=H).status_code == 400  # needs confirm
    r = client.delete("/api/v1/rituals/people/Mum?confirm=true", headers=H)
    assert r.status_code == 200 and r.json()["deleted"]["dates"] == 1
    assert client.get("/api/v1/rituals/people").json()["people"] == []
    assert svc.conn.execute("SELECT COUNT(*) FROM rel_people").fetchone()[0] == 0


def test_output_is_json_only_escaped_and_not_sniffable(client):
    xss = "<script>alert(1)</script><img src=x onerror=alert(2)>&"
    assert (
        client.post(
            "/api/v1/rituals/appreciations", headers=H, json={"text": xss, "name": "<b>Mum"}
        ).status_code
        == 200
    )
    for url in ("/api/v1/rituals/people/%3Cb%3EMum", "/api/v1/rituals/people", "/api/v1/rituals/due"):
        r = client.get(url)
        assert r.headers["content-type"].startswith("application/json")
        assert r.headers["x-content-type-options"] == "nosniff"
        assert r.headers["cache-control"] == "no-store"
        assert b"<" not in r.content and b">" not in r.content
    body = client.get("/api/v1/rituals/people/%3Cb%3EMum").json()
    assert body["appreciations"][0]["text"] == xss  # decoded value is intact for a text-only renderer


def test_oversized_body_is_rejected(client):
    r = client.post("/api/v1/rituals/moments", headers=H, content=json.dumps({"text": "x" * 200_000}))
    assert r.status_code in (413, 422)
    r = client.post("/api/v1/rituals/moments", headers=H, content=b"\xff\xfe not json")
    assert r.status_code == 422


def test_error_bodies_do_not_echo_input(client):
    r = client.post("/api/v1/rituals/moments", headers=H, json={"text": "\x00" * 5, "name": CANARY * 20})
    assert r.status_code == 422 and CANARY not in r.text


def test_router_is_mounted_in_the_real_app():
    from personal_assistant.app import create_app

    assert "/api/v1/rituals/due" in create_app(fake=True).openapi()["paths"]
