"""Item 2f: upcoming reminders, snooze and done from the window (the user's click is the approval)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from personal_assistant.adapters.base import SourceUnavailable

ORIGIN = "http://127.0.0.1:8780"


class FakeMomentum:
    def __init__(self) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.down = False

    async def reminders(self) -> list[dict[str, Any]]:
        if self.down:
            raise SourceUnavailable("momentum is down")
        return [
            {"id": 7, "title": "Call the bank", "due_utc": 1_900_000_000, "status": "pending", "extra": "x"}
        ]

    async def snooze(self, instance_id: int, option: str) -> dict[str, Any]:
        self.calls.append(("snooze", instance_id, option))
        return {"id": instance_id}

    async def ack(self, instance_id: int) -> dict[str, Any]:
        self.calls.append(("ack", instance_id))
        return {"id": instance_id, "already": False}


@pytest.fixture
def mom(site: Any) -> FakeMomentum:
    m = FakeMomentum()
    site.app.state.jarvis_momentum = m
    return m


def hdr(site: Any) -> dict[str, str]:
    return {"Origin": ORIGIN, "X-CSRF-Token": site.csrf, "Content-Type": "application/json"}


def test_list_is_read_only_and_trimmed(site: Any, mom: FakeMomentum) -> None:
    r = site.get("/api/v1/console/reminders")
    assert r.status_code == 200
    body = r.json()
    assert body["reminders"] == [
        {"id": 7, "title": "Call the bank", "due_utc": 1_900_000_000, "status": "pending"}
    ]
    assert mom.calls == []


def test_list_when_planner_is_down_says_so(site: Any, mom: FakeMomentum) -> None:
    mom.down = True
    r = site.get("/api/v1/console/reminders")
    assert (
        r.status_code == 200 and r.json()["reminders"] == [] and "not running" in r.json()["reason"].lower()
    )


def test_snooze_and_done(site: Any, mom: FakeMomentum) -> None:
    r = site.client.post(
        "/api/v1/console/reminders/7/snooze", content=json.dumps({"option": "1h"}), headers=hdr(site)
    )
    assert r.status_code == 200 and r.json()["ok"]
    r = site.client.post("/api/v1/console/reminders/7/done", content=b"{}", headers=hdr(site))
    assert r.status_code == 200 and r.json()["ok"]
    assert mom.calls == [("snooze", 7, "1h"), ("ack", 7)]


@pytest.mark.parametrize("body", [{"option": "nope"}, {"option": 5}, {}])
def test_bad_snooze_option_refused(site: Any, mom: FakeMomentum, body: dict[str, Any]) -> None:
    r = site.client.post("/api/v1/console/reminders/7/snooze", content=json.dumps(body), headers=hdr(site))
    if body == {}:
        assert r.status_code == 200  # default option 10m
    else:
        assert r.status_code == 422
        assert mom.calls == []


def test_bad_id_refused(site: Any, mom: FakeMomentum) -> None:
    r = site.client.post("/api/v1/console/reminders/abc/done", content=b"{}", headers=hdr(site))
    assert r.status_code in (404, 422) and mom.calls == []


def test_csrf_and_origin_required(site: Any, mom: FakeMomentum) -> None:
    for h in (
        {"Origin": ORIGIN},
        {"X-CSRF-Token": site.csrf},
        {"Origin": "http://evil.example", "X-CSRF-Token": site.csrf},
    ):
        r = site.client.post("/api/v1/console/reminders/7/done", content=b"{}", headers=h)
        assert r.status_code == 403
    assert mom.calls == []


def test_kill_switch_pauses_writes_but_not_the_list(site: Any, mom: FakeMomentum) -> None:
    import asyncio

    svc = site.app.state.services.settings
    s = asyncio.run(svc.get())
    s.kill_switch = True
    asyncio.run(svc.put(s))
    assert site.get("/api/v1/console/reminders").status_code == 200
    r = site.client.post("/api/v1/console/reminders/7/done", content=b"{}", headers=hdr(site))
    assert r.status_code == 409 and mom.calls == []


def test_unavailable_planner_gives_plain_error(site: Any, mom: FakeMomentum) -> None:
    async def boom(*a: Any) -> None:
        raise SourceUnavailable("secret internal text")

    mom.ack = boom  # type: ignore[assignment]
    r = site.client.post("/api/v1/console/reminders/7/done", content=b"{}", headers=hdr(site))
    assert r.status_code == 502 and "secret internal" not in r.text
