"""Synthetic server for the "one interface" browser check. Every port stays inside 28400-28499.

    PA_PORT=28440 PA_CONSOLE_PORT_OFFSET=19589 PYTHONPATH=src python tests/web/browser/serve_console_one.py

(offset = PA_PORT + 11 - 8851, so the throwaway services land on PA_PORT+11 and up.) The overview and the quick writes are
canned, so nothing here ever calls the user's real apps or their ports; the quick writes are recorded in memory only.
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path
from typing import Any

HTTP = (sys.executable, "-m", "http.server", "{port}", "--bind", "127.0.0.1")
XSS = '<img src=x onerror="window.__x=1"><script>window.__x=1</script> "quoted" \'single\''


class FakeWrites:
    """Stands in for adapters.quick_writes.QuickWrites."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Any]] = []

    async def add_task(self, title: str, due: str | None) -> dict[str, Any]:
        await asyncio.sleep(0.5)  # a window for the double-click check
        self.calls.append(("task", title))
        return {"id": 7}

    async def capture_note(self, text: str) -> dict[str, Any]:
        self.calls.append(("note", text))
        return {"id": 8}

    async def health_proposal(self, text: str) -> dict[str, Any]:
        self.calls.append(("health", len(text)))  # the length only: never the text
        return {"held": False, "proposal_id": 3, "link": None}

    async def categories(self) -> list[dict[str, Any]]:
        return [{"id": 1, "name": "Social"}]

    async def log_distraction(self, body: dict[str, Any], request_id: str) -> dict[str, Any]:
        self.calls.append(("focus", body.get("minutes")))
        return {"id": 9}

    async def open_deal_orgs(self) -> dict[int, str]:
        return {5: "Acme"}

    async def lead_note(self, org_id: int, note: str, request_id: str) -> dict[str, Any]:
        self.calls.append(("lead", org_id))
        return {"id": 4}

    async def lead_followup(self, org_id: int, org: str, due: str, request_id: str) -> dict[str, Any]:
        return {"id": 6}


def canned_overview() -> dict[str, Any]:
    def ok(d: Any) -> dict[str, Any]:
        return {"status": "ok", "data": d}

    def down(r: str) -> dict[str, Any]:
        return {"status": "unavailable", "reason": r}

    return {
        "generated_utc": 1,
        "tasks": ok(
            {
                "tasks": [
                    {"id": 1, "title": XSS, "due_date": "2026-12-22", "overdue": False},
                    {"id": 2, "title": "Send invoice", "overdue": True},
                ]
            }
        ),
        "reminders": ok({"reminders": [{"id": 3, "title": "Call the bank", "status": "pending"}]}),
        "health": ok({"unread_notifications": 2, "due_reminders": 1, "proposals_pending": 0}),
        "balance": ok(
            {
                "areas": {
                    "personal_life": [
                        {"label": "Exercise", "done": 2, "target": 3, "met": False, "available": True}
                    ],
                    "love_life": [
                        {"label": "Time together", "done": 1, "target": 1, "met": True, "available": True}
                    ],
                    "startup": [
                        {"label": "Deep work", "done": 4, "target": 10, "met": False, "available": True}
                    ],
                },
                "days_left": 3,
                "warning": "",
            }
        ),
        "pipeline": down("connection refused"),
        "focus": down("connection refused"),
        "service_state": ok(
            {
                "services": [
                    {"id": "planner", "title": "Planner (momentum)", "state": "running"},
                    {"id": "vitalis", "title": "Vitalis (health)", "state": "running"},
                    {"id": "work", "title": "Work (focus-shield + business-hub)", "state": "stopped"},
                    {"id": "hostile", "title": XSS, "state": "stopped"},
                ]
            }
        ),
    }


def main() -> int:
    from personal_assistant import ports
    from personal_assistant.app import create_app
    from personal_assistant.console import quick as q
    from personal_assistant.console.registry import Registry, Service
    from personal_assistant.console.supervisor import Supervisor
    from personal_assistant.contracts.fakes import fake_services

    port = ports.assistant_port()
    off = ports.port_offset()
    if not 28400 <= port <= 28499 or not all(28400 <= p + off <= 28499 for p in range(8851, 8858)):
        print("refusing: every port must be in 28400-28499", file=sys.stderr)
        return 2
    svcs = [
        Service("planner", "Planner (momentum)", "core", HTTP, None, 8851),
        Service("vitalis", "Vitalis (health)", "core", HTTP, None, 8852),
        Service("work", "Work (focus-shield + business-hub)", "core", HTTP, None, 8853),
        Service("hostile", XSS, "optional", ("/nonexistent/x",), None, 8854, install_hint=XSS),
        Service("ext", "Runs in a container", "optional", (), None, 8855, managed="external"),
        Service("desk", "Assistant desk", "desk", HTTP, None, 8856),
    ]
    root = Path(tempfile.mkdtemp(prefix="pa-console-one-"))
    sup = Supervisor(
        Registry({s.id: s for s in svcs}),
        root=root / "console",
        kill_switch=lambda: False,
        health_timeout=8.0,
        stop_timeout=5.0,
    )
    app = create_app(fake_services(), fake=True)
    app.state.console = sup
    app.state.quick_writes = FakeWrites()

    async def overview(state: Any, cfgs: Any = None, transports: Any = None) -> dict[str, Any]:
        return canned_overview()

    q.build_overview = overview  # type: ignore[assignment]
    import uvicorn

    try:
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
    finally:
        for s in sup.registry.all():
            try:
                sup.stop(s.id)
            except Exception:  # noqa: BLE001, S110
                pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
