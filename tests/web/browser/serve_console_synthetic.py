"""Start the assistant (fake services, no login) with a synthetic Console registry for the browser check.

    PA_PORT=28780 PA_CONSOLE_PORT_OFFSET=20000 PYTHONPATH=src python tests/web/browser/serve_console_synthetic.py

Refuses any port below 28000. The services are throwaway `http.server` processes on ports 28851 and up, plus a few
that can never start (missing program), one with hostile text in its name and hint, and a fake model check. Nothing
here reads a key or touches the user's apps.
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

HTTP = (sys.executable, "-m", "http.server", "{port}", "--bind", "127.0.0.1")
XSS = '<img src=x onerror="window.__x=1"><script>window.__x=1</script> "quoted"'


class FakeModel:
    async def check(self) -> dict[str, object]:
        return {
            "status": "ok",
            "reachable": True,
            "model": "model-synthetic",
            "latency_ms": 321,
            "reason": "",
        }


def main() -> int:
    from personal_assistant import ports
    from personal_assistant.app import create_app
    from personal_assistant.console.registry import Registry, Service
    from personal_assistant.console.supervisor import Supervisor
    from personal_assistant.contracts.fakes import fake_services

    port = ports.assistant_port()
    if port < 28000 or int(os.environ.get("PA_CONSOLE_PORT_OFFSET") or 0) < 19000:
        print("refusing: need PA_PORT >= 28000 and PA_CONSOLE_PORT_OFFSET >= 19000", file=sys.stderr)
        return 2
    svcs = [
        Service("planner", "Planner (momentum)", "core", HTTP, None, 8851),
        Service("vitalis", "Vitalis (health)", "core", HTTP, None, 8852),
        Service(
            "work",
            "Work (focus-shield + business-hub)",
            "core",
            ("/nonexistent/work",),
            None,
            8853,
            install_hint="Install Work from its folder.",
        ),
        Service("wellbeing", "Wellbeing", "optional", (), None, 8854),
        Service("hostile", XSS, "optional", ("/nonexistent/x",), None, 8855, install_hint=XSS),
        Service("model-harness", "Model harness (mh)", "tool", ("/nonexistent/mh",), None, None),
        Service("jarvis-computer-use-agent", "Jarvis computer use", "tool", ("/nonexistent/jarvis",), None, None),
        Service("desk", "Assistant desk", "desk", HTTP, None, 8856),
        Service("legacy", "Legacy app", "core", HTTP, None, 8857, enabled=False),
    ]
    root = Path(tempfile.mkdtemp(prefix="pa-console-harness-"))
    sup = Supervisor(
        Registry({s.id: s for s in svcs}),
        root=root / "console",
        kill_switch=lambda: False,
        health_timeout=8.0,
        stop_timeout=5.0,
    )
    app = create_app(fake_services(), fake=True)
    app.state.console = sup
    app.state.model_harness = FakeModel()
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
