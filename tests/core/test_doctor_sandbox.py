# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""`pa doctor` probed the default app ports (8765.. and 8780) of whatever machine it ran on without saying so,
and a test run could reach the user's live apps. The output now says which default ports it probes, and sandbox mode
(`pa doctor --sandbox` or PA_DOCTOR_SANDBOX=1, set for every test run) never probes a default port."""

from __future__ import annotations

import httpx
import pytest

from personal_assistant.agent import doctor, doctor_system

pytestmark = pytest.mark.anyio


def _recording(seen):
    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req.url.port)
        return httpx.Response(200, json={"status": "ok"})

    return httpx.MockTransport(handler)


def _clear_ports(monkeypatch, tmp_path):
    for k in ("MOMENTUM", "VITALIS", "BUSINESS_HUB", "FOCUS_SHIELD", "WELLBEING", "SEARXNG"):
        monkeypatch.delenv(f"PA_PORT_{k}", raising=False)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))  # no [ports] table


def test_tests_run_in_sandbox_mode():
    assert doctor.sandboxed()


def test_sandbox_never_probes_a_default_port(monkeypatch, tmp_path):
    _clear_ports(monkeypatch, tmp_path)
    seen: list[int] = []
    rows = doctor.check_app_health(_recording(seen))
    assert seen == []
    assert rows and all("sandbox" in r["detail"] for r in rows)


def test_sandbox_still_probes_a_moved_port(monkeypatch, tmp_path):
    _clear_ports(monkeypatch, tmp_path)
    monkeypatch.setenv("PA_PORT_MOMENTUM", "29720")
    seen: list[int] = []
    rows = {r["name"]: r for r in doctor.check_app_health(_recording(seen))}
    assert seen == [29720] and rows["momentum health"]["status"] == "ok"


def test_web_service_row_is_skipped_on_the_default_port_in_sandbox(monkeypatch):
    monkeypatch.delenv("PA_PORT", raising=False)
    called = []
    r = doctor_system.web_service(get=lambda *a, **k: called.append(a))
    assert called == [] and "sandbox" in r["detail"]


async def test_output_names_the_default_ports_it_probes(monkeypatch, tmp_path):
    _clear_ports(monkeypatch, tmp_path)
    monkeypatch.delenv(doctor.SANDBOX_ENV)
    seen: list[int] = []

    async def ahandler(req):
        return httpx.Response(404)

    res = await doctor.run_doctor(
        sources=False,
        apps=True,
        app_transport=_recording(seen),
        balance_transport=httpx.MockTransport(ahandler),
    )
    row = next(r for r in res if r["name"] == "app ports")
    assert (
        "probing default ports" in row["detail"]
        and "8765" in row["detail"]
        and "on this machine" in row["detail"]
    )


def test_cli_flag_turns_sandbox_on(monkeypatch):
    from personal_assistant import cli

    monkeypatch.delenv(doctor.SANDBOX_ENV)
    calls = {}

    async def fake_run(**kw):
        calls["sandbox"] = doctor.sandboxed()
        return []

    monkeypatch.setattr(doctor, "run_doctor", fake_run)
    monkeypatch.setattr(doctor_system, "system_checks", lambda: [])
    import personal_assistant.firstrun.doctor_rows as dr

    monkeypatch.setattr(dr, "wiring_rows", lambda: [])
    parser = cli.build_parser() if hasattr(cli, "build_parser") else None
    assert parser is not None
    args = parser.parse_args(["doctor", "--sandbox"])
    args.func(args)
    assert calls["sandbox"] is True
