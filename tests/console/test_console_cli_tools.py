# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
from __future__ import annotations

import asyncio
import sys
import types
import uuid

import pytest
from tests import _ports

from personal_assistant import cli
from personal_assistant.agent.policy import decide
from personal_assistant.contracts.tools import RiskTier, ToolResult
from personal_assistant.tools import console as console_tools
from personal_assistant.tools.base import Ctx, ToolEnv
from personal_assistant.tools.definitions import build_registry

from .conftest import fake_service, lport, mport

pytestmark = pytest.mark.enable_socket


@pytest.fixture
def cfg(sandbox, server_script):
    d = sandbox / "config" / "personal-assistant"
    d.mkdir(parents=True)
    (d / "config.toml").write_text(
        '[console.services.fake]\ntitle = "Fake"\nkind = "core"\nport = ' + str(mport(8841)) + "\n"
        f'argv = ["{sys.executable}", "{server_script}", "{{port}}", "ok"]\n'
    )
    yield
    cli.main(["console", "down", "all"])


def test_parser_wired():
    p = cli.build_parser()
    for argv in (
        ["console", "list"],
        ["console", "status"],
        ["console", "up", "all"],
        ["console", "down", "planner"],
        ["console", "open", "planner"],
    ):
        assert p.parse_args(argv).func is not None
    with pytest.raises(SystemExit):
        p.parse_args(["console"])
    with pytest.raises(SystemExit):
        p.parse_args(["console", "up"])


def test_cli_list_up_status_down(cfg, capsys):
    assert cli.main(["console", "list"]) == 0
    out = capsys.readouterr().out
    assert "planner" in out and str(lport(8841)) in out.split("fake")[1].split("\n")[0]  # shifted port shown
    assert cli.main(["console", "up", "fake"]) == 0
    assert "running" in capsys.readouterr().out
    assert cli.main(["console", "status", "fake"]) == 0
    assert "fake: running" in capsys.readouterr().out
    assert cli.main(["console", "down", "fake"]) == 0
    assert cli.main(["console", "status", "fake"]) == 0
    assert "fake: stopped" in capsys.readouterr().out


def test_cli_status_all_never_crashes_when_nothing_installed(sandbox, capsys, monkeypatch):
    monkeypatch.setenv("PATH", "/nonexistent")
    # an offset under which every default port is free right now: the user's own install may hold 28765-28780 (offset
    # 20000) and other checkouts' sandboxes other ranges, which would read as "port busy (not ours)", not "not installed"
    from personal_assistant.console.registry import load_registry

    default_ports = [s.port for s in load_registry().all() if s.port]
    monkeypatch.setenv("PA_CONSOLE_PORT_OFFSET", str(_ports.free_offset(default_ports)))
    assert cli.main(["console", "status"]) == 0
    out = capsys.readouterr().out
    assert "planner: not installed" in out and "pip install" in out
    assert "business_hub: disabled" in out


def test_cli_kill_switch_blocks_up(cfg, capsys):
    assert cli.main(["kill", "on"]) == 0
    capsys.readouterr()
    assert cli.main(["console", "up", "fake"]) == 1
    assert "kill switch" in capsys.readouterr().out
    assert cli.main(["console", "status", "fake"]) == 0
    assert "fake: stopped" in capsys.readouterr().out


def test_cli_audit_written(cfg):
    from personal_assistant import paths
    from personal_assistant.data.db import connect

    assert cli.main(["console", "up", "fake"]) == 0
    rows = (
        connect(paths.db_path())
        .execute("SELECT event, outcome, detail_json FROM audit_log WHERE event LIKE 'console.%'")
        .fetchall()
    )
    assert rows and rows[0]["event"] == "console.start" and rows[0]["outcome"] == "fake: ok"


def test_cli_one_line_errors(sandbox, capsys):
    assert cli.main(["console", "status", "../etc"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("error: ") and err.count("\n") == 1
    d = sandbox / "config" / "personal-assistant"
    d.mkdir(parents=True)
    (d / "config.toml").write_text('[console.services.planner]\nargv = "momentum serve"\n')
    assert cli.main(["console", "list"]) == 2
    assert capsys.readouterr().err.count("\n") == 1


def test_cli_open_not_running(cfg, capsys):
    assert cli.main(["console", "open", "fake"]) == 1
    assert "pa console up fake" in capsys.readouterr().out


# ---- tools --------------------------------------------------------------------------------------------------------
def ctx(kill: bool | None = None) -> Ctx:
    settings = (
        None
        if kill is None
        else types.SimpleNamespace(get_sync=lambda: types.SimpleNamespace(kill_switch=kill))
    )
    return Ctx(turn_id=uuid.uuid4(), idempotency_key="k", tainted=False, env=ToolEnv(settings=settings))


def run(name: str, service: str, c: Ctx) -> ToolResult:
    tool = build_registry().get(name)
    assert tool is not None
    return asyncio.run(tool.run(tool.spec.args_model(service=service), c))


def test_tool_specs():
    reg = build_registry()
    tiers = {
        n: reg.get(n).spec.tier for n in ("console.status", "console.start", "console.stop", "console.open")
    }
    assert tiers == {
        "console.status": RiskTier.READ,
        "console.start": RiskTier.LOW,
        "console.stop": RiskTier.CONFIRM,
        "console.open": RiskTier.READ,
    }
    for n in tiers:
        spec = reg.get(n).spec
        assert spec.model_callable and len(spec.description) <= 300
    tool = reg.get("console.start")
    for bad in ("../x", "a;b", "x" * 100, "A", ""):
        with pytest.raises(ValueError):
            tool.spec.args_model(service=bad)


def test_kill_switch_policy_refuses_start_and_stop_not_read():
    reg = build_registry()
    for n, refused in (
        ("console.start", True),
        ("console.stop", True),
        ("console.status", False),
        ("console.open", False),
    ):
        d = decide(reg.get(n).spec, kill_switch=True, sources={}, tainted=False)
        assert d.refused is refused, n
    assert (
        decide(reg.get("console.start").spec, kill_switch=False, sources={}, tainted=True).tier
        == RiskTier.CONFIRM
    )


def test_tools_end_to_end(make_sup, server_script, monkeypatch):
    sup = make_sup(
        fake_service(server_script, port=mport(8842)), fake_service(server_script, sid="b", port=mport(8843))
    )
    monkeypatch.setattr(console_tools, "get_supervisor", lambda: sup)
    r = run("console.status", "all", ctx())
    assert r.ok and "fake stopped" in r.summary
    r = run("console.start", "fake", ctx(kill=False))
    assert r.ok and r.data == [{"id": "fake", "state": "running", "port": lport(8842)}]
    assert run("console.status", "fake", ctx()).summary == "fake running"
    r = run("console.open", "fake", ctx())
    assert r.ok and r.link == f"http://127.0.0.1:{lport(8842)}/"
    assert not run("console.open", "b", ctx()).ok  # not running
    assert not run("console.open", "all", ctx()).ok
    r = run("console.stop", "all", ctx())
    assert r.ok and sup.status("fake")[0].state == "stopped"


def test_tool_start_respects_kill_switch_even_if_called_directly(make_sup, server_script, monkeypatch):
    sup = make_sup(fake_service(server_script, port=mport(8844)))
    monkeypatch.setattr(console_tools, "get_supervisor", lambda: sup)
    r = run("console.start", "fake", ctx(kill=True))
    assert not r.ok and "kill switch" in r.summary and not sup.pid_path("fake").exists()


def test_tool_results_hold_no_secrets_or_commands(make_sup, server_script, monkeypatch):
    monkeypatch.setenv("PA_TEST_SECRET", "hunter2")
    sup = make_sup(fake_service(server_script, port=mport(8845), env_allow=()))
    monkeypatch.setattr(console_tools, "get_supervisor", lambda: sup)
    for name in ("console.start", "console.status", "console.open", "console.stop"):
        r = run(name, "fake", ctx(kill=False))
        blob = r.summary + repr(r.data) + (r.link or "")
        assert "hunter2" not in blob and str(server_script) not in blob and sys.executable not in blob
        assert "/tmp/" not in blob


def test_tool_unknown_service_is_a_clean_failure(make_sup, server_script, monkeypatch):
    sup = make_sup(fake_service(server_script, port=mport(8846)))
    monkeypatch.setattr(console_tools, "get_supervisor", lambda: sup)
    r = run("console.start", "ghost", ctx(kill=False))
    assert not r.ok and "unknown service" in r.summary
