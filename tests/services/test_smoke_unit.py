# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""`pa services smoke` pieces that run without real apps: the sandbox catalogue stays in the sandbox, a service that
is not running is a FAIL (never a silent pass), the model env is never printed."""

from __future__ import annotations

import asyncio
import stat
from pathlib import Path

from personal_assistant.services import catalogue as C
from personal_assistant.services import smoke


def test_sandbox_catalogue_is_a_sandbox_with_test_projects_and_ports(tmp_path):
    t = smoke.sandbox_catalogue(tmp_path, Path("/s"), Path("/l"), Path("/w/compose.jarvis.yml"))
    cat = C.parse(t)
    assert cat.sandbox
    assert {s.project for s in cat.services.values() if s.kind == "docker-compose"} == {
        "jarvis-bg-test-searxng", "jarvis-bg-test-wellbeing",
    }  # fmt: skip
    assert all(s.port is None or s.port in C.SANDBOX for s in cat.services.values())
    assert set(smoke.CALLS) <= set(cat.names()) | {"voice"}


def test_a_service_that_is_not_running_fails_the_smoke(tmp_path):
    cat = C.load()
    out = asyncio.run(
        smoke.run_calls(cat, ["planner", "daybook"], write=False, status={"planner": "restarting"})
    )
    by = {c.service: c for c in out}
    assert by["planner"].result == "fail" and "restarting" in by["planner"].detail
    assert by["daybook"].result == "skip"


def test_prepare_wellbeing_writes_private_files_and_prints_nothing(
    tmp_path, fake_docker, capsys, monkeypatch
):
    llm = tmp_path / "llm.env"
    llm.write_text(
        "LOCAL_LLM_BASE_URL=http://192.168.1.5:8080/v1\nLOCAL_LLM_API_KEY=sk-verysecret\nLOCAL_LLM_MODEL=qwen\n"
    )
    # the fake docker prints nothing for `network inspect`: no bridge address -> a reason, nothing written
    assert "docker0" in (smoke.prepare_wellbeing(tmp_path, llm) or "")
    exe = Path(str(fake_docker / "docker"))
    exe.write_text(exe.read_text().replace(
        'if args[:1] == ["inspect"]:', 'if args[:2] == ["network", "inspect"]:\n    print("172.17.0.1")\n    sys.exit(0)\nif args[:1] == ["inspect"]:'))  # fmt: skip
    assert smoke.prepare_wellbeing(tmp_path, llm) is None
    for name in ("model.env", "stack.env", "override.yml"):
        p = tmp_path / "wb" / name
        assert stat.S_IMODE(p.stat().st_mode) == 0o600
    ov = (tmp_path / "wb" / "override.yml").read_text()
    assert "127.0.0.1:28470:3000" in ov and "TCP:127.0.0.1:28460" in ov
    assert "sk-verysecret" not in capsys.readouterr().out
    assert (
        "sk-verysecret" not in (tmp_path / "wb" / "stack.env").read_text()
    )  # the key goes only to model.env
