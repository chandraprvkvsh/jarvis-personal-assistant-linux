import asyncio
import json

import httpx
import pytest

from personal_assistant import paths
from personal_assistant.agent import doctor
from personal_assistant.cli import main, maybe_reexec_for_cuda
from personal_assistant.config import LLMConfig

from .helpers import call_chunks


@pytest.fixture(autouse=True)
def dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(paths, "data_dir", lambda: tmp_path / "data")
    monkeypatch.setattr(paths, "config_dir", lambda: tmp_path / "cfg")
    monkeypatch.setattr(paths, "state_dir", lambda: tmp_path / "state")
    for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(k, raising=False)


def test_kill_cli_and_ingest_cli(tmp_path, capsys):
    assert main(["kill", "on"]) == 0
    from personal_assistant.data.db import connect
    from personal_assistant.memory.store import SettingsStore

    assert SettingsStore(connect(paths.db_path())).get_sync().kill_switch is True
    main(["kill", "off"])
    notes = tmp_path / "n"
    notes.mkdir()
    (notes / "a.md").write_text("# Hi\nhello world")
    assert main(["ingest", str(notes)]) == 0
    assert "1 documents" in capsys.readouterr().out


def test_doctor_warns_on_remote_endpoint(monkeypatch, capsys):
    monkeypatch.setenv("PA_LLM_ALLOW_PUBLIC_HTTPS", "1")  # public https is opt-in; still warned as REMOTE
    monkeypatch.setenv("LLM_BASE_URL", "https://tunnel.example.org/v1")
    monkeypatch.setenv("LLM_API_KEY", "sk-test-not-real")
    monkeypatch.setenv("LLM_MODEL", "m")
    res = asyncio.run(doctor.run_doctor(sources=False))
    cfg = [r for r in res if r["name"] == "Model config"][0]
    assert cfg["status"] == "warn" and "REMOTE" in cfg["detail"] and "tunnel.example.org" in cfg["detail"]
    assert "sk-test" not in json.dumps(res)


def test_doctor_refuses_plain_http_remote(monkeypatch):
    monkeypatch.setenv(
        "LLM_BASE_URL", "http://8.8.8.8/v1"
    )  # a public address: https only (a LAN one is allowed)
    res, cfg = doctor.check_llm_config()
    assert res["status"] == "fail" and cfg is None


def test_doctor_llm_four_steps():
    sse_tool = call_chunks("ping__echo", ['{"word":"hi"}'])

    def handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            return httpx.Response(200, json={"data": [{"id": "m"}]})
        body = json.loads(req.content)
        if body.get("stream"):
            return httpx.Response(200, content=sse_tool, headers={"content-type": "text/event-stream"})
        if "tools" in body:
            return httpx.Response(200, json={"choices": [{"message": {"tool_calls": [{"id": "1"}]}}]})
        if body.get("response_format", {}).get("type") == "json_schema":
            return httpx.Response(400, json={})
        return httpx.Response(
            200, json={"choices": [{"message": {"content": '{"kind":"answer","text":"ok"}'}}]}
        )

    cfg = LLMConfig(base_url="http://127.0.0.1:1/v1", api_key="k", model="m", source="env")
    res = asyncio.run(doctor.check_llm(cfg, httpx.MockTransport(handler)))
    by = {r["name"]: r for r in res}
    assert [r["status"] for r in res] == ["ok", "ok", "ok", "warn"]
    assert "json_object" in by["LLM json_schema"]["detail"]


def test_cuda_reexec_is_guarded(monkeypatch):
    calls = []
    env: dict[str, str] = {}
    monkeypatch.setattr("personal_assistant.voice.cuda.cuda_lib_dirs", lambda: ["/x/nvidia.cublas/lib"])
    monkeypatch.setattr("sys.platform", "linux")
    assert maybe_reexec_for_cuda(env, lambda p, a: calls.append((p, a))) is True
    assert (
        calls[0][0]
        and "cublas" in env["LD_LIBRARY_PATH"]
        and env["PA_CUDA_REEXEC"] == "1"
        and len(calls) == 1
    )
    assert maybe_reexec_for_cuda(env, lambda p, a: calls.append((p, a))) is False  # marker set: no loop
    assert len(calls) == 1


def test_no_other_llm_env_is_opened():
    cands = paths.llm_env_candidates()
    assert all(p.name == "llm.env" for p in cands)
    assert cands[0].parent.name == "personal-assistant"
    assert not any("local-llm.env" in str(p) for p in cands)


def test_ingest_no_share_flag_marks_source_unshared(tmp_path, monkeypatch):
    from personal_assistant import paths
    from personal_assistant.cli import main
    from personal_assistant.data import db as dbmod

    monkeypatch.setattr(paths, "db_path", lambda: tmp_path / "x.db")
    d = tmp_path / "notes"
    d.mkdir()
    (d / "a.md").write_text("# T\nconfidential company plan text here\n")
    assert main(["ingest", "--no-share", str(d)]) == 0
    row = (
        dbmod.connect(tmp_path / "x.db")
        .execute("SELECT share_with_llm, last_scan_utc FROM doc_sources")
        .fetchone()
    )
    assert row["share_with_llm"] == 0 and row["last_scan_utc"]


def test_doctor_voice_flag_runs_voice_checks(monkeypatch, capsys):
    from personal_assistant.voice import doctor as vd

    async def fake_run_doctor(**_kw):
        return []

    monkeypatch.setattr("personal_assistant.agent.doctor.run_doctor", fake_run_doctor)
    monkeypatch.setattr(
        "personal_assistant.agent.doctor_system.web_service",
        lambda: {"name": "web service", "status": "ok", "detail": "stub"},
    )  # the real row probes 127.0.0.1:8780
    monkeypatch.setattr(vd, "run_voice_checks", lambda: [vd.Check("gpu", "warn", "none")])
    assert main(["doctor", "--voice"]) == 0
    out = capsys.readouterr().out
    assert "Voice" in out and "[WARN] gpu: none" in out
    monkeypatch.setattr(vd, "run_voice_checks", lambda: [vd.Check("onnxruntime", "fail", "missing")])
    assert main(["doctor", "--voice"]) == 1


def test_launchd_enable_unloads_first_and_ignores_that_result(tmp_path):
    from pathlib import Path

    from personal_assistant.packaging import service as svc

    plan = svc.make_plan(platform="darwin", home=tmp_path, exec_start="/x/pa", uid=501)
    ran: list[tuple[str, ...]] = []

    def runner(argv):
        ran.append(tuple(argv))
        return 3 if argv[1] == "bootout" else 0  # not loaded yet

    svc.install(plan, write=True, enable=True, runner=runner)
    assert [r[1] for r in ran] == ["bootout", "bootstrap"]
    assert Path(plan.target).read_text().count("<string>serve</string>") == 1
