# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
from __future__ import annotations

import json
import sys

import jsonschema

from personal_assistant import paths
from personal_assistant.firstrun import check
from personal_assistant.firstrun.wizard import run_wizard

from .helpers import CANARY, make_ui
from .test_wizard import FULL

SCHEMA = {
    "type": "object",
    "required": ["schema", "ready", "required_missing", "items"],
    "additionalProperties": False,
    "properties": {
        "schema": {"const": 1},
        "ready": {"type": "boolean"},
        "required_missing": {"type": "array", "items": {"type": "string"}},
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "title", "status", "required", "detail", "fix"],
                "additionalProperties": False,
                "properties": {
                    "id": {"type": "string"},
                    "title": {"type": "string"},
                    "status": {"enum": ["ok", "warn", "todo", "fail"]},
                    "required": {"type": "boolean"},
                    "detail": {"type": "string"},
                    "fix": {"type": "string"},
                },
            },
        },
    },
}


def test_fresh_machine_is_not_ready_and_check_writes_nothing(deps):
    items = check.collect(deps)
    doc = check.to_json(items)
    jsonschema.validate(doc, SCHEMA)
    assert doc["ready"] is False
    assert {"model", "region"} <= set(doc["required_missing"])
    assert check.exit_code(items) == 1
    assert not paths.db_path().exists()  # --check never creates the database
    assert not (paths.config_dir() / "config.toml").exists()


def test_ready_after_wizard(deps):
    deps.env["MY_KEY"] = CANARY
    ui, p, out = make_ui(FULL)
    run_wizard(ui, deps)
    items = check.collect(deps)
    doc = check.to_json(items)
    jsonschema.validate(doc, SCHEMA)
    assert doc["ready"] is True and doc["required_missing"] == []
    assert check.exit_code(items) == 0
    assert CANARY not in json.dumps(doc)
    text = check.render(items)
    assert "[ok]" in text and "model" in text.lower()


def test_optional_items_never_block_ready(deps):
    deps.env["MY_KEY"] = CANARY
    run_wizard(make_ui(FULL)[0], deps)
    items = check.collect(deps)
    assert any(
        i.status in {"todo", "warn"} and not i.required for i in items
    )  # voice/autostart are not set up
    assert check.exit_code(items) == 0


def test_check_never_touches_the_network_or_a_microphone(deps, monkeypatch):
    import httpx

    monkeypatch.setattr(
        httpx.Client, "send", lambda *a, **k: (_ for _ in ()).throw(AssertionError("network"))
    )
    before = "sounddevice" in sys.modules
    check.collect(deps)
    assert ("sounddevice" in sys.modules) == before
    assert deps.probe.pings == []


def test_bad_model_url_in_config_is_a_fail(deps):
    d = paths.sibling_config_dir()
    d.mkdir(parents=True)
    f = d / "llm.env"
    f.write_text("LLM_BASE_URL=http://example.com/v1\nLLM_API_KEY=k\nLLM_MODEL=m\n")
    f.chmod(0o600)
    items = {i.id: i for i in check.collect(deps)}
    assert items["model"].status == "fail" and "example.com" not in items["model"].detail


def test_doctor_results_shape(deps):
    res = check.doctor_results(deps)
    assert res and all(set(r) == {"name", "status", "detail"} for r in res)
    assert all(r["status"] in {"ok", "warn", "fail"} for r in res)
    assert any(r["status"] == "fail" for r in res)  # required items missing on a fresh machine


def test_cli_check_json_exit_codes(deps, capsys, monkeypatch):
    from personal_assistant.firstrun import cli as fcli

    monkeypatch.setattr(fcli, "default_deps", lambda: deps)
    rc = fcli.run_check(json_out=True)
    doc = json.loads(capsys.readouterr().out)
    jsonschema.validate(doc, SCHEMA)
    assert rc == 1
    rc = fcli.run_check(json_out=False)
    assert rc == 1 and "NOT READY" in capsys.readouterr().out


def test_pa_setup_is_registered_in_the_real_parser():
    from personal_assistant.cli import build_parser

    ns = build_parser().parse_args(["setup", "--check", "--json"])
    assert ns.check and ns.json and callable(ns.func)
    assert (
        build_parser().parse_args(["setup", "--json"]).func(build_parser().parse_args(["setup", "--json"]))
        == 2
    )
