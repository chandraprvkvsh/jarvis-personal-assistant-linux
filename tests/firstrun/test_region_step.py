# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
from __future__ import annotations

import tomllib

from personal_assistant import paths
from personal_assistant.firstrun.wizard import run_wizard

from .helpers import make_ui


def cfg():
    return paths.config_dir() / "config.toml"


def test_region_is_asked_not_defaulted(deps):
    ui, p, out = make_ui({"region code": ""})
    rep = run_wizard(ui, deps, only="region")
    assert rep.results["region"].status == "skipped"
    assert not cfg().exists()  # a blank answer must not write India (or anything) silently
    assert "988" in out.getvalue() and "14416" in out.getvalue()  # the choices show their numbers


def test_choice_is_written_and_asked_once(deps):
    ui, p, out = make_ui({"region code": "us"})
    run_wizard(ui, deps, only="region")
    assert tomllib.loads(cfg().read_text())["safety"]["region"] == "US"
    before = cfg().read_bytes()
    ui2, p2, _ = make_ui({})  # any prompt would fail
    rep = run_wizard(ui2, deps, only="region")
    assert rep.results["region"].status == "already" and cfg().read_bytes() == before


def test_invalid_code_is_asked_again(deps):
    ui, p, out = make_ui({"region code": ["XX", "IN"]})
    run_wizard(ui, deps, only="region")
    assert tomllib.loads(cfg().read_text())["safety"]["region"] == "IN"
    assert "not one of" in out.getvalue()


def test_existing_config_is_preserved_and_safety_table_extended(deps):
    cfg().parent.mkdir(parents=True, exist_ok=True)
    cfg().write_text('assistant_name = "Jarvis"\n\n[ports]\nmomentum = 9001\n\n[safety]\n# mine\nother = 1\n')
    ui, p, out = make_ui({"region code": "US"})
    run_wizard(ui, deps, only="region")
    data = tomllib.loads(cfg().read_text())
    assert data["safety"] == {"other": 1, "region": "US"}
    assert data["ports"]["momentum"] == 9001 and data["assistant_name"] == "Jarvis"
    assert "# mine" in cfg().read_text()


def test_unparseable_config_is_left_alone(deps):
    cfg().parent.mkdir(parents=True, exist_ok=True)
    cfg().write_text("this is = = not toml\n")
    ui, p, out = make_ui({"region code": "US"})
    rep = run_wizard(ui, deps, only="region")
    assert rep.results["region"].status == "failed"
    assert cfg().read_text() == "this is = = not toml\n"


def test_environment_region_counts_as_set(deps):
    deps.env["PA_SAFETY_REGION"] = "US"
    ui, p, out = make_ui({})
    assert run_wizard(ui, deps, only="region").results["region"].status == "already"
