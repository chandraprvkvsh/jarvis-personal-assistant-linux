# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
from __future__ import annotations

import argparse

import pytest

from personal_assistant import llm_host
from personal_assistant.firstrun import cli as fcli
from personal_assistant.firstrun.wizard import run_wizard
from personal_assistant.security import advice_setup
from personal_assistant.security.consent import ConsentStore

from .helpers import HTTPS_URL, make_ui

HOST = "models.lan"


@pytest.fixture
def with_model(deps):
    from personal_assistant import paths

    d = paths.sibling_config_dir()
    d.mkdir(parents=True, exist_ok=True)
    f = d / "llm.env"
    f.write_text(f"LLM_BASE_URL={HTTPS_URL}\nLLM_API_KEY=k\nLLM_MODEL=m\n")
    f.chmod(0o600)
    return deps


def stored(deps):
    return ConsentStore(deps.db_factory()).stored()


def test_default_is_no_and_nothing_is_written(with_model):
    ui, p, out = make_ui({"health and relationship notes": ""})
    rep = run_wizard(ui, with_model, only="advice")
    cats, host, _ = stored(with_model)
    assert cats["health"] is False and cats["relationship"] is False and host is None
    assert rep.results["advice"].status == "done"
    assert "clear text" in out.getvalue() or "bound to this model" in out.getvalue()


def test_explanation_names_the_binding_and_clear_text(with_model):
    ui, p, out = make_ui({"health and relationship notes": ""})
    run_wizard(ui, with_model, only="advice")
    text = out.getvalue()
    assert "this model host" in text and "http" in text and "LAN" in text


def test_typed_host_grants_and_binds_to_this_host(with_model):
    ui, p, out = make_ui(
        {
            "health and relationship notes": "y",
            "Allow health context": "y",
            "Allow relationship context": "n",
            "Type the host name": HOST,
        }
    )
    run_wizard(ui, with_model, only="advice")
    cats, host, granted = stored(with_model)
    assert cats["health"] is True and cats["relationship"] is False
    assert host == f"https://{HOST}:443" and granted
    assert cats["general"] is True and cats["startup"] is True  # untouched categories keep their values


def test_wrong_typed_host_grants_nothing(with_model):
    ui, p, out = make_ui(
        {
            "health and relationship notes": "y",
            "Allow health context": "y",
            "Allow relationship context": "y",
            "Type the host name": "wrong",
        }
    )
    rep = run_wizard(ui, with_model, only="advice")
    cats, host, _ = stored(with_model)
    assert cats["health"] is False and cats["relationship"] is False and host is None
    assert rep.results["advice"].status == "skipped"


def test_yes_flag_cannot_complete_consent(with_model, monkeypatch):
    called = []
    monkeypatch.setattr(advice_setup, "apply_setup", lambda *a, **k: called.append(1))
    ui, p, out = make_ui(
        {
            "health and relationship notes": "",
            "Allow health context": "",
            "Allow relationship context": "",
            "Type the host name": "",
        },
        yes=True,
    )
    run_wizard(ui, with_model, only="advice")
    assert called == []
    cats, host, _ = stored(with_model)
    assert not cats["health"] and not cats["relationship"]


def test_non_interactive_refuses_consent(with_model):
    ui, p, out = make_ui({}, interactive=False, yes=True)
    rep = run_wizard(ui, with_model, only="advice")
    assert rep.results["advice"].status == "refused"
    assert p.asked == []
    cats, host, _ = stored(with_model)
    assert not cats["health"] and host is None


def test_no_model_means_skipped(deps):
    ui, p, out = make_ui({})
    assert run_wizard(ui, deps, only="advice").results["advice"].status == "skipped"


def test_no_command_line_flag_can_grant_consent():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers()
    fcli.register(sub)
    flags = {o for sp in sub.choices.values() for a in sp._actions for o in a.option_strings}
    assert flags >= {"--check", "--json", "--yes"}
    assert not [f for f in flags if any(w in f for w in ("advice", "consent", "confirm", "grant", "health"))]


def test_host_restored_after_wizard(with_model):
    llm_host.set_current("https://before.example.com:443", "https")
    ui, p, out = make_ui({"health and relationship notes": ""})
    run_wizard(ui, with_model, only="advice")
    assert llm_host.current() == "https://before.example.com:443"
