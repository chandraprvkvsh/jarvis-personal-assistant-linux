# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Advice setup: confirmation, audit row hygiene, and `pa advice setup|show|revoke`."""

from __future__ import annotations

import json

import pytest

from personal_assistant import llm_host
from personal_assistant.cli import main
from personal_assistant.security import advice_setup as adv
from personal_assistant.security import consent as c

from .conftest import LAN_HOST, LAN_URL


def _audit_dump(conn) -> str:
    # every column except the timestamp: a Unix time such as 1798000771 contains "8000" (the port this test looks for)
    return json.dumps(
        [{k: r[k] for k in r.keys() if k != "ts"} for r in conn.execute("SELECT * FROM audit_log")]
    )


def test_health_and_relationship_need_the_typed_confirmation(conn):
    llm_host.set_from_url(LAN_URL)
    for bad in ("", "21", "20", "192.168.1.21", "yes"):
        with pytest.raises(adv.AdviceSetupError):
            adv.apply_setup(conn, {"health"}, bad)
    assert not c.ConsentStore(conn).allowed("health")
    assert (
        conn.execute("SELECT COUNT(*) FROM audit_log WHERE event='consent.advice_setup'").fetchone()[0] == 0
    )
    adv.apply_setup(conn, {"health"}, " 192.168.1.20 ")
    assert c.ConsentStore(conn).allowed("health")


def test_general_and_startup_need_no_confirmation(conn):
    llm_host.set_from_url(LAN_URL)
    res = adv.apply_setup(conn, {"general", "startup"}, "")
    assert res.categories == ["general", "startup"]


def test_hostname_confirmation_is_the_host_name(conn):
    llm_host.set_from_url("https://qwen.lan/v1")
    with pytest.raises(adv.AdviceSetupError):
        adv.apply_setup(conn, {"relationship"}, "lan")
    adv.apply_setup(conn, {"relationship"}, "QWEN.lan")


def test_no_model_refuses_setup(conn):
    with pytest.raises(adv.AdviceSetupError):
        adv.apply_setup(conn, {"general"}, "")


def test_unknown_category_refused(conn):
    llm_host.set_from_url(LAN_URL)
    with pytest.raises(adv.AdviceSetupError):
        adv.apply_setup(conn, {"finance"}, "")  # finance is not an advice category


def test_audit_row_has_names_class_and_hash_only(conn):
    llm_host.set_from_url(LAN_URL)
    adv.apply_setup(conn, {"general", "health"}, "192.168.1.20")
    adv.revoke(conn)
    rows = conn.execute(
        "SELECT event, detail_json FROM audit_log WHERE event LIKE 'consent.advice%' ORDER BY id"
    ).fetchall()
    assert [r["event"] for r in rows] == ["consent.advice_setup", "consent.advice_revoke"]
    d = json.loads(rows[0]["detail_json"])
    assert d == {"categories": "general,health", "host_class": "lan", "host_sha8": llm_host.sha8(LAN_HOST)}
    assert len(d["host_sha8"]) == 8
    dump = _audit_dump(conn)
    for secret in ("192.168", LAN_HOST, "8000", "confirm"):
        assert secret not in dump


def test_status_never_contains_the_address(conn):
    llm_host.set_from_url(LAN_URL)
    adv.apply_setup(conn, {"general", "startup", "health"}, "192.168.1.20")
    st = adv.status(conn)
    assert "192.168" not in json.dumps(st) and "8000" not in json.dumps(st)
    assert st["badge"] == "Advice: general, startup, health @ private LAN host"


# ---- CLI


@pytest.fixture
def cli_env(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("LLM_BASE_URL", LAN_URL)
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_MODEL", "m")


def test_cli_setup_show_revoke(cli_env, capsys):
    assert main(["advice", "show"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("Advice: general, startup @ private LAN host") and "health        deny" in out
    assert main(["advice", "setup", "--categories", "health"]) == 1  # no confirmation
    assert "confirmation" in capsys.readouterr().err
    assert (
        main(["advice", "setup", "--categories", "general,startup,health", "--confirm", "192.168.1.20"]) == 0
    )
    capsys.readouterr()
    assert main(["advice", "show"]) == 0
    out = capsys.readouterr().out
    assert "Advice: general, startup, health @ private LAN host" in out and "192.168" not in out
    assert main(["consent", "show"]) == 0 and "health        allow" in capsys.readouterr().out
    assert main(["advice", "revoke"]) == 0
    capsys.readouterr()
    main(["consent", "show"])
    out = capsys.readouterr().out
    assert "health        deny" in out and "startup       deny" in out and "general       allow" in out


def test_cli_setup_needs_flags_when_not_interactive(cli_env, capsys):
    assert main(["advice", "setup"]) == 1
    assert "not interactive" in capsys.readouterr().err


def test_cli_setup_without_a_model(cli_env, capsys, monkeypatch):
    monkeypatch.delenv("LLM_BASE_URL")
    assert main(["advice", "setup", "--categories", "general"]) == 1
    assert "no model" in capsys.readouterr().err


def test_typed_confirmation_is_the_full_host_name_like_the_wizard(conn):
    """`pa advice setup`, the settings page and `pa setup` all need the FULL host typed (not its last part)."""
    import pytest as _pytest

    from personal_assistant import llm_host
    from personal_assistant.security.advice_setup import AdviceSetupError, apply_setup

    llm_host.set_from_url("http://192.168.1.20:8000/v1")
    assert llm_host.confirm_word(llm_host.current()) == "192.168.1.20"
    for wrong in ("20", "1.20", "168.1.20", "192.168.1.2", ""):
        with _pytest.raises(AdviceSetupError):
            apply_setup(conn, {"general", "health"}, wrong)
    assert "health" in apply_setup(conn, {"general", "health"}, " 192.168.1.20 ").categories
    llm_host.set_from_url("https://model-box.lan/v1")
    assert llm_host.confirm_word(llm_host.current()) == "model-box.lan"
