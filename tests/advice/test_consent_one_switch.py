# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""After relationship advice was granted on /settings/advice, the answer said "the details
stay private" and an earlier reply pointed to `pa consent set`, so the setting looked like two switches.

Found: consent IS one stored value (settings key `consent`, ConsentStore), written by the page, `pa advice setup` and the
wizard through `advice_setup.apply_setup`, and read by `pa doctor` and the page. What split it in two:
1. the withheld notice told the user to allow health/relationship with `pa consent set`, which refused to allow them;
2. `pa consent set relationship allow` refused instead of running the same host-bound grant.
Now `pa consent set <health|relationship> allow --confirm <host>` is the same grant (same typed host name, same binding),
and the notice names the switch that really works. The count-only rule for relationship text (ADVICE-DESIGN section 5) is unchanged; the advice prompt says how to read such a count line."""

from __future__ import annotations

import pytest

from personal_assistant import llm_host
from personal_assistant.agent.prompt import advice_system_prompt
from personal_assistant.security import advice_setup as adv
from personal_assistant.security import cli as seccli
from personal_assistant.security import consent as c

from .conftest import LAN_URL

HOST_WORD = "192.168.1.20"


@pytest.fixture
def cli(conn, monkeypatch):
    monkeypatch.setattr(seccli, "_db", lambda: conn)
    monkeypatch.setattr(llm_host, "load_from_config", lambda *a, **k: None)
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    llm_host.set_from_url(LAN_URL)
    import argparse

    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    seccli.register(sub)

    def run(*argv):
        a = p.parse_args(list(argv))
        return a.func(a)

    return run


def test_consent_set_allow_relationship_is_the_advice_grant(conn, cli):
    assert cli("consent", "set", "relationship", "allow", "--confirm", HOST_WORD) == 0
    st = c.ConsentStore(conn)
    assert st.allowed("relationship")
    state = adv.status(conn)  # what the page, `pa advice show` and `pa doctor` read
    assert state["effective"]["relationship"] is True and state["reason"] == "ok"
    _cats, host, _g = st.stored()
    assert host == llm_host.current()  # bound to the model host, like the page


def test_consent_set_allow_keeps_the_other_grants(conn, cli):
    adv.apply_setup(conn, {"general", "health"}, HOST_WORD)
    assert cli("consent", "set", "relationship", "allow", "--confirm", HOST_WORD) == 0
    eff = c.ConsentStore(conn).get_all()
    assert eff["health"] and eff["relationship"] and eff["general"]
    assert not eff["startup"]  # was not chosen on the page: still not chosen


def test_consent_set_allow_relationship_needs_the_typed_host(conn, cli):
    assert cli("consent", "set", "relationship", "allow") == 1
    assert cli("consent", "set", "relationship", "allow", "--yes") == 1
    assert cli("consent", "set", "relationship", "allow", "--confirm", "10.0.0.9") == 1
    assert not c.ConsentStore(conn).allowed("relationship")


def test_consent_set_allow_needs_a_model_host(conn, cli):
    llm_host.set_from_url(None)
    assert cli("consent", "set", "relationship", "allow", "--confirm", HOST_WORD) == 1
    assert not c.ConsentStore(conn).allowed("relationship")


def test_deny_from_either_surface_is_seen_by_the_other(conn, cli):
    adv.apply_setup(conn, {"general", "relationship"}, HOST_WORD)
    assert cli("consent", "set", "relationship", "deny") == 0
    assert adv.status(conn)["effective"]["relationship"] is False
    assert cli("consent", "set", "relationship", "allow", "--confirm", HOST_WORD) == 0
    adv.revoke(conn)
    assert not c.ConsentStore(conn).allowed("relationship")


def test_withheld_notice_names_the_switch_that_works():
    only_bound = c.withheld_notice({"relationship": 1})
    assert "`pa consent set`" not in only_bound.split("Health and relationship")[0], only_bound
    assert "`pa advice setup`" in only_bound
    mixed = c.withheld_notice({"relationship": 1, "finance": 2})
    assert "`pa consent set`" in mixed and "`pa advice setup`" in mixed


def test_advice_prompt_reads_a_count_line_as_existence_only():
    p = advice_system_prompt("Jarvis", __import__("datetime").datetime(2026, 12, 23, 10, 0))
    assert "details stay private" in p and "own question" in p
