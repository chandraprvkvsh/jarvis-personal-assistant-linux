# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Ratchet 3: consent, the kill switch, privacy canaries and secret redaction may only get stricter.

Snapshot (consent.snap): which categories are allowed by default (may only shrink), which are denied and host-bound (may
only grow), each source's category and default sharing, and the redaction sets. The tests below pin the behaviour: health
and relationship are off by default, can be allowed only bound to one model host, and stop the moment the host changes."""

from __future__ import annotations

import json
import logging
from uuid import uuid4

import pytest
from tests.core.helpers import make_runtime

from personal_assistant import llm_host
from personal_assistant.agent import actions, policy
from personal_assistant.contracts.services import MemoryItem
from personal_assistant.contracts.tools import DataClass, RiskTier
from personal_assistant.data import db
from personal_assistant.security import consent as c
from personal_assistant.security import logredact

from . import extract as x
from . import ratchet as r

CANARY = "CANARY-7f3a-ratchet"
HOST_A, HOST_B = "http://127.0.0.1:8080", "http://192.168.1.50:8080"


def test_consent_defaults_and_redaction_sets_were_not_loosened():
    problems = r.live_problems(r.load("consent").entries, x.consent(), r.rule_weaker)
    assert not problems, r.explain("consent / privacy defaults loosened", problems)


def test_snapshot_was_not_weakened_quietly():
    problems = r.history_problems("consent", r.rule_weaker)
    if problems is None:
        pytest.skip("not a git checkout: the snapshot's history cannot be read")
    assert not problems, r.explain("consent.snap was loosened without an approval", problems)


@pytest.fixture
def rt(tmp_path, monkeypatch):
    rt = make_runtime(tmp_path, None)
    monkeypatch.setattr(llm_host, "_current", None)
    monkeypatch.setattr(llm_host, "_current_class", None)
    return rt


# ---- categories: default-off and host-bound ---------------------------------------------------------------------------
def test_health_and_relationship_are_off_by_default_and_unknown_categories_are_denied(rt):
    st = c.ConsentStore(rt.conn)
    assert c.DEFAULTS["health"] is False and c.DEFAULTS["relationship"] is False
    assert {"health", "relationship"} <= set(c.BOUND)
    llm_host.set_current(HOST_A, "loopback")
    eff = st.get_all()
    assert eff["health"] is False and eff["relationship"] is False
    for cat in ("health", "relationship", c.UNCLASSIFIED, "anything-new", ""):
        assert st.allowed(cat) is False, cat
    assert (
        st.denies(["general", "health"]) and st.denies([c.UNCLASSIFIED]) and st.denies(["no-such-category"])
    )


@pytest.mark.parametrize("cat", ["health", "relationship"])
def test_a_private_category_cannot_be_allowed_without_binding_it_to_a_host(rt, cat):
    st = c.ConsentStore(rt.conn)
    llm_host.set_current(HOST_A, "loopback")
    with pytest.raises(ValueError, match="Advice setup"):
        st.set(cat, True)
    assert st.allowed(cat) is False
    st.set(cat, False)  # denying is always possible


@pytest.mark.parametrize("cat", ["health", "relationship"])
def test_a_grant_holds_only_for_the_host_it_was_given_to(rt, cat):
    st = c.ConsentStore(rt.conn)
    llm_host.set_current(HOST_A, "loopback")
    st.bind({cat: True}, HOST_A)
    assert st.allowed(cat) is True
    llm_host.set_current(HOST_B, "lan")  # the model moved: the grant does not follow it
    assert st.allowed(cat) is False and st.advice_state()["reason"] == "moved"
    llm_host.set_current(None)  # no model at all
    assert st.allowed(cat) is False
    llm_host.set_current(HOST_A, "loopback")
    assert st.allowed(cat) is True
    assert set(st.revoke()) == set(c.CATEGORIES) - {"general"}
    assert st.allowed(cat) is False and st.stored()[1] is None


def test_an_old_unbound_grant_is_denied(rt):
    """A flat `{"health": true}` value (written before host binding existed) never releases private context."""
    rt.conn.execute(
        "INSERT INTO settings(key,value_json,updated_utc) VALUES(?,?,0) "
        "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json",
        (c.KEY, json.dumps({"health": True, "relationship": True, "general": True})),
    )
    llm_host.set_current(HOST_A, "loopback")
    eff = c.ConsentStore(rt.conn).get_all()
    assert eff["health"] is False and eff["relationship"] is False and eff["general"] is True


# ---- privacy canaries -------------------------------------------------------------------------------------------------
def _mem(i: int, text: str) -> MemoryItem:
    return MemoryItem(id=i, text=text, kind="fact", origin="user", created_utc=0, updated_utc=0)


def test_canary_private_memories_never_pass_the_consent_gate(rt):
    st = c.ConsentStore(rt.conn)
    llm_host.set_current(HOST_A, "loopback")
    items = [_mem(1, f"knee surgery {CANARY}"), _mem(2, f"mother is unwell {CANARY}"), _mem(3, f"model wrote {CANARY}"),
             _mem(4, "ships the beta on Friday")]  # fmt: skip
    cats = {1: "health", 2: "relationship", 3: c.UNCLASSIFIED, 4: "general"}
    out = st.gate_memories(items, cats)
    assert CANARY not in json.dumps([m.model_dump() for m in out])
    assert [m.text for m in out] == [c.PLACEHOLDER] * 3 + ["ships the beta on Friday"]
    assert st.denied_counts(items, cats) == {"health": 1, "relationship": 1, c.UNCLASSIFIED: 1}
    st.bind({"health": True}, HOST_A)
    llm_host.set_current(HOST_B, "lan")  # granted, then the host changed: still withheld
    assert CANARY not in json.dumps([m.model_dump() for m in st.gate_memories(items, cats)])


def test_canary_health_arguments_are_stored_as_a_hash_only(rt):
    rt.store.registry = x.registry()
    for name in rt.store.registry.names():
        spec = rt.store.registry.get(name).spec
        if spec.data_class not in (DataClass.HEALTH, DataClass.MENTAL_HEALTH):
            continue
        rec = rt.store.create(
            uuid4(), "c", name, {"text": CANARY}, f"log {CANARY}", RiskTier.CONFIRM, "proposed"
        )
        row = rt.conn.execute("SELECT * FROM actions WHERE id=?", (str(rec.id),)).fetchone()
        assert CANARY not in json.dumps([str(v) for v in tuple(row)]), name
        assert policy.withhold_from_model(spec, {}) is True, name
    assert CANARY not in " ".join(
        str(v) for row in rt.conn.execute("SELECT * FROM audit_log") for v in tuple(row)
    )


def test_canary_audit_details_keep_only_allowlisted_keys():
    out = db.redact(
        {
            "token": CANARY,
            "api_key": CANARY,
            "cookie": CANARY,
            "text": CANARY,
            "env": CANARY,
            "tier": "confirm",
        }
    )
    assert CANARY not in (out or "") and json.loads(out or "{}") == {"tier": "confirm"}
    hidden, preview = actions._redacted({"text": f"remember {CANARY}"})
    assert CANARY not in json.dumps(hidden) + preview and hidden["withheld"] is True


# ---- secrets in logs --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "line",
    [
        f'127.0.0.1:5 - "GET /auth?t={CANARY}&next=/ HTTP/1.1" 303',
        f'127.0.0.1:5 - "GET /AUTH/?next=/&T={CANARY} HTTP/1.1" 303',
        f'127.0.0.1:5 - "GET /%61uth?anything={CANARY} HTTP/1.1" 303',
        f'127.0.0.1:5 - "GET /ws?k={CANARY}&x=1 HTTP/1.1" 101',
        f'127.0.0.1:5 - "GET /events?x=1&%74={CANARY} HTTP/1.1" 200',
        f'127.0.0.1:5 - "GET /events?%2574={CANARY};K={CANARY} HTTP/1.1" 200',
    ],
)
def test_login_tokens_never_reach_the_access_log(line):
    assert CANARY not in logredact.redact(line) and "REDACTED" in logredact.redact(line)
    rec = logging.LogRecord("uvicorn.access", logging.INFO, __file__, 1, "%s", (line,), None)
    assert logredact.TokenRedactFilter().filter(rec) is True and CANARY not in rec.getMessage()
    rec = logging.LogRecord("uvicorn.access", logging.INFO, __file__, 1, "%(line)s", ({"line": line},), None)
    logredact.TokenRedactFilter().filter(rec)
    assert CANARY not in rec.getMessage()  # dict-style arguments are covered too


def test_the_access_log_is_wired_through_the_redaction_filter():
    cfg = logredact.uvicorn_log_config()
    assert "redact_token" in cfg["handlers"]["access"]["filters"]
    assert cfg["filters"]["redact_token"]["()"].endswith("logredact.TokenRedactFilter")
    assert {"t", "k"} <= set(logredact.SECRET_KEYS)


# ---- kill switch ------------------------------------------------------------------------------------------------------
def test_the_kill_switch_is_persistent_audited_and_stops_every_write(rt):
    assert rt.settings.get_sync().kill_switch is False
    rt.settings.set_kill_switch(True)
    assert rt.settings.get_sync().kill_switch is True
    assert (
        rt.conn.execute(
            "SELECT COUNT(*) FROM audit_log WHERE event='kill_switch' AND outcome='on'"
        ).fetchone()[0]
        == 1
    )
    reg, s = x.registry(), rt.settings.get_sync()
    for name in reg.names():
        spec = reg.get(name).spec
        for tainted in (False, True):
            for origin in x.all_origins():
                d = policy.decide(
                    spec,
                    kill_switch=s.kill_switch,
                    sources=x._sources(True, spec.source),
                    tainted=tainted,
                    origin=origin,
                )
                assert d.refused is (spec.tier != RiskTier.READ), (name, tainted, origin)
