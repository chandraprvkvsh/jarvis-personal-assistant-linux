# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Host-bound consent (tests 2-6 of section 8, at the consent layer)."""

from __future__ import annotations

import json

import pytest

from personal_assistant import llm_host
from personal_assistant.security import advice_setup as adv
from personal_assistant.security import consent as c

from .conftest import LAN_HOST, LAN_URL, make_rt

OTHER_URL = "http://192.168.1.99:8000/v1"


def _store_flat(conn, value: dict[str, object]) -> None:
    conn.execute(
        "INSERT INTO settings(key,value_json,updated_utc) VALUES('consent',?,1) "
        "ON CONFLICT(key) DO UPDATE SET value_json=excluded.value_json",
        (json.dumps(value),),
    )


def test_host_id_is_scheme_canonical_host_port():
    assert llm_host.host_id_for(LAN_URL) == (LAN_HOST, "lan")
    assert llm_host.host_id_for("HTTPS://Qwen.Lan/v1") == ("https://qwen.lan:443", "https")
    assert llm_host.host_id_for("http://[::1]:5/v1") == ("http://[::1]:5", "loopback")
    assert llm_host.host_id_for("http://8.8.8.8/v1") is None  # refused by llm_url: no host id
    assert llm_host.set_from_url("http://8.8.8.8/v1") is None and llm_host.current() is None
    assert llm_host.set_from_url(None) is None


def test_before_setup_sensitive_denied_others_keep_values(conn):
    llm_host.set_from_url(LAN_URL)
    st = c.ConsentStore(conn)
    assert st.get_all() == {
        "health": False,
        "relationship": False,
        "startup": True,
        "finance": True,
        "general": True,
    }
    st.set("startup", False)
    assert st.get_all()["startup"] is False and st.get_all()["general"] is True


def test_after_setup_granted_to_that_host(conn):
    llm_host.set_from_url(LAN_URL)
    adv.apply_setup(conn, {"general", "startup", "health", "relationship"}, "192.168.1.20")
    eff = c.ConsentStore(conn).get_all()
    assert eff["health"] and eff["relationship"] and eff["general"] and eff["startup"]


def test_host_change_reverts_sensitive_but_not_general(conn):
    llm_host.set_from_url(LAN_URL)
    adv.apply_setup(conn, {"general", "health", "relationship"}, "192.168.1.20")
    st = c.ConsentStore(conn)
    st.set("startup", False)
    llm_host.set_from_url(OTHER_URL)
    eff = st.get_all()
    assert not eff["health"] and not eff["relationship"]
    assert eff["general"] is True and eff["startup"] is False  # other categories keep their stored values
    assert st.advice_state()["reason"] == "moved" and st.advice_state()["needs_setup"]
    llm_host.set_from_url(LAN_URL)  # the model comes back: the grant is still bound to it
    assert st.allowed("health") and st.advice_state()["reason"] == "ok"


def test_scheme_or_port_change_counts_as_a_new_host(conn):
    llm_host.set_from_url(LAN_URL)
    adv.apply_setup(conn, {"health"}, "192.168.1.20")
    for url in ("http://192.168.1.20:8001/v1", "https://192.168.1.20:8000/v1"):
        llm_host.set_from_url(url)
        assert not c.ConsentStore(conn).allowed("health"), url


def test_no_model_reverts_sensitive(conn):
    llm_host.set_from_url(LAN_URL)
    adv.apply_setup(conn, {"general", "health"}, "192.168.1.20")
    llm_host.set_current(None)
    eff = c.ConsentStore(conn).get_all()
    assert not eff["health"] and eff["general"]
    assert c.ConsentStore(conn).advice_state()["reason"] == "no_model"


def test_revoke_mid_session_is_immediate(conn):
    llm_host.set_from_url(LAN_URL)
    adv.apply_setup(conn, {"general", "startup", "health", "relationship"}, "192.168.1.20")
    st = c.ConsentStore(conn)
    assert st.allowed("health")
    adv.revoke(conn)
    eff = st.get_all()  # the same store object, no restart
    assert eff == {
        "health": False,
        "relationship": False,
        "startup": False,
        "finance": False,
        "general": True,
    }
    assert st.stored()[1] is None  # binding dropped too


def test_legacy_flat_dict_is_unbound(conn):
    _store_flat(
        conn, {"health": True, "relationship": True, "startup": False, "finance": True, "general": True}
    )
    llm_host.set_from_url(LAN_URL)
    st = c.ConsentStore(conn)
    eff = st.get_all()
    assert eff["health"] is False and eff["relationship"] is False  # unbound: denied until Advice setup
    assert eff["startup"] is False and eff["general"] is True and eff["finance"] is True  # kept
    state = st.advice_state()
    assert state["reason"] == "unbound" and state["needs_setup"] is True
    assert "unbound" not in adv.banner_text(adv.status(conn)) and "Advice setup" in adv.banner_text(
        adv.status(conn)
    )


def test_migration_keeps_other_settings_and_setup_binds(conn):
    _store_flat(conn, {"health": True, "startup": False, "finance": False})
    llm_host.set_from_url(LAN_URL)
    st = c.ConsentStore(conn)
    st.set("general", False)  # any write migrates the value to the new shape
    raw = json.loads(conn.execute("SELECT value_json FROM settings WHERE key='consent'").fetchone()[0])
    assert set(raw) == {"cats", "host", "granted_utc"} and raw["host"] is None
    assert (
        raw["cats"]["startup"] is False
        and raw["cats"]["finance"] is False
        and raw["cats"]["general"] is False
    )
    assert raw["cats"]["health"] is True and not st.allowed("health")  # still unbound
    adv.apply_setup(conn, {"health"}, "192.168.1.20")
    assert st.allowed("health")


def test_cli_set_can_no_longer_allow_bound_categories(conn):
    """Review M2: `consent set` would bind a host without the typed confirmation, so it refuses health/relationship."""
    for url in (LAN_URL, None):
        llm_host.set_from_url(url)
        st = c.ConsentStore(conn)
        for cat in ("health", "relationship"):
            with pytest.raises(ValueError, match="pa advice setup"):
                st.set(cat, True)
            assert not st.allowed(cat)


def test_a_rebind_through_setup_never_carries_an_old_grant(conn):
    llm_host.set_from_url(LAN_URL)
    adv.apply_setup(conn, {"relationship"}, "192.168.1.20")
    st = c.ConsentStore(conn)
    assert st.allowed("relationship")
    llm_host.set_from_url(OTHER_URL)
    adv.apply_setup(conn, {"health"}, "192.168.1.99")
    assert st.allowed("health") and not st.allowed("relationship")


def test_withheld_notice_mentions_advice_setup_for_health_and_relationship_only():
    n = c.withheld_notice({"health": 1})
    assert "`pa consent set`" not in n and "`pa advice setup`" in n  # consent set cannot allow health
    assert "advice setup" not in c.withheld_notice({"startup": 1}).lower()


def test_gate_memories_follows_the_effective_value(tmp_path):
    rt, _ = make_rt(tmp_path)
    mem = rt.assistant.memory
    import asyncio

    async def go():
        m = await mem.create("QUILLFERN synthetic health fixture")
        await mem.update(m.id, pinned=True, share_with_llm=True)
        mem.set_category(m.id, "health")
        return m

    m = asyncio.run(go())
    store = c.ConsentStore(rt.conn)
    out = store.gate_memories([m], {m.id: "health"})
    assert out[0].text == c.PLACEHOLDER
    adv.apply_setup(rt.conn, {"health"}, "192.168.1.20")
    assert store.gate_memories([m], {m.id: "health"})[0].text == m.text
    llm_host.set_from_url(OTHER_URL)
    assert store.gate_memories([m], {m.id: "health"})[0].text == c.PLACEHOLDER
