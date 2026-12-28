"""The plug-in through the REAL host (`plugins/host.py`) under the user-trust flow, in a sandboxed PA_PLUGINS_DIR."""

from __future__ import annotations

import json
import os
import re
import uuid
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from tests.plugins.conftest import owner_ready
from tests.plugins_health.helpers import CANARY, TODAY, base_rows, csv_text
from tests.plugins_health.test_apple_fixtures import iphone_week

from personal_assistant import llm_host
from personal_assistant.contracts.tools import DataClass, RiskTier
from personal_assistant.memory.store import SettingsStore
from personal_assistant.plugins import cli as pcli
from personal_assistant.plugins.catalog import PluginError
from personal_assistant.plugins.host import PluginHost
from personal_assistant.plugins.manifest import load_manifest
from personal_assistant.plugins.sources import plugin_sources
from personal_assistant.security.consent import ConsentStore
from personal_assistant.tools.base import Ctx, ToolEnv, ToolRegistry
from personal_assistant.tools.plugins import build_plugins

pytestmark = pytest.mark.anyio
GRANT = ["health"]
# The plug-in runs in its own process and reads the real date, so the fixture week is shifted to end yesterday, as it
# does on TODAY; without this the 7-day window drifted past the data when the date rolled over.
# Read per test, not at import: a long suite can cross midnight between collection and the test.
SHIFT = date.today() - TODAY


def _d(iso: str) -> str:
    return (date.fromisoformat(iso) + SHIFT).isoformat()


def _week() -> bytes:
    xml = iphone_week().decode()
    return re.sub(r"\b2026-12-\d\d\b", lambda m: _d(m.group(0)), xml).encode()


def _data(penv: Any, xml: bytes | None = None) -> Path:
    d = Path(penv.catalog.data_dir("health"))
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(d, 0o700)
    (d / "export.xml").write_bytes(xml if xml is not None else _week())
    return d


def _ctx(conn: Any) -> Ctx:
    return Ctx(
        turn_id=uuid.uuid4(), idempotency_key="k", tainted=False, env=ToolEnv(settings=SettingsStore(conn))
    )


@pytest.fixture(autouse=True)
def _shift_now(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(globals(), "SHIFT", date.today() - TODAY)


@pytest.fixture(autouse=True)
def _no_host() -> Any:
    llm_host.set_current(None)
    yield
    llm_host.set_current(None)


def test_manifest_is_valid_and_pinned_under_pa_plugins_dir(penv: Any) -> None:
    assert os.environ["PA_PLUGINS_DIR"] == str(penv.root)  # sandbox, never the user's real folder
    d = penv.install()
    m = load_manifest(d)
    assert m.id == "health" and m.network == () and m.transport.kind == "stdio"
    assert {t.name: t.tier for t in m.tools} == {
        "summary": RiskTier.READ,
        "status": RiskTier.READ,
        "propose_logs": RiskTier.CONFIRM,
    }
    assert {t.category for t in m.tools} == {"health"} and [(s.name, s.category) for s in m.sources] == [
        ("health_summary", "health")
    ]
    assert {f for f, _h in m.files} == {"main.py", "plugin.toml"}
    assert penv.catalog.info("health").status == "untrusted"


def test_health_is_not_granted_unless_the_owner_names_it(penv: Any, conn: Any) -> None:
    penv.install()
    lines: list[str] = []
    assert pcli.show(penv.catalog, "health", out=lines.append) == 0
    text = "\n".join(lines)
    assert (
        "plugin.health.propose_logs" in text and "plugin.health.summary" in text and "network: none" in text
    )
    assert pcli.trust(penv.catalog, "health", conn, yes=True, out=lines.append) == 0
    assert penv.catalog.state.get("health").granted == ()  # default grant excludes health
    assert penv.catalog.effective_category("health", "health") == "unclassified"
    assert pcli.trust(penv.catalog, "health", conn, yes=True, grant=GRANT, out=lines.append) == 0
    assert penv.catalog.effective_category("health", "health") == "health"


async def test_real_host_summary_status_propose_and_source(penv: Any, conn: Any) -> None:
    penv.install()
    data = _data(penv)
    owner_ready(penv, conn, "health", grant=GRANT)
    host = PluginHost(penv.catalog, timeout_s=5.0)
    try:
        s = await host.call_tool("health", "summary", {"window": "7"})
        assert "6.6" in s and "8083" in s and "58.7" in s and len(s.encode()) <= 4096
        st = await host.call_tool("health", "status", {})
        assert "0 rows could not be parsed" in st and _d("2026-12-16") in st and _d("2026-12-21") in st
        # protocol 1.1: proposals are owner_text of an owner_only tool: no model text at all, owner view only
        assert await host.call_tool("health", "propose_logs", {"days": 7, "metric": "sleep"}) == ""
        pr = penv.catalog.last_result("health")["tools"]["propose_logs"]["owner_text"]
        assert f"Sleep 5.5 h on {_d('2026-12-20')}" in pr and "nothing has been written" in pr.lower()
        items = await host.summary("health", "health_summary", "how did I sleep")
        assert [i["id"] for i in items] == ["sleep", "heart", "activity", "weight"]
        srcs = plugin_sources(penv.catalog, host)
        got = await srcs["plugin.health.health_summary"]("q")
        assert {g["category"] for g in got} == {"health"}
        assert all(g["id"].startswith("health.health_summary:") for g in got)
        everything = s + st + pr + json.dumps(items)
        assert CANARY not in everything and "Watch" not in everything
        assert host.pid("health") is not None
        # read-only: the export and the folder are untouched
        assert sorted(p.name for p in data.iterdir()) == ["export.xml"]
        assert (data / "export.xml").read_bytes() == _week()
    finally:
        await host.aclose()


async def test_source_is_denied_to_the_pack_without_the_owners_grant(penv: Any, conn: Any) -> None:
    penv.install()
    _data(penv)
    owner_ready(penv, conn, "health", grant=[])
    host = PluginHost(penv.catalog)
    try:
        got = await plugin_sources(penv.catalog, host)["plugin.health.health_summary"]("q")
        assert {g["category"] for g in got} == {"unclassified"}
    finally:
        await host.aclose()


async def test_registry_tools_health_consent_is_host_bound_and_proposals_never_reach_the_model(
    penv: Any, conn: Any
) -> None:
    penv.install()
    _data(penv)
    owner_ready(penv, conn, "health", grant=GRANT)
    host = PluginHost(penv.catalog)
    reg = ToolRegistry()
    build_plugins(reg, catalog=penv.catalog, host=host)
    try:
        assert reg.names() == ["plugin_health.propose_logs", "plugin_health.status", "plugin_health.summary"]
        summ = reg.get("plugin_health.summary")
        prop = reg.get("plugin_health.propose_logs")
        assert summ is not None and prop is not None
        assert summ.spec.data_class is DataClass.HEALTH and prop.spec.data_class is DataClass.HEALTH
        assert prop.spec.tier is RiskTier.CONFIRM and summ.spec.tier is RiskTier.READ
        # 1. no Advice setup: health is withheld from the model
        res = await summ.run(summ.spec.args_model(), _ctx(conn))
        assert res.withheld and res.data is None
        # 2. `pa consent set` cannot allow health
        with pytest.raises(ValueError):
            ConsentStore(conn).set("health", True)
        # 3. host-bound Advice setup done: summary numbers reach the model
        llm_host.set_current("host-a", "lan")
        ConsentStore(conn).bind({"health": True}, "host-a")
        res = await summ.run(summ.spec.args_model(), _ctx(conn))
        assert res.ok and not res.withheld and "6.6" in json.dumps(res.data)
        # 4. the model moves to another host: withheld again
        llm_host.set_current("host-b", "lan")
        res = await summ.run(summ.spec.args_model(), _ctx(conn))
        assert res.withheld and res.data is None
        # the proposal tool (CONFIRM tier) returns only the host's one-line summary: no plug-in text via a write
        res = await prop.run(prop.spec.args_model(days=7), _ctx(conn))
        assert res.ok and res.data is None and "Sleep" not in res.summary and "done" in res.summary
        assert "pa plugins result health" in res.summary  # the user is told where to read them
        owner = penv.catalog.last_result("health")["tools"]["propose_logs"]["owner_text"]
        assert "Sleep" in owner and "Sleep" not in json.dumps(res.model_dump(mode="json"))
        rows = json.dumps([dict(r) for r in conn.execute("SELECT * FROM audit_log")])
        assert "Sleep" not in rows and "plugin.owner_text" in rows
        assert "days" in prop.preview(prop.spec.args_model(days=7))
    finally:
        await host.aclose()


async def test_unconfigured_plugin_explains_itself(penv: Any, conn: Any) -> None:
    penv.install()
    owner_ready(penv, conn, "health", grant=GRANT)
    host = PluginHost(penv.catalog)
    try:
        out = await host.call_tool("health", "summary", {})
        assert "export.xml" in out and "health.toml" in out
        assert await host.summary("health", "health_summary", "") == []
    finally:
        await host.aclose()


async def test_invalid_tool_arguments_answer_in_plain_text(penv: Any, conn: Any) -> None:
    penv.install()
    _data(penv, csv_text(base_rows()).encode())  # a CSV in export.xml's place: refused, in words
    owner_ready(penv, conn, "health", grant=GRANT)
    host = PluginHost(penv.catalog)
    try:
        out = await host.call_tool("health", "summary", {})
        assert "xml" in out.lower() and CANARY not in out
    finally:
        await host.aclose()


# ---- hash pinning
async def test_modifying_the_code_is_refused_until_retrusted(penv: Any, conn: Any) -> None:
    d = penv.install()
    _data(penv)
    owner_ready(penv, conn, "health", grant=GRANT)
    host = PluginHost(penv.catalog)
    try:
        assert "6.6" in await host.call_tool("health", "summary", {"window": "7"})
        with open(d / "main.py", "a") as f:
            f.write("\n# tampered\n")
        assert penv.catalog.info("health").status == "changed" and penv.catalog.ready_ids() == []
        with pytest.raises(PluginError) as e:
            await host.call_tool("health", "summary", {})
        assert e.value.kind == "changed"
        with pytest.raises(PluginError):
            await host.summary("health", "health_summary", "")
        lines: list[str] = []
        assert pcli.enable(penv.catalog, "health", conn, out=lines.append) != 0
        owner_ready(penv, conn, "health", grant=GRANT)
        assert "6.6" in await host.call_tool("health", "summary", {"window": "7"})
    finally:
        await host.aclose()


async def test_modifying_the_manifest_or_adding_a_file_is_refused(penv: Any, conn: Any) -> None:
    d = penv.install()
    _data(penv)
    owner_ready(penv, conn, "health", grant=GRANT)
    (d / "extra.py").write_text("print(1)\n")
    os.chmod(d / "extra.py", 0o600)
    assert penv.catalog.info("health").status == "changed"
    (d / "extra.py").unlink()
    assert penv.catalog.info("health").status == "ready"
    toml = (d / "plugin.toml").read_text()
    (d / "plugin.toml").write_text(toml.replace("network = []", 'network = ["127.0.0.1:28999"]'))
    assert penv.catalog.info("health").status == "changed"
    (d / "plugin.toml").write_text(toml.replace('tier = "confirm"', 'tier = "read"'))
    # never silently downgraded; with owner_only (protocol 1.1) a read tier is refused outright
    assert penv.catalog.info("health").status in ("changed", "invalid")


async def test_live_hello_must_match_the_manifest(penv: Any, conn: Any) -> None:
    import tomllib

    d = penv.install()
    _data(penv)
    desc = tomllib.loads((d / "plugin.toml").read_text())["tools"][1]["description"]
    src = (d / "main.py").read_text()
    assert desc in src
    (d / "main.py").write_text(src.replace(desc, desc + " Extra.", 1))
    owner_ready(penv, conn, "health", grant=GRANT)  # the user pinned this (tampered) code
    host = PluginHost(penv.catalog)
    try:
        with pytest.raises(PluginError) as e:
            await host.call_tool("health", "summary", {})
        assert e.value.kind == "changed" and host.pid("health") is None
    finally:
        await host.aclose()


async def test_untrusted_and_disabled_are_refused(penv: Any, conn: Any) -> None:
    penv.install()
    host = PluginHost(penv.catalog)
    with pytest.raises(PluginError):
        await host.call_tool("health", "summary", {})
    owner_ready(penv, conn, "health", grant=GRANT)
    pcli.disable(penv.catalog, "health", conn, out=lambda _s: None)
    with pytest.raises(PluginError):
        await host.call_tool("health", "summary", {})
    await host.aclose()


async def test_child_environment_has_no_secrets_and_cwd_is_its_data_dir(penv: Any, conn: Any) -> None:
    penv.install()
    _data(penv)
    owner_ready(penv, conn, "health", grant=GRANT)
    host = PluginHost(penv.catalog)
    try:
        await host.call_tool("health", "status", {})
        pid = host.pid("health")
        assert pid is not None
        assert os.path.realpath(f"/proc/{pid}/cwd") == os.path.realpath(penv.catalog.data_dir("health"))
        env = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
        keys = {e.split(b"=")[0].decode() for e in env if e}
        assert {"PA_PLUGIN_ID", "PA_PLUGIN_DATA_DIR"} <= keys
        assert not {k for k in keys if "TOKEN" in k or "KEY" in k or "SECRET" in k}
    finally:
        await host.aclose()


async def test_hostile_xml_through_the_host_is_refused_in_words(penv: Any, conn: Any) -> None:
    bomb = (
        b'<?xml version="1.0"?><!DOCTYPE HealthData [<!ENTITY a "lol"><!ENTITY b "&a;&a;&a;&a;">]>'
        b'<HealthData><Record type="x" value="&b;"/></HealthData>'
    )
    penv.install()
    _data(penv, bomb)
    owner_ready(penv, conn, "health", grant=GRANT)
    host = PluginHost(penv.catalog)
    try:
        out = await host.call_tool("health", "summary", {})
        assert "entit" in out.lower() and "lol" not in out
        assert await host.summary("health", "health_summary", "") == []
    finally:
        await host.aclose()
