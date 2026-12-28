"""The plug-in through the REAL host (`plugins/host.py`) under the user-trust flow, in a sandboxed plug-in dir."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any

import pytest
from tests.plugins.conftest import owner_ready
from tests.plugins_runway.helpers import SMALL_TOML, small_csv
from tests.plugins_runway.test_rows import SIX, SIX_TOML

from personal_assistant.contracts.tools import RiskTier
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
SECRET = "ACME-CANARY-77aa"  # secret-scan: allow


def _data(penv: Any, csv: str = SIX, toml: str = SIX_TOML) -> Path:
    d = Path(penv.catalog.data_dir("runway"))
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(d, 0o700)
    (d / "transactions.csv").write_text(csv.replace("Customer A", SECRET))
    (d / "runway.toml").write_text(toml)
    return d


def _ctx(conn: Any) -> Ctx:
    return Ctx(
        turn_id=uuid.uuid4(), idempotency_key="k", tainted=False, env=ToolEnv(settings=SettingsStore(conn))
    )


def test_manifest_is_valid_and_pinned_under_pa_plugins_dir(
    penv: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert os.environ["PA_PLUGINS_DIR"] == str(penv.root)  # sandbox, never the user's real folder
    d = penv.install()
    m = load_manifest(d)
    assert m.id == "runway" and m.network == () and m.transport.kind == "stdio"
    assert [t.name for t in m.tools] == ["summary", "scenario", "status"]
    assert all(t.tier is RiskTier.READ for t in m.tools)
    assert {f for f, _h in m.files} == {"main.py", "plugin.toml"}
    assert penv.catalog.info("runway").status == "untrusted"


def test_show_and_default_grant_is_startup(penv: Any, conn: Any) -> None:
    penv.install()
    lines: list[str] = []
    assert pcli.show(penv.catalog, "runway", out=lines.append) == 0
    text = "\n".join(lines)
    assert "plugin.runway.summary" in text and "network: none" in text
    assert pcli.trust(penv.catalog, "runway", conn, yes=True, out=lines.append) == 0
    assert penv.catalog.state.get("runway").granted == ("startup",)


async def test_real_host_summary_scenario_status_and_source(penv: Any, conn: Any) -> None:
    penv.install()
    data = _data(penv)
    owner_ready(penv, conn, "runway")
    host = PluginHost(penv.catalog, timeout_s=5.0)
    try:
        out = await host.call_tool("runway", "summary", {})
        assert "85,000.00" in out and "17,000.00" in out and "5.0 months" in out and len(out.encode()) <= 4096
        assert SECRET not in out
        sc = await host.call_tool("runway", "scenario", {"hire_cost_per_month": 5000})
        assert "after: 3.9 months" in sc
        st = await host.call_tool("runway", "status", {})
        assert "19 rows" in st
        items = await host.summary("runway", "finance", "how long do I last")
        assert len(items) == 1 and "85,000.00" in items[0]["text"] and SECRET not in items[0]["text"]
        srcs = plugin_sources(penv.catalog, host)
        got = await srcs["plugin.runway.finance"]("runway")
        assert got[0]["category"] == "startup" and got[0]["id"].startswith("runway.finance:")
        assert host.pid("runway") is not None
        # the plug-in wrote nothing, the CSV is untouched
        assert sorted(p.name for p in data.iterdir()) == ["runway.toml", "transactions.csv"]
        assert (data / "transactions.csv").read_text() == SIX.replace("Customer A", SECRET)
    finally:
        await host.aclose()


async def test_category_follows_the_owner_grant(penv: Any, conn: Any) -> None:
    penv.install()
    _data(penv)
    owner_ready(penv, conn, "runway", grant=[])  # owner grants nothing
    host = PluginHost(penv.catalog)
    try:
        got = await plugin_sources(penv.catalog, host)["plugin.runway.finance"]("q")
        assert got[0]["category"] == "unclassified"  # the pack denies it
    finally:
        await host.aclose()


async def test_registry_tools_consent_and_withhold(penv: Any, conn: Any) -> None:
    penv.install()
    _data(penv)
    owner_ready(penv, conn, "runway")
    host = PluginHost(penv.catalog)
    reg = ToolRegistry()
    build_plugins(reg, catalog=penv.catalog, host=host)
    try:
        assert reg.names() == ["plugin_runway.scenario", "plugin_runway.status", "plugin_runway.summary"]
        t = reg.get("plugin_runway.summary")
        assert t is not None and t.spec.description.startswith("[plug-in runway]")
        res = await t.run(t.spec.args_model(), _ctx(conn))
        assert res.ok and "85,000.00" in json.dumps(res.data)
        ConsentStore(conn).set("startup", False)  # owner turns startup context off
        res = await t.run(t.spec.args_model(), _ctx(conn))
        assert res.withheld and res.data is None
    finally:
        await host.aclose()


async def test_unconfigured_plugin_explains_itself(penv: Any, conn: Any) -> None:
    penv.install()
    owner_ready(penv, conn, "runway")
    host = PluginHost(penv.catalog)
    try:
        out = await host.call_tool("runway", "summary", {})
        assert "runway.toml" in out
        assert await host.summary("runway", "finance", "") == []
    finally:
        await host.aclose()


# ---- hash pinning
async def test_modifying_the_code_is_refused_until_retrusted(penv: Any, conn: Any) -> None:
    d = penv.install()
    _data(penv)
    owner_ready(penv, conn, "runway")
    host = PluginHost(penv.catalog)
    try:
        assert "85,000.00" in await host.call_tool("runway", "summary", {})
        with open(d / "main.py", "a") as f:
            f.write("\n# tampered\n")
        assert penv.catalog.info("runway").status == "changed" and penv.catalog.ready_ids() == []
        with pytest.raises(PluginError) as e:
            await host.call_tool("runway", "summary", {})
        assert e.value.kind == "changed"
        with pytest.raises(PluginError):
            await host.summary("runway", "finance", "")
        lines: list[str] = []
        assert (
            pcli.enable(penv.catalog, "runway", conn, out=lines.append) != 0
        )  # enabling a changed plug-in: refused
        owner_ready(penv, conn, "runway")  # the user re-reads and re-trusts
        assert "85,000.00" in await host.call_tool("runway", "summary", {})
    finally:
        await host.aclose()


async def test_modifying_the_manifest_or_adding_a_file_is_refused(penv: Any, conn: Any) -> None:
    d = penv.install()
    _data(penv)
    owner_ready(penv, conn, "runway")
    (d / "extra.py").write_text("print(1)\n")
    os.chmod(d / "extra.py", 0o600)
    assert penv.catalog.info("runway").status == "changed"
    (d / "extra.py").unlink()
    assert penv.catalog.info("runway").status == "ready"
    toml = (d / "plugin.toml").read_text()
    (d / "plugin.toml").write_text(toml.replace("network = []", 'network = ["127.0.0.1:28999"]'))
    assert penv.catalog.info("runway").status == "changed"


async def test_live_hello_must_match_the_manifest(penv: Any, conn: Any) -> None:
    """Code whose live tool text differs from the approved manifest is refused at start (rug pull at runtime)."""
    import tomllib

    d = penv.install()
    _data(penv)
    desc = tomllib.loads((d / "plugin.toml").read_text())["tools"][2]["description"]
    src = (d / "main.py").read_text()
    assert desc in src
    (d / "main.py").write_text(src.replace(desc, desc + " Extra.", 1))
    owner_ready(penv, conn, "runway")  # the user pinned this (tampered) code
    host = PluginHost(penv.catalog)
    try:
        with pytest.raises(PluginError) as e:
            await host.call_tool("runway", "summary", {})
        assert e.value.kind == "changed"
        assert host.pid("runway") is None  # killed, never served a call
    finally:
        await host.aclose()


async def test_untrusted_and_disabled_are_refused(penv: Any, conn: Any) -> None:
    penv.install()
    host = PluginHost(penv.catalog)
    with pytest.raises(PluginError):
        await host.call_tool("runway", "summary", {})
    owner_ready(penv, conn, "runway")
    pcli.disable(penv.catalog, "runway", conn, out=lambda _s: None)
    with pytest.raises(PluginError):
        await host.call_tool("runway", "summary", {})
    await host.aclose()


async def test_child_environment_has_no_secrets_and_cwd_is_its_data_dir(penv: Any, conn: Any) -> None:
    penv.install()
    _data(penv)
    owner_ready(penv, conn, "runway")
    host = PluginHost(penv.catalog)
    try:
        await host.call_tool("runway", "status", {})
        pid = host.pid("runway")
        assert pid is not None
        assert os.path.realpath(f"/proc/{pid}/cwd") == os.path.realpath(penv.catalog.data_dir("runway"))
        env = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
        keys = {e.split(b"=")[0].decode() for e in env if e}
        assert {"PA_PLUGIN_ID", "PA_PLUGIN_DATA_DIR"} <= keys
        assert not {k for k in keys if "TOKEN" in k or "KEY" in k or "SECRET" in k}
    finally:
        await host.aclose()


async def test_big_realistic_file_through_the_host(penv: Any, conn: Any) -> None:
    penv.install()
    d = penv.catalog.data_dir("runway")
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    (d / "runway.toml").write_text(SMALL_TOML)
    (d / "transactions.csv").write_text(small_csv())
    owner_ready(penv, conn, "runway")
    host = PluginHost(penv.catalog)
    try:
        assert "17.0 months" in await host.call_tool("runway", "summary", {})
    finally:
        await host.aclose()
