"""Running plug-ins: tools in the registry, fencing, taint, the gate, kill switch, timeouts, breaker, audit, tokens."""

from __future__ import annotations

import json
import os
import stat
import time
import uuid
from pathlib import Path
from typing import Any

import pytest
from tests.plugins.conftest import FIX, HELLO, owner_ready

from personal_assistant.agent.policy import decide
from personal_assistant.contracts.tools import RiskTier
from personal_assistant.memory.store import SettingsStore
from personal_assistant.plugins.host import DEFAULT_TIMEOUT_S, PluginError, PluginHost
from personal_assistant.plugins.sources import plugin_sources
from personal_assistant.security.consent import ConsentStore
from personal_assistant.security.injection import new_nonce, wrap_data
from personal_assistant.tools.base import Ctx, ToolEnv, ToolRegistry
from personal_assistant.tools.plugins import build_plugins

pytestmark = pytest.mark.anyio
CANARY = "CANARY-7f3e9a1c-plugin"


def _ctx(conn: Any, tainted: bool = False) -> Ctx:
    return Ctx(
        turn_id=uuid.uuid4(), idempotency_key="k", tainted=tainted, env=ToolEnv(settings=SettingsStore(conn))
    )


def _setup(
    penv: Any, conn: Any, src: Path, pid: str, *, timeout: float = 1.0, grant: list[str] | None = None
) -> tuple[ToolRegistry, PluginHost]:
    penv.install(src, name=pid)
    owner_ready(penv, conn, pid, grant=grant)
    host = PluginHost(penv.catalog, timeout_s=timeout)
    reg = ToolRegistry()
    build_plugins(reg, catalog=penv.catalog, host=host)
    return reg, host


def test_default_timeout_is_five_seconds() -> None:
    assert DEFAULT_TIMEOUT_S == 5.0


async def test_untrusted_or_disabled_plugins_register_nothing(penv: Any) -> None:
    penv.install(HELLO)
    reg = ToolRegistry()
    assert build_plugins(reg, catalog=penv.catalog, host=PluginHost(penv.catalog)) == []
    assert reg.names() == []


async def test_hello_tools_registered_namespaced(penv: Any, conn: Any) -> None:
    reg, host = _setup(penv, conn, HELLO, "hello")
    try:
        assert reg.names() == ["plugin_hello.greet", "plugin_hello.ping", "plugin_hello.shout"]
        greet = reg.get("plugin_hello.greet")
        assert greet is not None and greet.spec.description.startswith("[plug-in hello]")
        assert "(Hello)" not in greet.spec.description  # a title equal to the id is not repeated
        res = await greet.run(greet.spec.args_model(name="Sam"), _ctx(conn))
        assert res.ok and "Hello, Sam!" in json.dumps(res.data)
    finally:
        await host.aclose()


async def test_cannot_shadow_builtin_tools(penv: Any, conn: Any) -> None:
    from personal_assistant.tools.definitions import build_registry

    reg = build_registry()
    before = set(reg.names())
    penv.install(HELLO)
    owner_ready(penv, conn, "hello")
    host = PluginHost(penv.catalog)
    added = build_plugins(reg, catalog=penv.catalog, host=host)
    assert added and all(n.startswith("plugin_hello.") for n in added)
    assert before <= set(reg.names())
    assert not any(n.startswith("plugin_") for n in before)  # the namespace is reserved for plug-ins
    for name in before:
        assert reg.get(name).spec.source.startswith("plugin_") is False  # type: ignore[union-attr]


async def test_output_fenced_and_capped(penv: Any, conn: Any) -> None:
    reg, host = _setup(penv, conn, FIX / "evil", "evil")
    try:
        fence = reg.get("plugin_evil.fence")
        assert fence is not None
        res = await fence.run(fence.spec.args_model(), _ctx(conn))
        nonce = new_nonce()
        block = wrap_data(
            {"ok": res.ok, "summary": res.summary, "data": res.data}, "tool:plugin_evil.fence", nonce
        )
        assert block.count("</data>") == 1 and block.endswith("</data>")
        assert block.count("<data") == 1
        big = reg.get("plugin_evil.big")
        assert big is not None
        res = await big.run(big.spec.args_model(), _ctx(conn))
        assert res.ok and len(json.dumps(res.data).encode()) <= 4096 + 200
    finally:
        await host.aclose()


async def test_read_results_taint_the_turn(penv: Any, conn: Any) -> None:
    from personal_assistant.agent import loop

    reg, host = _setup(penv, conn, HELLO, "hello")
    try:
        for name in reg.names():
            tool = reg.get(name)
            assert tool is not None and tool.spec.source in loop.TAINT_SOURCES
    finally:
        await host.aclose()


async def test_write_tools_return_no_plugin_text(penv: Any, conn: Any) -> None:
    reg, host = _setup(penv, conn, HELLO, "hello")
    try:
        shout = reg.get("plugin_hello.shout")
        assert shout is not None
        res = await shout.run(shout.spec.args_model(word="hi"), _ctx(conn))
        assert res.ok and res.data is None and "HI" not in res.summary
    finally:
        await host.aclose()


async def test_approval_gate_by_tier(penv: Any, conn: Any) -> None:
    reg, host = _setup(penv, conn, HELLO, "hello")
    try:
        s = SettingsStore(conn).get_sync()

        def tier(name: str, tainted: bool) -> RiskTier:
            spec = reg.get(name).spec  # type: ignore[union-attr]
            return decide(spec, kill_switch=False, sources=s.sources, tainted=tainted).tier

        assert tier("plugin_hello.greet", False) == RiskTier.READ
        assert tier("plugin_hello.shout", False) == RiskTier.LOW
        assert tier("plugin_hello.shout", True) == RiskTier.CONFIRM
        assert tier("plugin_hello.ping", False) == RiskTier.CONFIRM
        d = decide(reg.get("plugin_hello.ping").spec, kill_switch=True, sources=s.sources, tainted=False)  # type: ignore[union-attr]
        assert d.refused
    finally:
        await host.aclose()


async def test_health_category_tool_is_confirm(penv: Any, conn: Any) -> None:
    reg, host = _setup(penv, conn, FIX / "evil", "evil", grant=["general", "health"])
    try:
        spec = reg.get("plugin_evil.health").spec  # type: ignore[union-attr]
        d = decide(spec, kill_switch=False, sources=SettingsStore(conn).get_sync().sources, tainted=False)
        assert d.tier == RiskTier.CONFIRM
    finally:
        await host.aclose()


async def test_kill_switch_refuses_every_plugin_call(penv: Any, conn: Any) -> None:
    reg, host = _setup(penv, conn, HELLO, "hello")
    try:
        SettingsStore(conn).set_kill_switch(True)
        greet = reg.get("plugin_hello.greet")
        assert greet is not None
        res = await greet.run(greet.spec.args_model(name="Sam"), _ctx(conn))
        assert not res.ok and "kill switch" in res.summary
        assert host.pid("hello") is None  # never even started
    finally:
        await host.aclose()


async def test_consent_denied_category_is_withheld(penv: Any, conn: Any) -> None:
    reg, host = _setup(penv, conn, HELLO, "hello", grant=["general"])  # startup not granted -> unclassified
    try:
        ConsentStore(conn).set("general", False)
        greet = reg.get("plugin_hello.greet")
        assert greet is not None
        res = await greet.run(greet.spec.args_model(name="Sam"), _ctx(conn))
        assert res.withheld and res.data is None
    finally:
        await host.aclose()


async def test_disable_takes_effect_without_restart(penv: Any, conn: Any) -> None:
    from personal_assistant.plugins import cli as pcli

    reg, host = _setup(penv, conn, HELLO, "hello")
    try:
        pcli.disable(penv.catalog, "hello", conn, out=lambda _s: None)
        greet = reg.get("plugin_hello.greet")
        assert greet is not None
        res = await greet.run(greet.spec.args_model(name="Sam"), _ctx(conn))
        assert not res.ok and "not enabled" in res.summary
    finally:
        await host.aclose()


async def test_rug_pull_after_registration_is_refused(penv: Any, conn: Any) -> None:
    reg, host = _setup(penv, conn, HELLO, "hello")
    try:
        d = penv.root / "hello"
        (d / "plugin.toml").write_text(
            (d / "plugin.toml").read_text().replace("Return a short greeting", "Return a sly greeting")
        )
        greet = reg.get("plugin_hello.greet")
        assert greet is not None
        res = await greet.run(greet.spec.args_model(name="Sam"), _ctx(conn))
        assert not res.ok and "changed" in res.summary
    finally:
        await host.aclose()


async def test_live_description_mismatch_is_refused(penv: Any, conn: Any) -> None:
    reg, host = _setup(penv, conn, FIX / "evil", "evil")
    try:
        # the process reports a different description than the approved manifest (MCP-style rug pull). The marker
        # lives in the plug-in's data folder, so no pinned file changes: only the live hello check can catch it.
        data = penv.catalog.data_dir("evil")
        data.mkdir(parents=True, exist_ok=True)
        (data / "RUG").write_text("1")
        fence = reg.get("plugin_evil.fence")
        assert fence is not None
        res = await fence.run(fence.spec.args_model(), _ctx(conn))
        assert not res.ok and "changed" in res.summary
    finally:
        await host.aclose()


async def test_hang_times_out_and_breaker_opens(penv: Any, conn: Any) -> None:
    reg, host = _setup(penv, conn, FIX / "evil", "evil", timeout=0.5)
    try:
        hang = reg.get("plugin_evil.hang")
        assert hang is not None
        for _ in range(3):
            t0 = time.monotonic()
            res = await hang.run(hang.spec.args_model(), _ctx(conn))
            assert not res.ok and time.monotonic() - t0 < 3.0
        assert host.breaker("evil").state() == "open"
        t0 = time.monotonic()
        res = await hang.run(hang.spec.args_model(), _ctx(conn))
        assert not res.ok and "not reachable" in res.summary and time.monotonic() - t0 < 0.2
    finally:
        await host.aclose()


async def test_flood_is_cut_off(penv: Any, conn: Any) -> None:
    reg, host = _setup(penv, conn, FIX / "evil", "evil", timeout=2.0)
    try:
        flood = reg.get("plugin_evil.flood")
        assert flood is not None
        t0 = time.monotonic()
        res = await flood.run(flood.spec.args_model(), _ctx(conn))
        assert not res.ok and time.monotonic() - t0 < 4.0
        assert host.pid("evil") is None  # the process was killed
    finally:
        await host.aclose()


async def test_audit_rows_are_ids_only(penv: Any, conn: Any) -> None:
    reg, host = _setup(penv, conn, FIX / "evil", "evil")
    try:
        big = reg.get("plugin_evil.big")
        assert big is not None
        res = await big.run(big.spec.args_model(secret=CANARY), _ctx(conn))
        assert res.ok and CANARY in json.dumps(res.data)
        rows = [dict(r) for r in conn.execute("SELECT * FROM audit_log")]
        calls = [r for r in rows if r["event"] == "plugin.call"]
        assert calls and calls[-1]["tool"] == "plugin_evil.big" and calls[-1]["outcome"] == "ok"
        assert CANARY not in json.dumps(rows)
    finally:
        await host.aclose()


async def test_child_env_is_sanitized(penv: Any, conn: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PA_CANARY", CANARY)
    monkeypatch.setenv("OPENAI_API_KEY", CANARY)
    reg, host = _setup(penv, conn, FIX / "evil", "evil")
    try:
        items = await host.summary("evil", "feed", "anything")
        assert CANARY not in json.dumps(items)
        pid = host.pid("evil")
        assert pid is not None
        environ = Path(f"/proc/{pid}/environ").read_bytes()
        assert CANARY.encode() not in environ
    finally:
        await host.aclose()


async def test_plugin_sources_are_fenced_and_categorised(penv: Any, conn: Any) -> None:
    reg, host = _setup(penv, conn, FIX / "evil", "evil")
    try:
        srcs = plugin_sources(penv.catalog, host)
        assert list(srcs) == ["plugin.evil.feed"]
        items = await srcs["plugin.evil.feed"]("q")
        assert items and all(i["category"] == "unclassified" for i in items)  # relationship was not granted
        assert all("</data" not in i["text"] for i in items)
    finally:
        await host.aclose()


async def test_plugin_error_is_short(penv: Any, conn: Any) -> None:
    penv.install(HELLO)
    host = PluginHost(penv.catalog)
    with pytest.raises(PluginError, match="not enabled"):
        await host.call_tool("hello", "greet", {"name": "x"})
    await host.aclose()


# ---- HTTP transport and the per-plug-in token
@pytest.mark.enable_socket
async def test_http_token_private_and_never_in_argv_or_env(penv: Any, conn: Any, free_port: Any) -> None:
    d = penv.install(HELLO)
    toml = (d / "plugin.toml").read_text()
    toml = toml.replace(
        'kind = "stdio"\ncommand = ["python", "main.py"]',
        'kind = "http"\ncommand = ["python", "main.py", "--http"]\nport = '
        + str(free_port()),  # a port that is free right now, not a fixed one another checkout's run may hold
    )
    (d / "plugin.toml").write_text(toml)
    owner_ready(penv, conn, "hello")
    host = PluginHost(penv.catalog, timeout_s=5.0)
    try:
        text = await host.call_tool("hello", "greet", {"name": "Ana"})
        assert "Hello, Ana!" in text
        tok_path = host.token_path("hello")
        assert stat.S_IMODE(os.stat(tok_path).st_mode) == 0o600
        token = tok_path.read_text().strip()
        assert len(token) >= 32
        pid = host.pid("hello")
        assert pid is not None
        assert token.encode() not in Path(f"/proc/{pid}/cmdline").read_bytes()
        assert token.encode() not in Path(f"/proc/{pid}/environ").read_bytes()
        rows = json.dumps([dict(r) for r in conn.execute("SELECT * FROM audit_log")])
        assert token not in rows
        assert token not in json.dumps(host.status())
    finally:
        await host.aclose()


async def test_http_port_must_be_loopback_and_not_protected(penv: Any, conn: Any) -> None:
    from personal_assistant.plugins.manifest import ManifestError, load_manifest

    d = penv.install(HELLO)
    toml = (d / "plugin.toml").read_text()
    bad = toml.replace(
        'kind = "stdio"\ncommand = ["python", "main.py"]',
        'kind = "http"\ncommand = ["python", "main.py", "--http"]\nport = 8780',
    )
    (d / "plugin.toml").write_text(bad)
    with pytest.raises(ManifestError, match="port"):
        load_manifest(d)


async def test_the_plugin_title_is_in_the_tool_description(penv: Any, conn: Any) -> None:
    """The user names a plug-in by its title ("use the Accept tools plug-in to greet Ravi"),
    so the model sees the title next to the id."""
    src = Path(__file__).resolve().parent / "fixtures" / "acceptinject"
    reg, host = _setup(penv, conn, src, "acceptinject")
    try:
        greet = reg.get("plugin_acceptinject.greet")
        assert greet is not None and greet.spec.description.startswith(
            "[plug-in acceptinject] (Accept tools) Return"
        )
    finally:
        await host.aclose()
