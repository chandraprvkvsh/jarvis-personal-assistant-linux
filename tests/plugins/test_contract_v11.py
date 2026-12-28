"""Plug-in contract 1.1: error pass-through, the user-only display channel, per-tool timeouts, per-call categories and
the user's category override, protocol negotiation and backwards compatibility with protocol 1 plug-ins."""

from __future__ import annotations

import asyncio
import json
import os
import re
import stat
import time
import uuid
from pathlib import Path
from typing import Any

import pytest
from tests.plugins.conftest import FIX, HELLO, owner_ready

from personal_assistant.contracts.tools import RiskTier
from personal_assistant.memory.store import SettingsStore
from personal_assistant.plugins import cli as pcli
from personal_assistant.plugins.host import PluginHost
from personal_assistant.plugins.manifest import ManifestError, load_manifest, surface, surface_hash
from personal_assistant.security.consent import ConsentStore
from personal_assistant.tools.base import Ctx, ToolEnv, ToolRegistry
from personal_assistant.tools.plugins import build_plugins

pytestmark = pytest.mark.anyio
MODERN = FIX / "modern"
ANSI = re.compile(r"\x1b")
CTRL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff]")


def _ctx(conn: Any) -> Ctx:
    return Ctx(
        turn_id=uuid.uuid4(), idempotency_key="k", tainted=False, env=ToolEnv(settings=SettingsStore(conn))
    )


def _setup(
    penv: Any,
    conn: Any,
    src: Path = MODERN,
    pid: str = "modern",
    *,
    timeout: float = 0.5,
    grant: list[str] | None = None,
) -> tuple[ToolRegistry, PluginHost]:
    penv.install(src, name=pid)
    owner_ready(penv, conn, pid, grant=grant)
    host = PluginHost(penv.catalog, timeout_s=timeout)
    reg = ToolRegistry()
    build_plugins(reg, catalog=penv.catalog, host=host)
    return reg, host


async def _run(reg: ToolRegistry, conn: Any, tool_name: str, /, **args: Any) -> Any:
    tool = reg.get(tool_name)
    assert tool is not None, tool_name
    return await tool.run(tool.spec.args_model(**args), _ctx(conn))


def _audit(conn: Any) -> list[dict[str, Any]]:
    return [dict(r) for r in conn.execute("SELECT * FROM audit_log ORDER BY id")]


def _edit(d: Path, old: str, new: str) -> None:
    t = (d / "plugin.toml").read_text()
    assert old in t, old
    (d / "plugin.toml").write_text(t.replace(old, new, 1))


# --------------------------------------------------------------------------- manifest: protocol, timeout_s, owner_only
def test_protocol_versions(penv: Any) -> None:
    d = penv.install(MODERN)
    assert load_manifest(d).protocol == "1.1"
    assert load_manifest(penv.install(HELLO)).protocol == "1"
    _edit(d, 'protocol = "1.1"', "protocol = 1.1")  # a TOML float is the same version
    assert load_manifest(d).protocol == "1.1"
    for bad in (
        "protocol = 2",
        'protocol = "2"',
        'protocol = "1.10"',
        "protocol = true",
        'protocol = "1.1 "',
    ):
        t = (d / "plugin.toml").read_text()
        t = re.sub(r"(?m)^protocol = .*$", bad, t)
        (d / "plugin.toml").write_text(t)
        with pytest.raises(ManifestError, match="protocol"):
            load_manifest(d)


def test_tool_timeout_default_bounds_and_needs_v11(penv: Any) -> None:
    d = penv.install(MODERN)
    m = load_manifest(d)
    assert m.tool("slow").timeout_s == 4  # type: ignore[union-attr]
    assert m.tool("peek").timeout_s is None  # type: ignore[union-attr]  # default: the host's (5 s)
    for bad in ("timeout_s = 0", "timeout_s = 61", 'timeout_s = "5"', "timeout_s = true", "timeout_s = 0.5"):
        d2 = penv.install(MODERN, name="moderna")
        _edit(d2, "timeout_s = 4", bad)
        (d2 / "plugin.toml").write_text(
            (d2 / "plugin.toml").read_text().replace('id = "modern"', 'id = "moderna"')
        )
        with pytest.raises(ManifestError, match="timeout_s"):
            load_manifest(d2)
        import shutil

        shutil.rmtree(d2)
    # a protocol 1 manifest cannot use 1.1 keys (an old host would refuse them; the version says what is inside)
    h = penv.install(HELLO)
    _edit(h, 'tier = "read"\ncategory = "general"', 'tier = "read"\ncategory = "general"\ntimeout_s = 10')
    with pytest.raises(ManifestError, match='protocol = "1.1"'):
        load_manifest(h)


def test_owner_only_only_on_confirm_tools(penv: Any) -> None:
    d = penv.install(MODERN)
    m = load_manifest(d)
    assert m.tool("propose").owner_only is True and m.tool("peek").owner_only is False  # type: ignore[union-attr]
    _edit(
        d,
        'tier = "confirm"\ncategory = "general"\nowner_only = true',
        'tier = "read"\ncategory = "general"\nowner_only = true',
    )
    with pytest.raises(ManifestError, match="owner_only"):
        load_manifest(d)
    _edit(d, "owner_only = true", 'owner_only = "yes"')
    with pytest.raises(ManifestError, match="owner_only"):
        load_manifest(d)


def test_v1_surface_and_hash_are_unchanged(penv: Any) -> None:
    """Upgrading the console must not turn every trusted protocol-1 plug-in into `changed`."""
    m = load_manifest(penv.install(HELLO))
    s = surface(m)
    assert set(s) == {
        "id",
        "title",
        "version",
        "description",
        "transport",
        "network",
        "tools",
        "sources",
        "files",
    }
    assert all(set(t) == {"name", "description", "tier", "category", "schema"} for t in s["tools"])
    # 1.1 fields are part of what the user approves (a changed timeout or owner_only is a change)
    mm = load_manifest(penv.install(MODERN))
    h = surface_hash(mm)
    _edit(penv.root / "modern", "timeout_s = 4", "timeout_s = 5")
    assert surface_hash(load_manifest(penv.root / "modern")) != h


# --------------------------------------------------------------------------- 1: error pass-through
async def test_plugin_error_text_reaches_the_model_cleaned_capped_and_tainting(penv: Any, conn: Any) -> None:
    from personal_assistant.agent.loop import taints

    reg, host = _setup(penv, conn)
    try:
        res = await _run(reg, conn, "plugin_modern.fail")
        tool = reg.get("plugin_modern.fail")
        assert tool is not None and tool.spec.tier == RiskTier.READ and taints(tool.spec.source)
        # the loop taints a turn on an ok READ from a plug-in source: the error is delivered as DATA on that path
        assert res.ok and res.data["code"] == "plugin_error"
        err = res.data["error"]
        assert "could not read the file" in err.lower()
        assert len(err) <= 300
        assert "Traceback" not in err and 'File "' not in err and "secret_function" not in err
        assert not ANSI.search(err) and not CTRL.search(err)
        assert "</data" not in err and "<data" not in err and "<" not in err
        assert "ValueError: the file could not be parsed" in err  # the last line of a traceback is kept
        assert "plugin_error" in res.summary or "error" in res.summary
        rows = _audit(conn)
        call = [r for r in rows if r["event"] == "plugin.call"][-1]
        assert call["outcome"] == "error" and json.loads(call["detail_json"])["reason"] == "plugin_error"
        assert "Could not read" not in json.dumps(rows)
        # the user view keeps more (1 KB), still cleaned and without the traceback frames
        rec = penv.catalog.last_result("modern")["tools"]["fail"]
        assert rec["ok"] is False and rec["code"] == "plugin_error"
        assert 300 < len(rec["error"].encode()) <= 1024 + 20
        assert "Traceback" not in rec["error"] and 'File "' not in rec["error"]
        assert not ANSI.search(rec["error"]) and not CTRL.search(rec["error"].replace("\n", ""))
    finally:
        await host.aclose()


async def test_write_tool_error_text_goes_to_the_owner_only(penv: Any, conn: Any) -> None:
    reg, host = _setup(penv, conn)
    try:
        res = await _run(reg, conn, "plugin_modern.fail_write")
        assert not res.ok and "WRITE-ERROR-CANARY" not in json.dumps(res.model_dump(mode="json"))
        rec = penv.catalog.last_result("modern")["tools"]["fail_write"]
        assert "WRITE-ERROR-CANARY" in rec["error"]
    finally:
        await host.aclose()


async def test_error_text_of_a_denied_category_is_withheld(penv: Any, conn: Any) -> None:
    reg, host = _setup(penv, conn)
    try:
        ConsentStore(conn).set("general", False)
        res = await _run(reg, conn, "plugin_modern.fail")
        assert res.withheld and res.data is None
    finally:
        await host.aclose()


async def test_error_codes_are_stable_words(penv: Any, conn: Any) -> None:
    from personal_assistant.plugins.host import ERROR_CODES

    assert {
        "timeout",
        "breaker_open",
        "changed",
        "failed",
        "plugin_error",
        "busy",
        "disabled",
        "invalid",
    } <= ERROR_CODES
    reg, host = _setup(penv, conn)
    try:
        res = await _run(reg, conn, "plugin_modern.fail")
        assert res.data["code"] in ERROR_CODES
    finally:
        await host.aclose()


# --------------------------------------------------------------------------- 2: owner-only display channel
async def test_owner_text_never_reaches_the_model_and_is_audited_by_size(penv: Any, conn: Any) -> None:
    reg, host = _setup(penv, conn)
    try:
        res = await _run(reg, conn, "plugin_modern.peek")
        dumped = json.dumps(res.model_dump(mode="json"))
        assert res.ok and "peek visible" in dumped and "OWNER-CANARY-1" not in dumped
        rec = penv.catalog.last_result("modern")["tools"]["peek"]
        assert rec["owner_text"] == "OWNER-CANARY-1 line one\nline two"
        rows = _audit(conn)
        assert "OWNER-CANARY-1" not in json.dumps(rows)
        sized = [r for r in rows if r["event"] == "plugin.owner_text"]
        assert sized and json.loads(sized[-1]["detail_json"])["count"] == len(rec["owner_text"].encode())
    finally:
        await host.aclose()


async def test_owner_only_confirm_tool_text_goes_to_the_owner_view_sanitised_and_capped(
    penv: Any, conn: Any
) -> None:
    reg, host = _setup(penv, conn)
    try:
        res = await _run(reg, conn, "plugin_modern.propose")
        dumped = json.dumps(res.model_dump(mode="json"))
        assert res.ok and "PROPOSE-CANARY" not in dumped and "TEXT-CANARY" not in dumped
        assert "screen" in res.summary or "console" in res.summary
        rec = penv.catalog.last_result("modern")["tools"]["propose"]
        txt = rec["owner_text"]
        assert "TEXT-CANARY" in txt and "PROPOSE-CANARY" in txt
        assert len(txt.encode()) <= 8 * 1024 + 20
        assert not ANSI.search(txt) and not CTRL.search(txt.replace("\n", "").replace("\t", ""))
        assert "\r" not in txt
        assert "<script>" in txt  # kept as text: escaped where it is rendered (textContent / terminal)
        rows = _audit(conn)
        assert "PROPOSE-CANARY" not in json.dumps(rows) and "TEXT-CANARY" not in json.dumps(rows)
    finally:
        await host.aclose()


async def test_last_result_file_is_private_and_tamper_safe(penv: Any, conn: Any) -> None:
    reg, host = _setup(penv, conn)
    try:
        await _run(reg, conn, "plugin_modern.peek")
        p = penv.catalog.last_result_path("modern")
        assert stat.S_IMODE(os.stat(p).st_mode) == 0o600
        os.unlink(p)
        os.mkfifo(p, 0o600)
        t0 = time.monotonic()
        assert penv.catalog.last_result("modern") == {"tools": {}}  # a FIFO never hangs the reader
        assert time.monotonic() - t0 < 1.0
        os.unlink(p)
        os.symlink("/etc/hostname", p)
        assert penv.catalog.last_result("modern") == {"tools": {}}
    finally:
        await host.aclose()


async def test_cli_result_shows_owner_text_without_terminal_escapes(penv: Any, conn: Any) -> None:
    reg, host = _setup(penv, conn)
    try:
        await _run(reg, conn, "plugin_modern.propose")
        lines: list[str] = []
        assert pcli.result(penv.catalog, "modern", out=lines.append) == 0
        text = "\n".join(lines)
        assert "PROPOSE-CANARY" in text and "plugin.modern.propose" in text
        assert not ANSI.search(text)
        assert pcli.result(penv.catalog, "nosuch", out=lines.append) == 1
    finally:
        await host.aclose()


async def test_last_result_api_needs_session_and_same_origin(penv: Any, conn: Any) -> None:
    from fastapi.testclient import TestClient

    from personal_assistant.app import create_app
    from personal_assistant.security import auth

    reg, host = _setup(penv, conn)
    try:
        await _run(reg, conn, "plugin_modern.peek")
    finally:
        await host.aclose()
    origin = "http://127.0.0.1:8780"  # a header value only: nothing connects to this port
    app = create_app(fake=True, auth=True)
    app.state.plugin_catalog = penv.catalog
    cl = TestClient(app, base_url=origin, follow_redirects=False)
    url = "/api/v1/plugins/modern/last-result"
    assert cl.get(url, headers={"Origin": origin}).status_code == 401  # no session
    tok = auth.create_login_token()
    assert cl.get(f"/auth?t={tok}").status_code == 303
    assert cl.get(url).status_code == 403  # no Origin and no Sec-Fetch-Site: not the console page
    assert cl.get(url, headers={"Origin": "http://evil.example"}).status_code == 403
    r = cl.get(url, headers={"Origin": origin})
    assert r.status_code == 200 and r.headers.get("cache-control") == "no-store"
    body = r.json()
    assert body["tools"]["peek"]["owner_text"].startswith("OWNER-CANARY-1")
    assert cl.get(url, headers={"Sec-Fetch-Site": "same-origin"}).status_code == 200
    assert cl.get("/api/v1/plugins/nosuch/last-result", headers={"Origin": origin}).status_code == 404
    assert cl.post(url, headers={"Origin": origin}).status_code in (403, 405)


# --------------------------------------------------------------------------- 3: per-tool timeout
async def test_per_tool_timeout_lets_a_slow_tool_finish(penv: Any, conn: Any) -> None:
    reg, host = _setup(penv, conn, timeout=0.5)  # the host default is shorter than the tool's 1.5 s
    try:
        slow = reg.get("plugin_modern.slow")
        assert slow is not None and slow.spec.timeout_s >= 4
        res = await _run(reg, conn, "plugin_modern.slow")
        assert res.ok and "slow done" in json.dumps(res.data)
        assert host.breaker("modern").state() == "closed"
    finally:
        await host.aclose()


async def test_a_call_waiting_behind_a_slow_one_is_busy_not_a_failure(penv: Any, conn: Any) -> None:
    reg, host = _setup(penv, conn, timeout=0.5)
    try:
        await _run(reg, conn, "plugin_modern.peek")  # started
        pid = host.pid("modern")
        slow = asyncio.create_task(_run(reg, conn, "plugin_modern.slow"))
        await asyncio.sleep(0.1)
        res = await _run(reg, conn, "plugin_modern.peek")
        assert not res.ok and "busy" in res.summary
        done = await slow
        assert done.ok, done.summary  # the slow call was not killed by the waiting one
        assert host.pid("modern") == pid
        assert host.breaker("modern").snapshot().get("failures", 0) == 0
    finally:
        await host.aclose()


# --------------------------------------------------------------------------- 4: per-call category and owner override
async def test_per_call_category_can_only_be_stricter(penv: Any, conn: Any) -> None:
    reg, host = _setup(penv, conn, grant=["startup"])
    try:
        # equal or less strict than the declared startup: the declared category holds
        for label in ("startup", "general", "none"):
            res = await _run(reg, conn, "plugin_modern.labelled", label=label)
            assert res.ok and not res.withheld and f"labelled {label}" in json.dumps(res.data), label
        # stricter: health is denied by default, so the answer is withheld
        res = await _run(reg, conn, "plugin_modern.labelled", label="health")
        assert res.withheld and res.data is None
        # unknown words are unclassified: always denied
        res = await _run(reg, conn, "plugin_modern.labelled", label="bogus")
        assert res.withheld and res.data is None
        # finance is stricter than startup: it follows the user's finance consent
        ConsentStore(conn).set("finance", False)
        res = await _run(reg, conn, "plugin_modern.labelled", label="finance")
        assert res.withheld
        rows = _audit(conn)
        assert any(
            r["event"] == "plugin.call" and json.loads(r["detail_json"] or "{}").get("category") == "health"
            for r in rows
        )
    finally:
        await host.aclose()


async def test_owner_category_override(penv: Any, conn: Any) -> None:
    reg, host = _setup(penv, conn, grant=["general", "startup"])
    try:
        h_before = penv.catalog.info("modern").hash
        lines: list[str] = []
        assert pcli.category(penv.catalog, "modern", "finance", conn, out=lines.append) == 0, lines
        info = penv.catalog.info("modern")
        assert (
            info.status == "ready" and info.hash == h_before
        )  # no re-trust: the pinned surface did not change
        assert penv.catalog.effective_category("modern", "startup") == "finance"
        assert penv.catalog.effective_category("modern", "general") == "finance"
        # never loosens and never rescues an ungranted category
        assert penv.catalog.effective_category("modern", "health") == "unclassified"
        ConsentStore(conn).set("finance", False)
        res = await _run(reg, conn, "plugin_modern.peek")
        assert res.withheld
        rows = [r for r in _audit(conn) if r["event"] == "plugin.category"]
        assert rows and json.loads(rows[-1]["detail_json"]) == {"source": "modern", "category": "finance"}
        # lowering below the declared category has no effect
        assert pcli.category(penv.catalog, "modern", "general", conn, out=lines.append) == 0
        assert penv.catalog.effective_category("modern", "startup") == "startup"
        assert pcli.category(penv.catalog, "modern", "nonsense", conn, out=lines.append) == 1
        assert pcli.category(penv.catalog, "modern", "unclassified", conn, out=lines.append) == 1
        assert pcli.category(penv.catalog, "modern", None, conn, out=lines.append) == 0  # --clear
        assert penv.catalog.state.get("modern").category_override is None
        assert pcli.category(penv.catalog, "nosuch", "finance", conn, out=lines.append) == 1
    finally:
        await host.aclose()


def test_override_survives_retrust_and_is_shown(penv: Any, conn: Any) -> None:
    penv.install(MODERN)
    owner_ready(penv, conn, "modern", grant=["general", "startup"])
    assert pcli.category(penv.catalog, "modern", "finance", conn, out=lambda _s: None) == 0
    owner_ready(penv, conn, "modern", grant=["general", "startup"])
    assert penv.catalog.state.get("modern").category_override == "finance"
    lines: list[str] = []
    pcli.show(penv.catalog, "modern", out=lines.append)
    assert any("override" in ln and "finance" in ln for ln in lines)


def test_tampered_override_fails_closed(penv: Any, conn: Any) -> None:
    penv.install(MODERN)
    owner_ready(penv, conn, "modern", grant=["general", "startup"])
    p = penv.state.path
    data = json.loads(p.read_text())
    data["plugins"]["modern"]["category_override"] = "made_up"
    p.write_text(json.dumps(data))
    assert penv.catalog.effective_category("modern", "startup") == "unclassified"


# --------------------------------------------------------------------------- 5: protocol negotiation and v1 compatibility
async def test_hello_advertises_the_host_protocol(penv: Any, conn: Any) -> None:
    reg, host = _setup(penv, conn)
    try:
        await _run(reg, conn, "plugin_modern.peek")
        params = json.loads((penv.catalog.data_dir("modern") / "hello-params.json").read_text())
        assert params["protocol"] == "1.1" and "1" in params["accepts"]
    finally:
        await host.aclose()


async def test_v11_manifest_with_v1_hello_is_refused(penv: Any, conn: Any) -> None:
    penv.install(MODERN)
    owner_ready(penv, conn, "modern")
    data = penv.catalog.data_dir("modern")
    data.mkdir(parents=True, exist_ok=True)
    (data / "OLDHELLO").write_text("1")
    host = PluginHost(penv.catalog, timeout_s=2.0)
    reg = ToolRegistry()
    build_plugins(reg, catalog=penv.catalog, host=host)
    try:
        res = await _run(reg, conn, "plugin_modern.peek")
        assert not res.ok and "changed" in res.summary
    finally:
        await host.aclose()


async def test_v1_plugin_still_works_and_owner_text_key_is_never_sent_to_the_model(
    penv: Any, conn: Any
) -> None:
    reg, host = _setup(penv, conn, HELLO, "hello", timeout=5.0)
    try:
        res = await _run(reg, conn, "plugin_hello.greet", name="Sam")
        assert res.ok and "Hello, Sam!" in json.dumps(res.data)
    finally:
        await host.aclose()
    from personal_assistant.plugins.host import split_result

    out = split_result({"text": "a", "owner_text": "SECRET", "extra": 1}, protocol="1")
    assert "SECRET" not in out.text and out.owner_text is None and out.category is None
    out = split_result({"text": "a", "owner_text": "SECRET", "category": "health"}, protocol="1.1")
    assert out.text == "a" and out.owner_text == "SECRET" and out.category == "health"
    out = split_result({"answer": 3, "owner_text": "SECRET"}, protocol="1.1")
    assert "SECRET" not in out.text and "answer" in out.text and out.owner_text == "SECRET"
