"""Doctor, core part. Results are dicts {name, status: ok|warn|fail, detail}; nothing secret is printed."""

from __future__ import annotations

import asyncio
import json
import os
import sqlite3
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from personal_assistant import paths
from personal_assistant.adapters.base import EXPECTED_VERSIONS, source_cfgs
from personal_assistant.agent.llm import LLMClient, LLMError
from personal_assistant.config import ConfigError, LLMConfig, load_llm_config
from personal_assistant.data.db import LATEST
from personal_assistant.llm_url import check_llm_endpoint

Result = dict[str, str]
_LOCAL = {"127.0.0.1", "localhost", "::1"}


def _r(name: str, status: str, detail: str) -> Result:
    return {"name": name, "status": status, "detail": detail}


def check_database() -> Result:
    p = paths.db_path()
    if not p.exists():
        return _r("Database", "ok", "not created yet (created on first start)")
    try:
        c = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        v = int(c.execute("PRAGMA user_version").fetchone()[0])
        c.close()
    except sqlite3.Error as exc:
        return _r("Database", "fail", f"cannot read: {type(exc).__name__}")
    if v > LATEST:
        return _r("Database", "fail", f"schema {v} is newer than this app ({LATEST})")
    return _r("Database", "ok" if v == LATEST else "warn", f"schema version {v} (latest {LATEST})")


def check_permissions() -> Result:
    from personal_assistant.security import fsperms

    problems = fsperms.audit()
    if not problems:
        return _r("File permissions", "ok", "assistant folders are 0700 and its files 0600")
    return _r("File permissions", "warn", "; ".join(problems[:3]) + " (pa serve tightens these on start)")


def check_advice(cfg: LLMConfig | None) -> Result:
    """Advice mode state. Read only: never creates or writes the database, and never sets the process-level model host
    (only `build_runtime` and the out-of-server CLI commands do; consent stays bound to the model actually in use).

    Inside the server the live host is reported. In a separate `pa doctor` process (no live host) the configured host is
    used for the report only. When the configuration names another host than the one running, that is a warning: the
    running model keeps its grant and the new host gets nothing until a restart and `pa advice setup`."""
    from personal_assistant import llm_host
    from personal_assistant.security import advice_setup
    from personal_assistant.security.consent import ConsentStore

    live = llm_host.current()
    got = llm_host.host_id_for(cfg.base_url) if cfg else None
    cfg_host = got[0] if got else None
    view = live if live is not None else cfg_host
    conn: sqlite3.Connection | None = None
    try:
        p = paths.db_path()
        if p.exists():
            conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
            conn.row_factory = sqlite3.Row
        if conn is None:
            st = advice_setup.status(None)
        else:
            st = ConsentStore(conn).advice_state(host=view)
            st["categories"] = [c for c in advice_setup.ADVICE_CATEGORIES if st["effective"].get(c)]
            st["host_label"] = advice_setup.host_label(
                st["host_class"] if st["host_class"] != "none" else None
            )
            st["banner"] = advice_setup.banner_text(st)
            st["badge"] = advice_setup.badge_text(st)
    except sqlite3.Error as exc:
        return _r("Advice mode", "warn", f"cannot read consent: {type(exc).__name__}")
    finally:
        if conn is not None:
            conn.close()
    detail = st["badge"]
    if live is not None and cfg_host != live:
        return _r(
            "Advice mode",
            "warn",
            f"{detail}. The model configuration changed since the assistant started; consent stays with the running "
            "model. Restart the assistant, then run `pa advice setup` for the new host",
        )
    if st["banner"]:
        return _r(
            "Advice mode", "warn", f"{detail}. {st['banner'].replace('on screen', 'with `pa advice setup`')}"
        )
    return _r("Advice mode", "ok", detail)


def check_crisis_screen(cfg: LLMConfig | None) -> Result:
    """Whether the crisis second look is on, so the user knows their actual protection level. Read only.
    On: host-bound health consent for a model on this computer or the LAN (the kill switch still turns it off per turn).
    Off: the crisis patterns alone, which caught 35-44% of fresh crisis wording in held-out tests."""
    from personal_assistant import llm_host
    from personal_assistant.security.consent import ConsentStore

    name = "Crisis second look"
    live = llm_host.current()
    got = llm_host.host_id_for(cfg.base_url) if cfg else None
    view = live if live is not None else (got[0] if got else None)
    off = "off: crisis patterns only (about 35-44% of fresh crisis wording in tests). "
    if view is None:
        return _r(name, "warn", off + "No model is configured")
    cls = llm_host.current_class() if live is not None else (got[1] if got else None)
    if cls not in ("loopback", "lan"):
        return _r(name, "warn", off + "It only runs with a model on this computer or your LAN")
    conn: sqlite3.Connection | None = None
    try:
        p = paths.db_path()
        if not p.exists():
            return _r(name, "warn", off + "Turn it on with `pa advice setup` (health consent)")
        conn = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        on = ConsentStore(conn).advice_state(host=view)["effective"].get("health") is True
    except sqlite3.Error as exc:
        return _r(name, "warn", f"cannot read consent: {type(exc).__name__}")
    finally:
        if conn is not None:
            conn.close()
    if not on:
        return _r(name, "warn", off + "Turn it on with `pa advice setup` (health consent)")
    return _r(name, "ok", "on: every message the crisis patterns miss is also checked by your own model (it can only "
              "add a check-in, never remove one; answers wait up to 2.5 s for it)")  # fmt: skip


def check_llm_config() -> tuple[Result, LLMConfig | None]:
    try:
        cfg = load_llm_config()
    except ConfigError as exc:
        return _r("Model config", "fail", str(exc)), None
    if cfg is None:
        return _r(
            "Model config", "warn", "no LLM_BASE_URL set; chat needs a model (fast commands still work)"
        ), None
    host = urlsplit(cfg.base_url).hostname or ""
    kind = check_llm_endpoint(cfg.base_url)  # already validated by load_llm_config
    if kind == "lan":
        return _r(
            "Model config",
            "warn",
            f"LAN endpoint {host} over plain http: prompts, replies and the key cross the LAN in clear text. "
            "Fine on a LAN you control; use https if it is shared or untrusted",
        ), cfg
    if kind == "https" and host not in _LOCAL:
        return _r(
            "Model config",
            "warn",
            f"REMOTE endpoint: prompts and shared data go to {host} (config from {cfg.source})",
        ), cfg
    return _r("Model config", "ok", f"local endpoint {host}, model {cfg.model or '(default)'}"), cfg


async def check_llm(cfg: LLMConfig, transport: httpx.AsyncBaseTransport | None = None) -> list[Result]:
    """Four steps: /models, a tool call, a streamed tool call, and whether json_schema is accepted."""
    client = LLMClient(cfg, transport=transport)
    out: list[Result] = []
    tool = {
        "type": "function",
        "function": {
            "name": "ping__echo",
            "description": "Echo a word.",
            "parameters": {
                "type": "object",
                "properties": {"word": {"type": "string"}},
                "required": ["word"],
            },
        },
    }
    msgs = [{"role": "user", "content": "Call the ping__echo tool with word=hi. Do not answer in text."}]
    try:
        names = await client.list_models()
        out.append(_r("LLM /models", "ok", f"{len(names)} model(s) listed"))
    except LLMError as exc:
        return [_r("LLM /models", "fail", str(exc))]
    try:
        async with client._client() as c:
            r = await c.post("chat/completions", json=client._body(msgs, tools=[tool], tool_choice="auto"))
            r.raise_for_status()
            calls = r.json()["choices"][0]["message"].get("tool_calls")
        out.append(
            _r(
                "LLM tool call",
                "ok" if calls else "warn",
                "tool_calls returned" if calls else "no tool_calls in reply",
            )
        )
    except (httpx.HTTPError, KeyError, IndexError, ValueError) as exc:
        out.append(_r("LLM tool call", "fail", type(exc).__name__))
    try:
        got = None
        async for kind, val in client.stream(msgs, [tool]):
            if kind == "done":
                got = val["tool_calls"]
        out.append(
            _r(
                "LLM streamed tool call",
                "ok" if got else "warn",
                "streamed tool call parsed"
                if got
                else "no streamed tool call; JSON-decision fallback will be used",
            )
        )
    except LLMError as exc:
        out.append(_r("LLM streamed tool call", "fail", f"{exc}; JSON-decision fallback will be used"))
    try:
        client.level = 0
        await client.decide([{"role": "user", "content": 'Reply with JSON {"kind":"answer","text":"ok"}'}])
        out.append(
            _r(
                "LLM json_schema",
                "ok" if client.level == 0 else "warn",
                ["json_schema accepted", "json_object only", "prompt-only JSON"][client.level],
            )
        )
    except LLMError as exc:
        out.append(_r("LLM json_schema", "fail", str(exc)))
    return out


def _focus_token_row(tok: Path | None) -> Result:
    """Startup self-check: can the assistant read the token of the focus app that actually runs?"""
    from personal_assistant.adapters.base import SourceUnavailable, focus_token_candidates, read_token

    where = "/".join(tok.parts[-2:]) if tok is not None else "none"
    combined = focus_token_candidates()[0].parent.name == "business-hub"
    app = "the combined work app" if combined else "focus-shield"
    try:
        ok = bool(read_token(tok))
    except SourceUnavailable as exc:
        return _r(
            "focus token readable", "fail", f"{where} ({app}): {exc}; start the app once so it writes it"
        )
    return _r("focus token readable", "ok" if ok else "fail", f"{where} ({app})" + ("" if ok else ": empty"))


def check_sources(transport: httpx.AsyncBaseTransport | None = None) -> list[Result]:
    out: list[Result] = []
    for name, cfg in source_cfgs().items():
        if cfg.db is not None:
            if not cfg.db.is_file():
                out.append(_r(f"{name} database", "warn", "not found (card shows unavailable)"))
            else:
                try:
                    c = sqlite3.connect(f"file:{cfg.db}?mode=ro", uri=True)
                    v = int(c.execute("PRAGMA user_version").fetchone()[0])
                    c.close()
                    exp = EXPECTED_VERSIONS[name]
                    out.append(
                        _r(
                            f"{name} schema",
                            "ok" if v >= exp else "warn",
                            f"user_version {v}, expected {exp}+",
                        )
                    )
                except sqlite3.Error as exc:
                    out.append(_r(f"{name} database", "warn", f"cannot read: {type(exc).__name__}"))
        if name == "focus_shield":
            out.append(_focus_token_row(cfg.write_token_file))
        for label, tok in (("token", cfg.token_file), ("assistant token", cfg.write_token_file)):
            if tok is not None:
                if not tok.is_file():
                    out.append(_r(f"{name} {label}", "warn", "missing"))
                elif tok.stat().st_mode & 0o077 or tok.is_symlink():
                    out.append(_r(f"{name} {label}", "fail", "must be a regular file with mode 0600"))
    return out


SANDBOX_ENV = "PA_DOCTOR_SANDBOX"  # `pa doctor --sandbox`; every test run sets it (tests/conftest.py)


def sandboxed() -> bool:
    """Sandbox mode: never probe a DEFAULT app port (8765.., 3000, 8888, 8780), which on this machine may be a live app."""
    return os.environ.get(SANDBOX_ENV, "").strip().lower() in ("1", "true", "yes")


def on_default_port(name: str) -> bool:
    """On ANY default app port (focus_shield's discovered 8767 is the Work app's default)."""
    from personal_assistant import ports

    return name in ports.DEFAULT_PORTS and ports.port(name) in set(ports.DEFAULT_PORTS.values()) | {
        ports.WORK_APP_PORT,
        ports.OWNER_WELLBEING_PORT,
    }


def _skip_default(name: str) -> str | None:
    """The reason to skip probing app `name` (sandbox mode and its default port), else None."""
    from personal_assistant import ports

    if sandboxed() and on_default_port(name):
        return f"skipped in sandbox mode: default port {ports.port(name)} is never probed"
    return None


def focus_shield_port_row() -> Result:
    """Which port the assistant uses for Focus Shield, and how it found it. Reads files only."""
    from personal_assistant import ports

    if os.environ.get("PA_SIBLING_URL_FOCUS_SHIELD", "").strip():
        return _r("focus shield port", "ok", "PA_SIBLING_URL_FOCUS_SHIELD is set (its URL is used)")
    p, how = ports.focus_shield_port(probe=(lambda _p: False) if sandboxed() else None)
    hint = (
        ""
        if how != "default (the Work app)"
        else "; a legacy standalone focus-shield on 8768 needs PA_PORT_FOCUS_SHIELD=8768"
    )
    return _r("focus shield port", "ok", f"{p}, {how}{hint}")


def searxng_row(probe: Callable[[int], bool] | None = None) -> Result:
    """Which SearXNG web search uses: Jarvis's own on 28888, else the shared 8888 one with a warning.
    Sandbox mode probes nothing."""
    from personal_assistant import ports

    if sandboxed() and probe is None:
        url, how = ports.searxng_endpoint(probe=lambda _p: False)
        if how != "setting":
            return _r(
                "web search", "ok", f"sandbox mode: not probing {ports.DEFAULT_PORTS['searxng']} or 8888"
            )
    else:
        url, how = ports.searxng_endpoint(probe=probe)
    if how == "setting":
        return _r("web search", "ok", f"SearXNG at {url} (PA_PORT_SEARXNG or [ports] searxng)")
    if how in ("own", "default"):
        return _r("web search", "ok", f"Jarvis's own SearXNG at {url}")
    row = _r("web search", "warn", ports.searxng_notice(how) or f"using {url}")
    row["fix"] = "pa console up searxng   (needs Docker; see deploy/searxng/README.md)"
    return row


def default_ports_row() -> Result:
    """Say plainly which DEFAULT ports the app checks reach: they are whatever listens on this machine's ports."""
    from personal_assistant import ports

    names = [n for n in source_cfgs() if on_default_port(n)]
    if not names:
        return _r(
            "app ports", "ok", "every app port is set explicitly (PA_PORT_<APP> or [ports] in config.toml)"
        )
    listed = ", ".join(f"{ports.port(n)} ({n})" for n in names)
    if sandboxed():
        return _r("app ports", "ok", f"sandbox mode: not probing the default ports {listed}")
    return _r(
        "app ports",
        "ok",
        f"probing default ports {listed} on this machine (set PA_PORT_<APP> or [ports] in config.toml to change)",
    )


def check_app_health(app_transport: httpx.BaseTransport | None = None) -> list[Result]:
    """One row per sibling app: its own /api/health when it has one, else whether its page answers."""
    from personal_assistant.adapters.health import probe

    out: list[Result] = []
    for name, cfg in source_cfgs().items():
        skip = _skip_default(name)
        if skip is not None:
            out.append(_r(f"{name} health", "ok", skip))
            continue
        h = probe(cfg, app_transport)
        if h.state == "ok":
            out.append(_r(f"{name} health", "ok", "its /api/health says ok"))
        elif h.state == "degraded":
            out.append(
                _r(f"{name} health", "warn", "its /api/health says degraded (database or a dependency down)")
            )
        elif h.state == "reachable":
            out.append(_r(f"{name} health", "ok", "answering (no /api/health; checked the page)"))
        else:
            out.append(_r(f"{name} health", "warn", f"not reachable at {cfg.url} (is it running?)"))
    return out


async def check_balance(transport: httpx.AsyncBaseTransport | None = None) -> Result:
    """Is the planner's Balance feature there? Never raises; a missing feature is a warning with the reason."""
    from personal_assistant.adapters.balance import BalanceAdapter

    skip = _skip_default("momentum")
    if skip is not None:
        return _r("balance", "ok", skip)
    rep = await BalanceAdapter(source_cfgs()["momentum"], transport=transport).snapshot()
    if not rep.available:
        return _r("balance", "warn", f"unavailable: {rep.reason}")
    n = len(rep.week.rows) if rep.week else 0
    return _r(
        "balance",
        "ok",
        f"available, {n} measure{'' if n == 1 else 's'} tracked" if n else "available, no targets set yet",
    )


def config_file_row() -> Result | None:
    """A config.toml that cannot be read. Every reader of it falls back to its defaults, so a damaged file
    used to change ports and console settings without a word; None when the file is absent or fine."""
    import tomllib

    from personal_assistant import paths

    p = paths.config_dir() / "config.toml"
    if not p.exists() and not p.is_symlink():
        return None
    try:
        tomllib.loads(p.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as e:
        why = str(e)[:160]
    except (OSError, ValueError) as e:  # a folder, unreadable, or not text
        why = type(e).__name__
    else:
        return None
    return _r(
        "config.toml",
        "warn",
        f"{p} cannot be read ({why}), so it is ignored and the defaults are used. Fix or remove the file.",
    )


async def run_doctor(
    *,
    llm: bool = False,
    sources: bool = True,
    transport: httpx.AsyncBaseTransport | None = None,
    apps: bool = False,
    app_transport: httpx.BaseTransport | None = None,
    balance_transport: httpx.AsyncBaseTransport | None = None,
) -> list[Result]:
    results = [check_database(), check_permissions()]
    cfg_res, cfg = check_llm_config()
    results.append(cfg_res)
    results.append(check_advice(cfg))
    results.append(check_crisis_screen(cfg))
    from personal_assistant import ports

    cfg_file = config_file_row()
    if cfg_file is not None:
        results.append(cfg_file)
    problem = ports.assistant_port_problem()
    results.append(
        _r("Bind address", "warn", problem + " (set PA_PORT or [ports] assistant in config.toml)")
        if problem
        else _r("Bind address", "ok", f"127.0.0.1:{ports.assistant_port()} only (0.0.0.0 and :: are refused)")
    )
    if sources:
        results.append(focus_shield_port_row())
        results.append(await asyncio.to_thread(searxng_row))
        results.extend(check_sources())
    if apps:
        results.append(default_ports_row())
        results.extend(await asyncio.to_thread(check_app_health, app_transport))
        results.append(await check_balance(balance_transport))
    if llm:
        results.extend(
            await check_llm(cfg, transport) if cfg else [_r("LLM test", "fail", "no model configured")]
        )
    return results


_APT = "sudo apt install "


def _one_apt_line(fixes: list[str]) -> str:
    """Several `sudo apt install a` / `sudo apt install b` fixes merged into one command (empty when fewer than two)."""
    pkgs: list[str] = []
    for f in fixes:
        if f.startswith(_APT):
            pkgs += [p for p in f[len(_APT) :].split() if p not in pkgs]
    return _APT + " ".join(pkgs) if len(fixes) > 1 and pkgs else ""


def format_results(results: list[Result]) -> str:
    """One line per check; a failing or warning check with a `fix` gets an indented 'fix:' line under it.
    When two or more fixes are `sudo apt install ...`, one combined command is printed at the end (you run it)."""
    sym = {"ok": "ok  ", "warn": "WARN", "fail": "FAIL"}
    lines: list[str] = []
    apt: list[str] = []
    for r in results:
        lines.append(f"[{sym.get(r['status'], r['status'])}] {r['name']}: {r['detail']}")
        if r.get("fix") and r["status"] != "ok":
            lines.append(f"       fix: {r['fix']}")
            if r["fix"].startswith(_APT):
                apt.append(r["fix"])
    combined = _one_apt_line(apt)
    if combined:
        lines.append(f"\nOne command for the missing system packages (run it yourself): {combined}")
    return "\n".join(lines)


def exit_code(results: list[Result]) -> int:
    return 1 if any(r["status"] == "fail" for r in results) else 0


__all__ = ["run_doctor", "format_results", "exit_code", "check_llm", "json", "os"]
