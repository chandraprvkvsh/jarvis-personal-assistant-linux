"""`pa plugins list|show|trust|enable|disable|category|result|conformance`: the ONLY place a plug-in is trusted, enabled
or re-categorised (owner at the keyboard).

`category <id> <word>|--clear` sets the user's category override (protocol 1.1). It can only make the plug-in's answers
stricter (catalog.effective_category), so it does not change the pinned hash and needs no re-trust; it is audited
(`plugin.category`). `result <id>` prints the user-only view of the last call of each tool. `conformance <dir>` checks
a plug-in folder against the contract in a throwaway sandbox (plugins/conformance.py): it never installs, trusts or
enables anything.

`trust` prints every tool and source description, schema, tier, category, the transport, network needs and the data
folder, then asks the user to type the plug-in id. It pins a hash of all of it (and of every file in the plug-in
folder). Any later change to any of that refuses the plug-in until the user trusts it again.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from collections.abc import Callable, Sequence
from typing import Any

from personal_assistant.data.db import audit
from personal_assistant.plugins.catalog import (
    STRICTNESS,
    PluginCatalog,
    PluginInfo,
    clean_owner_text,
    default_catalog,
)
from personal_assistant.plugins.manifest import DEFAULT_TOOL_TIMEOUT_S, display_name
from personal_assistant.security.consent import BOUND, CATEGORIES

__all__ = ["category", "conformance", "disable", "enable", "list_", "register", "result", "show", "trust"]

Out = Callable[[str], Any]


def _kill_switch_on(conn: sqlite3.Connection) -> bool:
    from personal_assistant.memory.store import SettingsStore

    try:
        return bool(SettingsStore(conn).get_sync().kill_switch)
    except Exception:  # noqa: BLE001 - unreadable settings: assume on (fail closed for enabling)
        return True


def list_(catalog: PluginCatalog, out: Out = print) -> int:
    err = catalog.root_error() or catalog.state.error
    if err:
        out(f"warning: {err}")
    infos = catalog.infos()
    if not infos:
        out(f"No plug-ins installed (folder: {catalog.root}).")
        return 0
    for i in infos:
        m = i.manifest
        title = f"{m.title} {m.version}" if m else (i.error or "")
        out(f"{i.id:<24} {i.status:<10} {title}")
    return 0


def show(catalog: PluginCatalog, pid: str, out: Out = print) -> int:
    i = catalog.info(pid)
    if i.manifest is None:
        out(f"{pid}: {i.status}: {i.error}")
        return 1
    m = i.manifest
    out(f"{m.title} ({m.id}) version {m.version}, protocol {m.protocol}: {i.status}")
    out(f"  {m.description}")
    port = (
        f", port {m.transport.port} (loopback only, bearer token kept 0600 by the console)"
        if m.transport.port
        else ""
    )
    out(f"  transport: {m.transport.kind}{port}; command: {' '.join(m.transport.command)}")
    out(f"  network: {', '.join(m.network) if m.network else 'none'}")
    out(f"  data folder: {catalog.data_dir(pid)}")
    out(f"  granted categories: {', '.join(i.granted) if i.granted else 'none yet'}")
    override = catalog.state.get(pid).category_override
    if override:
        out(f"  category override (yours, stricter only): {override}")
    for t in m.tools:
        eff = catalog.effective_category(pid, t.category)
        limit = t.timeout_s if t.timeout_s is not None else DEFAULT_TOOL_TIMEOUT_S
        extra = "  owner-only result" if t.owner_only else ""
        out(
            f"  tool {display_name(pid, t.name)}  tier={t.tier.value}  category={t.category} (effective: {eff})"
            f"  time limit={limit} s{extra}"
        )
        out(f"    description: {t.description}")
        out(f"    arguments: {json.dumps(t.schema.get('properties', {}), sort_keys=True)}")
    for s in m.sources:
        eff = catalog.effective_category(pid, s.category)
        out(f"  source {pid}.{s.name}  category={s.category} (effective: {eff})")
        out(f"    description: {s.description}")
    out(f"  files pinned on trust: {len(m.files)}; surface hash {i.hash}")
    return 0


def trust(
    catalog: PluginCatalog,
    pid: str,
    conn: sqlite3.Connection,
    *,
    yes: bool,
    grant: Sequence[str] | None = None,
    out: Out = print,
    ask: Callable[[str], str] | None = None,
) -> int:
    i: PluginInfo = catalog.info(pid)
    if i.manifest is None or i.hash is None:
        out(f"{pid}: cannot trust: {i.error}")
        return 1
    m = i.manifest
    declared = {t.category for t in m.tools} | {s.category for s in m.sources}
    if (
        grant is None
    ):  # default: the ordinary categories it declares; health/relationship only when named explicitly
        granted = sorted(c for c in declared if c in CATEGORIES and c not in BOUND)
    else:
        bad = [c for c in grant if c not in CATEGORIES or c not in declared]
        if bad:
            out(
                f"cannot grant {', '.join(bad)}: only categories this plug-in declares ({', '.join(sorted(declared))})"
            )
            return 1
        granted = sorted(set(grant))
    show(catalog, pid, out)
    out(
        f"Grant categories: {', '.join(granted) if granted else 'none'} (anything else is unclassified: never sent to the model)"
    )
    if not yes:
        if ask is None:
            if not sys.stdin.isatty():
                out("Not interactive: read the text above, then run again with --yes.")
                return 1
            ask = input
        if ask(f"Type the plug-in id ({pid}) to trust exactly what is shown above: ").strip() != pid:
            out("Not trusted.")
            return 1
    catalog.state.owner_pin(pid, i.hash, granted)
    audit(conn, "user", "plugin.trust", outcome="ok", detail={"source": pid, "categories": ",".join(granted)})
    out(
        f"Trusted {pid}. It is {'enabled' if i.enabled else 'still disabled: run `pa plugins enable ' + pid + '`'}."
    )
    return 0


def enable(catalog: PluginCatalog, pid: str, conn: sqlite3.Connection, out: Out = print) -> int:
    i = catalog.info(pid)
    if i.status in ("invalid", "untrusted", "changed"):
        hint = f"read it with `pa plugins show {pid}`, then `pa plugins trust {pid}`"
        out(f"{pid} is {i.status}: {i.error or hint}")
        return 1
    if _kill_switch_on(conn):
        out("The kill switch is on: plug-ins cannot be enabled until it is off.")
        return 1
    catalog.state.owner_set_enabled(pid, True)
    audit(conn, "user", "plugin.enable", outcome="ok", detail={"source": pid})
    out(f"Enabled {pid}. Restart the console (pa serve) to give its tools to the assistant.")
    return 0


def disable(catalog: PluginCatalog, pid: str, conn: sqlite3.Connection, out: Out = print) -> int:
    if pid not in catalog.ids():
        out(f"{pid}: no such plug-in")
        return 1
    catalog.state.owner_set_enabled(pid, False)
    audit(conn, "user", "plugin.disable", outcome="ok", detail={"source": pid})
    out(f"Disabled {pid}. Calls are refused from now on.")
    return 0


def category(
    catalog: PluginCatalog, pid: str, word: str | None, conn: sqlite3.Connection, out: Out = print
) -> int:
    """Set (or clear, word=None) the user's category override. Stricter only: a word less protected than a tool's own
    category leaves that tool as it is. No re-trust (the pinned surface is unchanged); audited."""
    if pid not in catalog.ids():
        out(f"{pid}: no such plug-in")
        return 1
    if word is not None and word not in CATEGORIES:
        out(
            f"unknown category {word!r}: use one of {', '.join(sorted(CATEGORIES, key=STRICTNESS.__getitem__))}"
        )
        return 1
    catalog.state.owner_set_category(pid, word)
    audit(
        conn,
        "user",
        "plugin.category",
        outcome="ok",
        detail={"source": pid, "category": word or "cleared"},
    )
    if word is None:
        out(f"Cleared the category override of {pid}.")
        return 0
    i = catalog.info(pid)
    out(f"{pid} answers now count as {word} where that is stricter than their own category (never looser):")
    if i.manifest is not None:
        for t in i.manifest.tools:
            out(f"  {display_name(pid, t.name)}: {catalog.effective_category(pid, t.category)}")
        for s in i.manifest.sources:
            out(f"  source {pid}.{s.name}: {catalog.effective_category(pid, s.category)}")
    if word in BOUND:
        out(
            "Restart the console (pa serve) so its tools also need your approval as health/relationship data."
        )
    return 0


def result(catalog: PluginCatalog, pid: str, out: Out = print) -> int:
    """The user-only view: the last result of each tool (owner_text, the plug-in's own error message). Read-only."""
    if pid not in catalog.ids():
        out(f"{pid}: no such plug-in")
        return 1
    tools = catalog.last_result(pid)["tools"]
    if not tools:
        out(f"No results from {pid} yet.")
        return 0
    for name in sorted(tools):
        rec = tools[name]
        state = "ok" if rec["ok"] else f"error ({rec['code'] or 'unknown'})"
        out(f"{display_name(pid, name)}  {rec['utc'] or '?'}  {state}")
        for label, key in (("for you", "owner_text"), ("error", "error")):
            if rec[key]:
                out(f"  {label}:")
                for line in clean_owner_text(rec[key]).split("\n"):
                    out(f"    {line}")
    return 0


def conformance(path: str, out: Out = print, *, timeout_s: float = 10.0) -> int:
    from pathlib import Path

    from personal_assistant.plugins.conformance import run_conformance

    report = run_conformance(Path(path), timeout_s=timeout_s)
    for line in report.lines():
        out(line)
    return 0 if report.ok else 1


# --------------------------------------------------------------------------- argparse wiring
def _conn() -> sqlite3.Connection:
    from personal_assistant import paths
    from personal_assistant.data.db import connect

    return connect(paths.db_path())


def _run(args: argparse.Namespace) -> int:
    cmd = args.plugins_cmd
    if cmd == "conformance":
        return conformance(args.dir)
    catalog = default_catalog()
    if cmd == "list":
        return list_(catalog)
    if cmd == "show":
        return show(catalog, args.id)
    if cmd == "result":
        return result(catalog, args.id)
    conn = _conn()
    try:
        if cmd == "category":
            if (args.word is None) == (not args.clear):
                print("give a category word or --clear")
                return 2
            return category(catalog, args.id, None if args.clear else args.word, conn)
        if cmd == "trust":
            grant = (
                [g.strip() for g in args.grant.split(",") if g.strip()] if args.grant is not None else None
            )
            return trust(catalog, args.id, conn, yes=args.yes, grant=grant)
        if cmd == "enable":
            return enable(catalog, args.id, conn)
        return disable(catalog, args.id, conn)
    finally:
        conn.close()


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = sub.add_parser(
        "plugins",
        help="plug-ins: list, show, trust, enable, disable, category, result, conformance (owner only)",
    )
    ps = p.add_subparsers(dest="plugins_cmd", required=True)
    ps.add_parser("list", help="installed plug-ins and their state").set_defaults(func=_run)
    for name, help_ in (
        ("show", "every tool and source description, tier, category, transport and network need"),
        ("enable", "enable a trusted plug-in (refused while the kill switch is on)"),
        ("disable", "disable a plug-in (takes effect at once)"),
        ("result", "the owner-only view of the last result of each tool (never sent to the model)"),
    ):
        sp = ps.add_parser(name, help=help_)
        sp.add_argument("id")
        sp.set_defaults(func=_run)
    tr = ps.add_parser("trust", help="pin the descriptions you have just read (re-run after any change)")
    tr.add_argument("id")
    tr.add_argument(
        "--grant",
        default=None,
        help="comma-separated categories to grant (default: declared, minus health/relationship)",
    )
    tr.add_argument("--yes", action="store_true", help="skip typing the id (non-interactive)")
    tr.set_defaults(func=_run)
    cat = ps.add_parser(
        "category",
        help="treat a plug-in's answers as a stricter consent category (general < startup < finance < health, "
        "relationship); never looser, no re-trust",
    )
    cat.add_argument("id")
    cat.add_argument("word", nargs="?", default=None, choices=sorted(CATEGORIES))
    cat.add_argument("--clear", action="store_true", help="remove the override")
    cat.set_defaults(func=_run)
    cf = ps.add_parser(
        "conformance",
        help="check a plug-in folder against the contract in a throwaway sandbox (never installs or enables it)",
    )
    cf.add_argument("dir")
    cf.set_defaults(func=_run)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m personal_assistant.plugins")
    register(parser.add_subparsers(dest="command", required=True))
    args = parser.parse_args(argv)
    return int(args.func(args))
