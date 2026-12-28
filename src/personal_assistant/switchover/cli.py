"""`pa switchover plan|apply|status|restore`.

plan     read-only: inventory, conflicts, blockers and the steps apply would take
apply    the same dry run unless --apply is given AND the phrase is typed
status   is exactly one Jarvis left? plus the snapshots that can be restored
restore  dry run unless --apply: puts a snapshot back (the newest unrestored one by default)

--root DIR treats DIR as the home folder (a sandbox). With --root the real systemctl is never used: pass --systemctl
PROGRAM (a fake) or unit states read "unknown" and nothing can be applied.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

from personal_assistant.switchover import apply as apply_mod
from personal_assistant.switchover.model import CONFIRM_PHRASE, RETIRE_UNITS, Refused, Root
from personal_assistant.switchover.plan import Check, Ctx, Plan, build, one_jarvis, verify
from personal_assistant.switchover.systemctl import NoSystemctl, RealSystemctl, Systemctl

Ask = Callable[[str], str]


def make_ctx(a: argparse.Namespace) -> Ctx:
    from personal_assistant.services import catalogue

    root = Root.from_home(Path(a.root)) if a.root else Root.from_env()
    sc: Systemctl
    if a.systemctl:
        sc = RealSystemctl(a.systemctl)
    elif a.root:
        sc = NoSystemctl()
    else:
        sc = RealSystemctl(os.environ.get("JARVIS_SYSTEMCTL", "").strip() or "systemctl")
    keep = frozenset(getattr(a, "keep", None) or ())
    unknown = sorted(keep - set(RETIRE_UNITS))
    if unknown:
        raise Refused(f"--keep {', '.join(unknown)}: not an old unit on the allow-list")
    suite = str(catalogue.suite_dir())
    return Ctx(
        root=root, catalogue=catalogue.load(), pa=a.pa or str(catalogue.bin_dir() / "pa"), systemctl=sc,
        launcher_args=tuple((getattr(a, "launcher_args", None) or "app").split()), keep=keep,
        start=not getattr(a, "no_start", False), accept_unused_data=getattr(a, "accept_unused_data", False),
        suite=suite if suite.startswith("/") and " " not in suite else "",
    )  # fmt: skip


def plan_dict(p: Plan) -> dict[str, Any]:
    inv = p.inventory
    return {
        "units": [asdict(u) for u in inv.units],
        "files": [asdict(f) for f in inv.files],
        "data_dirs": inv.data_dirs,
        "jarvis_port": inv.new_port,
        "jarvis_port_listening": inv.new_port_listening,
        "conflicts": [asdict(f) for f in p.conflicts],
        "blockers": [asdict(f) for f in p.blockers],
        "kept": p.kept,
        "steps": [{"kind": s.kind, "target": s.target,
                   "detail": {k: v for k, v in s.detail.items() if k != "content"}} for s in p.steps],
    }  # fmt: skip


def render_plan(p: Plan, root: Root) -> list[str]:
    inv = p.inventory
    out = [f"Inventory of {root.home} (read-only)", "", "User units:"]
    for u in inv.units:
        if u.role == "other":
            continue
        port = f" port {u.port}{' (answering)' if u.listening else ''}" if u.port else ""
        state = f"{u.enabled}/{u.active}" if u.installed else "not installed"
        tag = {"old": "OLD   ", "jarvis": "JARVIS", "never": "NEVER ", "unlisted": "?     "}[u.role]
        out.append(f"  {tag} {u.name:<34} {state:<20}{port}")
        if u.exec_start and u.role in ("old", "unlisted"):
            out.append(f"         runs: {u.exec_start}")
    other = [u.name for u in inv.units if u.role == "other"]
    if other:
        out.append(f"  unrelated, left alone: {', '.join(other)}")
    for kind, title in (("desktop", "Menu entries"), ("bin", "Launchers"), ("autostart", "Login entries")):
        rows = [f for f in inv.files if f.kind == kind]
        shown = [f for f in rows if f.role != "other"]
        out += [
            "",
            f"{title} ({root.entry_dirs()[kind]}): {len(rows)} total, {len(rows) - len(shown)} unrelated",
        ]
        for f in shown:
            tag = {"old": "OLD   ", "jarvis": "JARVIS", "never": "NEVER ", "unlisted": "?     "}[f.role]
            out.append(f"  {tag} {f.name}" + (f"  -> {f.exec}" if f.exec else ""))
    out += ["", "Data folders (never moved, never deleted):"]
    out += [f"  {'present' if ok else 'absent ':<8} {root.data / d}" for d, ok in inv.data_dirs.items()]
    out += ["", f"Conflicts and duplicates ({len(p.conflicts)}):"]
    out += [f"  [{f.code}] {f.text}" + (f"\n      fix: {f.fix}" if f.fix else "") for f in p.conflicts] or [
        "  none"
    ]
    if p.kept:
        out += ["", "Kept running at your request: " + ", ".join(p.kept)]
    out += ["", f"Blockers ({len(p.blockers)}):"]
    out += [f"  [{f.code}] {f.text}" + (f"\n      fix: {f.fix}" if f.fix else "") for f in p.blockers] or [
        "  none"
    ]
    out += ["", f"Steps apply would take ({len(p.steps)}):"]
    words = {"disable-unit": "disable and stop", "move": "move to the retired folder", "write": "write",
             "daemon-reload": "reload systemd user units for", "enable-unit": "enable"}  # fmt: skip
    for i, s in enumerate(p.steps, 1):
        extra = " and start" if s.kind == "enable-unit" and s.detail.get("start") else ""
        out.append(f"  {i:>2}. {words[s.kind]}{extra}: {s.target}")
    if not p.steps:
        out.append("  nothing: already switched over")
    return out


def render_checks(checks: list[Check]) -> list[str]:
    mark = {True: "OK  ", False: "FAIL", None: "..  "}
    out = [f"  {mark[c.ok]} {c.name:<15} {c.detail}" for c in checks]
    out.append("Exactly one Jarvis: " + ("yes" if one_jarvis(checks) else "NO"))
    return out


def _plan(a: argparse.Namespace) -> int:
    ctx = make_ctx(a)
    p = build(ctx)
    if a.json:
        print(json.dumps(plan_dict(p), indent=2, sort_keys=True))
    else:
        print("\n".join(render_plan(p, ctx.root)))
        print("\nDry run: nothing was changed.")
    return 0


def run_apply(a: argparse.Namespace, ask: Ask | None = None) -> int:
    ctx = make_ctx(a)
    p = build(ctx)
    print("\n".join(render_plan(p, ctx.root)))
    if not a.apply:
        print("\nDry run: nothing was changed. To do it: pa switchover apply --apply")
        return 0
    if p.blockers:
        print("\nRefused: fix the blockers above first. Nothing was changed.", file=sys.stderr)
        return 2
    if not p.steps:
        print("\nNothing to do.")
        return 0
    print(
        f"\nThis disables {len(p.retire_units)} old unit(s) and moves old launchers into {ctx.root.retired}."
    )
    print("Nothing is deleted; `pa switchover restore --apply` puts it all back.")
    try:
        typed = (ask or input)(f'Type "{CONFIRM_PHRASE}" to go ahead: ')
    except (EOFError, KeyboardInterrupt, OSError):
        typed = ""
    res = apply_mod.apply(ctx, confirmed=typed, plan=p)
    print("\n".join(res.lines))
    if res.snapshot:
        print(f"Snapshot: {res.snapshot} (manifest.json, restore.sh)")
    if res.checks:
        print("After the switch:")
        print("\n".join(render_checks(res.checks)))
    return 0 if res.ok else 1


def _status(a: argparse.Namespace) -> int:
    ctx = make_ctx(a)
    checks = verify(ctx)
    snaps = apply_mod.snapshots(ctx.root)
    if a.json:
        print(json.dumps({"one_jarvis": one_jarvis(checks), "checks": [asdict(c) for c in checks],
                          "snapshots": [{k: v for k, v in s.items() if k != "manifest"} for s in snaps]},
                         indent=2, sort_keys=True))  # fmt: skip
    else:
        print("\n".join(render_checks(checks)))
        print(f"Snapshots in {ctx.root.retired}: {len(snaps)}")
        for s in snaps:
            state = "restored" if s["restored"] else ("applied" if s["finished"] else "stopped part-way")
            print(f"  {s['id']}  {state}  ({s['steps']} steps)")
    return 0 if one_jarvis(checks) else 3


def _restore(a: argparse.Namespace) -> int:
    ctx = make_ctx(a)
    res = apply_mod.restore(ctx, a.snapshot, dry_run=not a.apply)
    print("\n".join(res.lines) or "nothing to put back")
    if not a.apply and res.snapshot:
        print(f"\nDry run: nothing was changed. To do it: pa switchover restore {res.snapshot.name} --apply")
    return 0 if res.ok else 1


def _guard(fn: Callable[[argparse.Namespace], int]) -> Callable[[argparse.Namespace], int]:
    def run(a: argparse.Namespace) -> int:
        from personal_assistant.services.catalogue import CatalogueError

        try:
            return fn(a)
        except (Refused, CatalogueError) as e:
            print(f"pa switchover: {e}", file=sys.stderr)
            return 2

    return run


def register(sub: Any) -> None:
    p = sub.add_parser("switchover", help="leave exactly one Jarvis on this machine (dry run unless --apply)")
    ss = p.add_subparsers(dest="switchover_cmd", required=True)

    def common(x: argparse.ArgumentParser) -> None:
        x.add_argument(
            "--root", help="use this folder as the home folder (sandbox); needs --systemctl to apply"
        )
        x.add_argument(
            "--systemctl", help="systemctl program to use (default: systemctl, or none with --root)"
        )
        x.add_argument("--pa", help="the pa program the one Jarvis runs (default: this environment's)")
        x.add_argument(
            "--keep", action="append", metavar="UNIT", help="an old unit to leave running (repeatable)"
        )
        x.add_argument("--accept-unused-data", action="store_true",
                       help="go ahead although an old assistant install has its own database Jarvis will not read")  # fmt: skip
        x.add_argument("--launcher-args", help='what the launcher runs after pa (default: "app")')
        x.add_argument(
            "--no-start", action="store_true", help="enable jarvis.service but do not start it now"
        )

    pl = ss.add_parser("plan", help="read-only inventory, conflicts and the steps apply would take")
    common(pl)
    pl.add_argument("--json", action="store_true")
    pl.set_defaults(func=_guard(_plan))
    ap = ss.add_parser("apply", help="retire the old duplicates and install the one Jarvis (needs --apply)")
    common(ap)
    ap.add_argument("--apply", action="store_true", help="really do it (then type the confirmation phrase)")
    ap.set_defaults(func=_guard(run_apply))
    st = ss.add_parser("status", help="is exactly one Jarvis left? lists restorable snapshots")
    common(st)
    st.add_argument("--json", action="store_true")
    st.set_defaults(func=_guard(_status))
    rs = ss.add_parser("restore", help="put a snapshot back (dry run unless --apply)")
    common(rs)
    rs.add_argument("snapshot", nargs="?", help="snapshot id (default: the newest one not yet restored)")
    rs.add_argument("--apply", action="store_true")
    rs.set_defaults(func=_guard(_restore))
