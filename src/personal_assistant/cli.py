"""`pa` command line.

voice/cli.py and packaging/cli.py add their own subcommands through register().
"""

from __future__ import annotations

import argparse
import sqlite3
import sys
from collections.abc import Callable, Sequence

from personal_assistant import paths
from personal_assistant.appshell import cli as app_cli
from personal_assistant.coexist import cli as coexist_cli
from personal_assistant.console import cli as console_cli
from personal_assistant.firstrun import cli as firstrun_cli
from personal_assistant.notify import approve_cli
from personal_assistant.packaging import cli as packaging_cli
from personal_assistant.plugins import cli as plugins_cli
from personal_assistant.proactive import cli as proactive_cli
from personal_assistant.rituals import cli as rituals_cli
from personal_assistant.security import cli as security_cli
from personal_assistant.voice import cli as voice_cli
from personal_assistant.voice import say_cli, wake_cli
from personal_assistant.voice.native import cli as native_voice_cli


def maybe_reexec_for_cuda(
    environ: dict[str, str] | None = None, execv: Callable[..., object] | None = None
) -> bool:
    """faster-whisper needs the NVIDIA wheel libraries on LD_LIBRARY_PATH before Python starts: when they are
    installed and not yet on the path, set it and exec ourselves once (marker-guarded). True when an exec was requested."""
    import os

    from personal_assistant.voice import cuda

    return cuda.ensure_cuda_libs(environ=environ, execv=execv or os.execv)


def _serve(args: argparse.Namespace) -> int:
    from personal_assistant.app import serve

    if not args.fake:
        maybe_reexec_for_cuda()
    serve(fake=args.fake)
    return 0


def _doctor(args: argparse.Namespace) -> int:
    import asyncio

    from personal_assistant.agent.doctor import exit_code, format_results, run_doctor

    if getattr(
        args, "sandbox", False
    ):  # never probe a default port: for tests and for a second copy next to a live one
        import os

        from personal_assistant.agent.doctor import SANDBOX_ENV

        os.environ[SANDBOX_ENV] = "1"
    if args.coexist:
        from personal_assistant.coexist import doctor as coexist_doctor

        return coexist_doctor.main()
    results = asyncio.run(run_doctor(llm=args.llm, sources=True, apps=True))
    if args.voice:
        from personal_assistant.voice import doctor as voice_doctor

        vchecks = voice_doctor.run_voice_checks()
        print("Voice")
        print(voice_doctor.format_checks(vchecks))
        print()
    from personal_assistant.agent.doctor_system import system_checks
    from personal_assistant.firstrun.doctor_rows import wiring_rows

    results = [*results, *system_checks(), *wiring_rows()]
    print(format_results(results))
    return exit_code(results) or (1 if args.voice and any(c.status == "fail" for c in vchecks) else 0)


def _status(_args: argparse.Namespace) -> int:
    from personal_assistant.agent import status

    rows = status.build(status.gather())
    print(status.render(rows))
    return status.exit_code(rows)


def _open(_args: argparse.Namespace) -> int:
    import webbrowser

    from personal_assistant import ports
    from personal_assistant.security.auth import create_login_token

    url = f"{ports.assistant_url()}/auth?t={create_login_token()}"
    print("Opening the assistant (the link works once, for 60 seconds).")
    if not webbrowser.open(url):
        print(url)
    return 0


def _db() -> sqlite3.Connection:
    from personal_assistant.data.db import connect

    return connect(paths.db_path())


def _purge(args: argparse.Namespace) -> int:
    from personal_assistant.data import retention
    from personal_assistant.memory.store import SettingsStore

    if not args.voice:
        print("nothing to purge: pass --voice")
        return 2
    conn = _db()
    days = args.days if args.days is not None else SettingsStore(conn).get_sync().voice_retention_days
    rep = retention.purge_voice(conn, days, dry_run=args.dry_run)
    verb = "would delete" if args.dry_run else "deleted"
    print(
        f"{verb} {rep.messages} voice messages older than {days} days "
        f"({rep.conversations} empty conversations, {rep.summaries} summaries reset, {rep.suggestions} suggestions)"
    )
    return 0


def _kill(args: argparse.Namespace) -> int:
    from personal_assistant.memory.store import SettingsStore

    SettingsStore(_db()).set_kill_switch(args.state == "on", actor="user")
    print(f"kill switch {args.state}")
    return 0


def _ingest(args: argparse.Namespace) -> int:
    import asyncio

    from personal_assistant.data.ingest import IngestServiceImpl

    svc = IngestServiceImpl(_db())

    async def run() -> int:
        for p in args.paths:
            src = await svc.add_source(p)
            if args.no_share:  # confidential notes: searchable by you, never sent to the model
                src = await svc.update_source(src.id, share_with_llm=False)
            st = await svc.scan(
                src.id
            )  # adding a folder always scans it once; --scan is accepted for compatibility
            print(
                f"{src.path}: {st.documents} documents, {st.chunks} chunks, {st.skipped} skipped, {st.errors} errors"
            )
        return 0

    return asyncio.run(run())


def _briefing(args: argparse.Namespace) -> int:
    import asyncio

    from personal_assistant.app import build_real_runtime

    rt = build_real_runtime()
    svc = rt.briefing
    assert svc is not None

    async def go() -> None:
        from personal_assistant.agent.briefing import KillSwitchOn

        try:
            b = await svc.generate(force=args.force)
        except KillSwitchOn:
            print("The kill switch is on, so no briefing was generated. Turn it off first.", file=sys.stderr)
            raise SystemExit(1) from None
        for line in b["summary_lines"]:
            print(line)
        bal = b.get("balance")
        if bal:
            print()
            print(bal["title"] + ":")
            for line in bal["lines"]:
                print("  " + line)
            print()
        print(
            f"({b['date']}, {b['summary_source']}{', unavailable: ' + ', '.join(b['unavailable']) if b['unavailable'] else ''})"
        )
        if args.notify:
            sent = await svc.notify_once(b["date"], force=args.force)
            print(
                "notification sent"
                if sent
                else "no notification (already sent today or notifier unavailable)"
            )

    asyncio.run(go())
    return 0


def _embed(args: argparse.Namespace) -> int:
    from personal_assistant.data.embed import SemanticIndex, fetch_model

    sem = SemanticIndex(_db())
    if args.enable or args.disable:
        sem.set_enabled(bool(args.enable))
    if args.index:
        if sem.enabled():
            try:
                fetch_model(print)
            except RuntimeError as exc:  # indexing below then reports 0 chunks and the reason
                print(f"model not ready: {exc}")
        print(f"indexed {sem.index_pending()} chunks")
    print(sem.status())
    return 0


def _eval(args: argparse.Namespace) -> int:
    import asyncio
    import json as _json
    from pathlib import Path as _P

    from personal_assistant.agent import evals

    cases = evals.load_cases(_P(args.prompts) if args.prompts else evals.default_prompts_path())
    if args.ids:
        want = set(args.ids.split(","))
        cases = [c for c in cases if c["id"] in want]
    live = bool(args.live)
    results = asyncio.run(
        evals.run_eval(
            cases,
            live=live,
            n=args.n,
            progress=lambda r: print(f"{'PASS' if r.passed else 'FAIL'} {r.id} {r.latency_s}s", flush=True),
        )
    )
    print(evals.format_report(results))
    if args.json:
        _P(args.json).write_text(
            _json.dumps(
                {
                    "summary": evals.summarize(results),
                    "results": [r.__dict__ | {"calls": [c.__dict__ for c in r.calls]} for r in results],
                },
                indent=1,
                default=str,
            )
        )
    return 0 if all(r.passed for r in results) or live else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pa", description="Private personal assistant.")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="start the app on 127.0.0.1 (port 8780, or PA_PORT / config.toml)")
    serve.add_argument("--fake", action="store_true", help="use fake services (UI work, demos)")
    serve.set_defaults(func=_serve)

    doctor = sub.add_parser("doctor", help="check the setup")
    doctor.add_argument("--llm", action="store_true")
    doctor.add_argument("--voice", action="store_true")
    doctor.add_argument(
        "--coexist", action="store_true", help="live conflict check against Vocalinux/Jarvis (read-only)"
    )
    doctor.add_argument("--sources", action="store_true")
    doctor.add_argument(
        "--sandbox",
        action="store_true",
        help="never probe the default app ports (8765.., 8780) on this machine",
    )
    doctor.set_defaults(func=_doctor)

    sub.add_parser(
        "status", help="plain-words summary: what runs, can Jarvis hear, recogniser, model, what to fix"
    ).set_defaults(func=_status)

    sub.add_parser("open", help="open the browser with a one-time login token").set_defaults(func=_open)

    ingest = sub.add_parser("ingest", help="ingest notes")
    ingest.add_argument("paths", nargs="+", metavar="PATH")
    ingest.add_argument("--scan", action="store_true")
    ingest.add_argument("--no-share", action="store_true", help="set share_with_llm=off for these folders")
    ingest.set_defaults(func=_ingest)

    br = sub.add_parser("briefing", help="generate (or show) today's morning briefing")
    br.add_argument("--notify", action="store_true", help="send the desktop notification (once per date)")
    br.add_argument("--force", action="store_true", help="regenerate even if today's briefing exists")
    br.set_defaults(func=_briefing)

    emb = sub.add_parser("embed", help="opt-in semantic search (fastembed): --enable, --index, --disable")
    emb.add_argument("--enable", action="store_true")
    emb.add_argument("--disable", action="store_true")
    emb.add_argument(
        "--index", action="store_true", help="embed chunks that have no vector yet (run via thermal-run)"
    )
    emb.set_defaults(func=_embed)

    ev = sub.add_parser("eval", help="score the planner on tests/evals/prompts.yaml (tools never run)")
    mode = ev.add_mutually_exclusive_group()
    mode.add_argument("--fake", action="store_true", help="scripted oracle model (default)")
    mode.add_argument("--live", action="store_true", help="the real model from llm.env (slow, sequential)")
    ev.add_argument("--n", type=int, default=None, help="first N cases only")
    ev.add_argument("--ids", default=None, help="comma-separated case ids")
    ev.add_argument("--prompts", default=None)
    ev.add_argument("--json", default=None, help="write results to this file")
    ev.set_defaults(func=_eval)

    purge = sub.add_parser(
        "purge", help="delete old spoken conversations (retention: voice_retention_days, default 30)"
    )
    purge.add_argument("--voice", action="store_true", help="purge voice-source messages and their summaries")
    purge.add_argument(
        "--days", type=int, default=None, help="override the setting for this run (0 keeps everything)"
    )
    purge.add_argument("--dry-run", action="store_true")
    purge.set_defaults(func=_purge)
    kill = sub.add_parser("kill", help="kill switch")
    kill.add_argument("state", choices=["on", "off"])
    kill.set_defaults(func=_kill)

    voice_cli.register(sub)  # B: voice-test, models
    packaging_cli.register(sub)  # B: install-service
    native_voice_cli.register(sub)  # V: voice, ptt
    say_cli.register(sub)  # S: `pa voice say "text"`
    coexist_cli.register(sub)  # X: `pa hotkey`
    approve_cli.register(sub)  # P: `pa approve`
    wake_cli.register(sub)  # `pa wake`
    from personal_assistant.voice import name_hints

    name_hints.register(sub)  # `pa speech names add|list|remove`
    security_cli.register(sub)  # `pa vault`, `pa consent`, `pa audit`
    console_cli.register(sub)  # `pa console list|status|up|down|open`
    from personal_assistant.services import cli as services_cli

    services_cli.register(sub)  # `pa services status|up|down|restart|logs|doctor|smoke|run|unit`
    from personal_assistant.switchover import cli as switchover_cli

    switchover_cli.register(sub)  # `pa switchover plan|apply|status|restore` (one Jarvis, dry run by default)
    rituals_cli.register(sub)  # `pa rituals ...`
    proactive_cli.register(sub)  # `pa proactive status|budget|digest-time|digest|preview`
    firstrun_cli.register(sub)  # `pa setup [--check [--json]]`
    plugins_cli.register(sub)  # `pa plugins list|show|trust|enable|disable` (owner only)
    from personal_assistant.importer import cli as import_cli

    import_cli.register(sub)  # `pa import` (dry run by default; --apply, --undo)
    app_cli.register(sub)  # `pa app`: Jarvis as a desktop app (window, menu entry, login start, voice mode)
    from personal_assistant.notify import reminders_cli

    reminders_cli.register(sub)  # `pa reminders list|test|snooze|done`

    from personal_assistant import sources_cli

    sources_cli.register(sub)  # `pa sources [web on|off|test]`
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from personal_assistant.data.db import SchemaTooNew
    from personal_assistant.security.vault import VaultError

    try:
        return int(args.func(args))
    except VaultError as e:  # a wrong, missing or unusable key: one plain line, never a traceback
        print(f"error: {' '.join(str(e).split())}", file=sys.stderr)
        return 78 if getattr(args, "command", None) == "serve" else 1
    except SchemaTooNew as e:  # exit 78 + RestartPreventExitStatus=78: a service must not crash-loop on this
        print(f"error: {e}", file=sys.stderr)
        return SchemaTooNew.exit_code
    except ValueError as e:
        # a malformed or too large port offset: never read as "no offset" (that is the live apps' ports), and one
        # plain line instead of a traceback
        if "PA_CONSOLE_PORT_OFFSET" not in str(e):
            raise
        print(f"error: {e}. Nothing was started or contacted.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
