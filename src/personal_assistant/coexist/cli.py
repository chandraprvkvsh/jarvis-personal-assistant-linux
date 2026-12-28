"""`pa hotkey` (this module) and `pa doctor --coexist` (see coexist/doctor.py). cli.py calls register()."""

from __future__ import annotations

import argparse

from personal_assistant.coexist import hotkey


def _hotkey(args: argparse.Namespace) -> int:
    mode = "install" if args.install else "print" if args.print else "check"
    return hotkey.run_cli(
        mode=mode,
        dry_run=args.dry_run,
        yes=args.yes,
        pa_path=args.pa,
        ptt=args.ptt_binding,
        stop=args.stop_binding,
        replace=args.replace,
    )


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    h = subparsers.add_parser(
        "hotkey", help="GNOME shortcuts for push-to-talk and stop (read-only unless --install --yes)"
    )
    g = h.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true", help="report conflicts (default; changes nothing)")
    g.add_argument("--print", action="store_true", help="print the exact gsettings commands; runs nothing")
    g.add_argument("--install", action="store_true", help="append the shortcuts (needs --yes, or --dry-run)")
    h.add_argument(
        "--replace",
        action="store_true",
        help="with --install or --print: also rewrite the assistant's own two shortcuts when they run an older install",
    )
    h.add_argument("--dry-run", action="store_true", help="with --install: show, change nothing")
    h.add_argument("--yes", action="store_true", help="with --install: really run the commands")
    h.add_argument("--pa", default=None, metavar="PATH", help="absolute path of the pa command to bind")
    h.add_argument("--ptt-binding", default=hotkey.PTT_BINDING, metavar="ACCEL")
    h.add_argument("--stop-binding", default=hotkey.STOP_BINDING, metavar="ACCEL")
    h.set_defaults(func=_hotkey)
