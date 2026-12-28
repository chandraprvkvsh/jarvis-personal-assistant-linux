"""`pa install-service` subcommand. cli.py (A) calls `register(subparsers)`."""

from __future__ import annotations

import argparse

from personal_assistant.packaging import service


def _install_service(args: argparse.Namespace) -> int:
    try:
        plan = service.make_plan(exec_start=args.exec_start)
        for line in service.install(plan, write=args.write, enable=args.enable):
            print(line)
    except (service.ServiceError, OSError) as e:
        print(f"error: {e}")
        return 1
    return 0


def register(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = subparsers.add_parser("install-service", help="preview or write the systemd/launchd service")
    p.add_argument("--write", action="store_true", help="write the files (default: preview only)")
    p.add_argument("--enable", action="store_true", help="enable and start the service (needs --write)")
    p.add_argument("--exec-start", default=None, metavar="PATH", help="absolute path of the `pa` executable")
    p.set_defaults(func=_install_service)
