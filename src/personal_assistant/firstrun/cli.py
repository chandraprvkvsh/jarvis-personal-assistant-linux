"""`pa setup` and `pa setup --check [--json]`."""

from __future__ import annotations

import argparse
import json

from personal_assistant.firstrun import check
from personal_assistant.firstrun.deps import Deps, default_deps
from personal_assistant.firstrun.ui import UI, TerminalPrompter
from personal_assistant.firstrun.wizard import STEP_IDS, run_wizard


def run_check(*, json_out: bool, deps: Deps | None = None) -> int:
    items = check.collect(deps or default_deps())
    print(json.dumps(check.to_json(items), indent=1) if json_out else check.render(items))
    return check.exit_code(items)


def _run(args: argparse.Namespace) -> int:
    if args.json and not args.check:
        print("error: --json goes with --check")
        return 2
    if args.check:
        return run_check(json_out=args.json)
    return run_wizard(
        UI(TerminalPrompter(), yes=args.yes), default_deps(), only=args.step, again=args.again
    ).exit_code


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = sub.add_parser(
        "setup",
        help="first-run setup, once, with the keyboard (then live hands-free); --check shows readiness",
    )
    p.add_argument(
        "--check", action="store_true", help="non-interactive readiness checklist; exit 0 when ready, else 1"
    )
    p.add_argument("--json", action="store_true", help="with --check: machine-readable output")
    p.add_argument(
        "--yes", action="store_true", help="accept the harmless go-ahead prompts; it can never grant consent"
    )
    p.add_argument("--step", choices=STEP_IDS, default=None, help="run one step only")
    p.add_argument("--again", action="store_true", help="ask decisions that were already made")
    p.set_defaults(func=_run)
