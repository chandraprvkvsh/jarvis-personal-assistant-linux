"""`pa console list|status|up|down|open|logs|window`."""

from __future__ import annotations

import argparse
import atexit
import os
import secrets
import sys
import time
from collections.abc import Callable
from pathlib import Path

from personal_assistant import ports
from personal_assistant.console import ConsoleConfigError, ConsoleError, Supervisor
from personal_assistant.console.supervisor import Result, effective_port


def _audit(sid: str, event: str, outcome: str) -> None:
    from personal_assistant import paths
    from personal_assistant.data.db import audit, connect

    conn = connect(paths.db_path())
    try:
        audit(conn, "user", event, outcome=f"{sid}: {outcome}", detail={"via": "cli"})
    finally:
        conn.close()


def _sup() -> Supervisor:
    return Supervisor(audit=_audit)


def _err(msg: str) -> int:
    print(f"error: {msg}", file=sys.stderr)
    return 2


def _top_warnings(sup: Supervisor) -> None:
    """Problems that affect every row (a bad PA_CONSOLE_PORT_OFFSET, a loose config.toml) are said once, first."""
    for w in sup.registry.warnings:
        print(f"warning: {w}", file=sys.stderr)
    try:
        ports.port_offset()
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)


def _list(_a: argparse.Namespace) -> int:
    sup = _sup()
    _top_warnings(sup)
    print(f"{'id':<14}{'kind':<10}{'port':<7}{'on':<4}title")
    for s in sup.registry.all():
        try:
            port = effective_port(s)
        except ConsoleError:
            port = None
        print(f"{s.id:<14}{s.kind:<10}{port if port else '-':<7}{'yes' if s.enabled else 'no':<4}{s.title}")
    return 0


def _status(a: argparse.Namespace) -> int:
    sup = _sup()
    _top_warnings(sup)
    for st in sup.status(a.id):
        if st.state == "error":
            print(f"{st.id}: error")  # the cause was printed once, above
        else:
            print(st.line() + (f"  {st.url}" if st.url and st.state == "running" else ""))
    return 0


def _report(results: list[Result]) -> int:
    for r in results:
        print(r.message)
    return 0 if all(r.ok for r in results) else 1


def _up(a: argparse.Namespace) -> int:
    return _report(_sup().up(a.id))


def _down(a: argparse.Namespace) -> int:
    return _report(_sup().down(a.id))


def _logs(a: argparse.Namespace) -> int:
    text = _sup().logs(a.id, a.tail)
    print(text.rstrip("\n") if text.strip() else f"{a.id}: no output yet")
    return 0


def _open(a: argparse.Namespace) -> int:
    import webbrowser

    sup = _sup()
    url = sup.open_url(a.id)
    st = sup.status(a.id)[0]
    if st.state != "running":
        print(f"{st.line()}; start it with `pa console up {a.id}`")
        return 1
    if not webbrowser.open(url):
        print(url)
    return 0


_BROWSERS = ("chromium", "google-chrome", "google-chrome-stable", "chromium-browser")


def _launch(url: str) -> str:
    """Open `url` as an app-style window if a Chromium-family browser exists, else the default opener.
    Returns what was used ('' when nothing could be started). `url` must not carry a secret: the program's argv is
    visible to every process of this user (`ps`). `pa console window` passes a file:// handoff page instead."""
    import shutil
    import subprocess

    if sys.platform == "darwin":
        cmd = ["open", url]
    else:
        exe = next((b for b in _BROWSERS if shutil.which(b)), None)
        cmd = [exe, f"--app={url}"] if exe else ["xdg-open", url]
    if shutil.which(cmd[0]) is None:
        return ""
    try:
        subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )  # noqa: S603
    except OSError:
        return ""
    return cmd[0]


def _server_up(base: str) -> bool:
    import urllib.request

    try:
        with urllib.request.urlopen(f"{base}/api/v1/health", timeout=2) as r:  # noqa: S310 - loopback only
            return bool(r.status == 200)
    except OSError:
        return False


def _window(_a: argparse.Namespace) -> int:
    from personal_assistant import ports
    from personal_assistant.security.auth import create_login_token

    base = ports.assistant_url()
    print(f"Console page: {base}/console")
    if not _server_up(base):
        print("The assistant is not running. Start it with `pa serve`, then run this again.")
        return 1
    handoff = _write_handoff(f"{base}/auth?t={create_login_token()}&next=/console")
    try:
        how = _launch(handoff.as_uri())
        if how:
            time.sleep(HANDOFF_WAIT)  # the browser reads the page at once; then it is deleted
    finally:
        handoff.unlink(missing_ok=True)
    if not how:
        print("No browser could be started. Run `pa open` to sign in, then go to the page above.")
        return 1
    print(f"Opened with {how}. The sign-in link works once, for 60 seconds.")
    return 0


HANDOFF_WAIT = 3.0


def _write_handoff(login_url: str) -> Path:
    """A 0600 page in the console run folder (0700) that sends the browser to the login address. The token reaches the
    browser through this file, never through its command line. Stale pages from an interrupted run are swept first."""
    import html

    from personal_assistant import paths

    run = paths.console_root() / "run"  # the console's own folder, never the offset sandbox
    for d in (run.parent, run):
        d.mkdir(parents=True, exist_ok=True, mode=0o700)
        os.chmod(d, 0o700)
    for old in run.glob("window-*.html"):
        old.unlink(missing_ok=True)
    target = html.escape(login_url, quote=True)
    page = (
        '<!doctype html><meta charset="utf-8"><title>Opening the console</title>'
        f'<meta http-equiv="refresh" content="0;url={target}">'
        f'<p>Opening the console... <a href="{target}">continue</a></p>'
    )
    path = run / f"window-{secrets.token_hex(8)}.html"
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(page)
    atexit.register(path.unlink, missing_ok=True)
    return path


def _guard(fn: Callable[[argparse.Namespace], int]) -> Callable[[argparse.Namespace], int]:
    def run(a: argparse.Namespace) -> int:
        try:
            return int(fn(a))
        except (ConsoleError, ConsoleConfigError) as e:
            return _err(" ".join(str(e).split()))

    return run


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    c = sub.add_parser("console", help="start, stop, check and open every app and tool (Jarvis Console)")
    cs = c.add_subparsers(dest="console_cmd", required=True)
    cs.add_parser("list", help="the services the console knows").set_defaults(func=_guard(_list))
    cs.add_parser("window", help="open the Console page as an app-style window").set_defaults(
        func=_guard(_window)
    )
    for name, fn, text in (
        ("status", _status, "state of one service or all"),
        (
            "up",
            _up,
            "start one service, or `all` = the core apps (planner, vitalis, work) plus [console] autostart",
        ),
        ("down", _down, "stop one service or all (only what the console started)"),
        ("open", _open, "open a running service in the browser"),
    ):
        p = cs.add_parser(name, help=text)
        p.add_argument(
            "id",
            nargs="?" if name == "status" else None,
            default="all",
            metavar="ID|all" if name != "open" else "ID",
        )
        p.set_defaults(func=_guard(fn))
    lg = cs.add_parser("logs", help="the last lines a service printed (docker compose logs for searxng)")
    lg.add_argument("id", metavar="ID")
    lg.add_argument("--tail", type=int, default=200, help="how many lines (1-2000, default 200)")
    lg.set_defaults(func=_guard(_logs))
