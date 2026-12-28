"""`pa services status|up|down|restart|logs|doctor|smoke|run|unit`.

up/down/restart talk to the running jarvis.service manager (control socket). With no manager running, `up` starts
jarvis.service through systemctl --user when its unit is installed, and otherwise says how to run it.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from personal_assistant.services import daemon
from personal_assistant.services.catalogue import Catalogue, CatalogueError, load
from personal_assistant.services.unit import UNIT_NAME, UnitError, render

STALE = 20.0  # seconds after which status.json is not trusted (the manager writes it every few seconds)
ICON = {"green": "OK  ", "yellow": "..  ", "red": "XX  "}


def _cat() -> Catalogue:
    return load()


def unit_path() -> Path:
    from personal_assistant.paths import user_config_home

    return user_config_home() / "systemd" / "user" / UNIT_NAME


def probe_status(cat: Catalogue) -> list[dict[str, Any]]:
    """No manager running: ask each health URL directly (read-only; nothing is started)."""
    from personal_assistant.services.manager import color, http_health

    rows = []
    for n in cat.order():
        s = cat.services[n]
        up = bool(s.health_url and http_health(s.health_url))
        state = "running" if up else "stopped"
        rows.append({
            "name": n, "title": s.title, "kind": s.kind, "state": state, "color": color(state),
            "detail": "answering (manager not running)" if up else "manager not running",
            "last_error": "", "hint": "" if up else "start Jarvis's services: systemctl --user start jarvis.service",
            "port": s.port, "url": s.health_url, "pid": None, "restarts": 0, "start_at_login": s.start_at_login,
        })  # fmt: skip
    return rows


def current_status(cat: Catalogue) -> tuple[str, list[dict[str, Any]]]:
    """(source, rows): the live manager, else a fresh status.json, else a direct probe."""
    reply = daemon.request({"op": "status"}, timeout=5)
    if reply and reply.get("ok"):
        return "manager", list(reply["services"])
    try:
        data = json.loads(daemon.status_path().read_text())
        if time.time() - float(data.get("updated", 0)) < STALE and not data.get("stopped"):
            return "status file", list(data["services"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return "probe", probe_status(cat)


def _print_rows(rows: list[dict[str, Any]], source: str) -> None:
    print(f"{'':4}{'service':<13}{'state':<12}{'port':<7}detail")
    for r in rows:
        port = r.get("port") or "-"
        print(
            f"{ICON.get(r['color'], '    ')}{r['name']:<13}{r['state']:<12}{port!s:<7}{r.get('detail', '')}"
        )
        if r["color"] != "green" and r.get("last_error"):
            print(f"{'':17}last error: {r['last_error']}")
        if r["color"] != "green" and r.get("hint"):
            print(f"{'':17}fix: {r['hint']}")
    if source != "manager":
        print(
            f"(from {source}: the Jarvis manager is not answering; start it: systemctl --user start {UNIT_NAME})"
        )


def _status(a: argparse.Namespace) -> int:
    cat = _cat()
    source, rows = current_status(cat)
    if a.name:
        cat.get(a.name)
        rows = [r for r in rows if r["name"] == a.name]
    if a.json:
        print(json.dumps({"source": source, "services": rows}, indent=2))
    else:
        _print_rows(rows, source)
    return 0 if all(r["color"] != "red" or r["state"] == "stopped" for r in rows) else 1


def _systemctl() -> str:
    return os.environ.get("JARVIS_SYSTEMCTL", "").strip() or "systemctl"


def _control(op: str, names: list[str] | None) -> int:
    cat = _cat()
    for n in names or []:
        cat.get(n)
    reply = daemon.request({"op": op, "names": names}, timeout=180)
    if reply is None:
        if op == "up" and unit_path().is_file():
            r = subprocess.run([_systemctl(), "--user", "start", UNIT_NAME], check=False)  # noqa: S603
            if r.returncode != 0:
                print(f"error: systemctl --user start {UNIT_NAME} failed", file=sys.stderr)
                return 1
            print(
                f"started {UNIT_NAME}; it brings up every service at login order. Check: pa services status"
            )
            if names:
                time.sleep(1)
                reply = daemon.request({"op": op, "names": names}, timeout=180)
            if reply is None:
                if names:
                    print(f"error: the Jarvis manager did not answer; {', '.join(names)} was not started. "
                          f"Try again: pa services up {names[0]}", file=sys.stderr)  # fmt: skip
                    return 1
                return 0
        else:
            print(f"error: the Jarvis manager is not running. Start it: systemctl --user start {UNIT_NAME} "
                  "(or run it in a terminal: pa services run)", file=sys.stderr)  # fmt: skip
            return 1
    if not reply.get("ok"):
        print(f"error: {reply.get('error', 'refused')}", file=sys.stderr)
        return 2
    if op == "down":
        done = reply.get("names") or []
        bad = [s for s in reply.get("services") or [] if s["name"] in done and s["state"] == "failed"]
        for s in bad:
            print(f"error: {s['name']} {s['detail']}: {s['last_error']}", file=sys.stderr)
        if bad:
            return 1
    print(f"{op}: {', '.join(reply.get('names') or []) or 'nothing to do'}")
    return 0


def _up(a: argparse.Namespace) -> int:
    return _control("up", [a.name] if a.name else None)


def _down(a: argparse.Namespace) -> int:
    return _control("down", [a.name] if a.name else None)


def _restart(a: argparse.Namespace) -> int:
    return _control("restart", [a.name])


def _logs(a: argparse.Namespace) -> int:
    cat = _cat()
    spec = cat.get(a.name)
    if spec.provided_by:
        spec = cat.get(spec.provided_by)
    if spec.kind == "docker-compose":
        from personal_assistant.services.dockerctl import DockerRefused, JarvisDocker

        try:
            res = JarvisDocker(cat, state_dir=daemon.state_dir() / "compose").logs(spec.name, a.lines)
        except DockerRefused as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        print(res.output)
        return 0 if res.ok else 1
    p = daemon.state_dir() / "log" / f"{spec.name}.log"
    try:
        lines = p.read_text(errors="replace").splitlines()
    except FileNotFoundError:
        print(f"no log yet for {spec.name} ({p})")
        return 0
    print("\n".join(lines[-a.lines :]))
    return 0


def _doctor(a: argparse.Namespace) -> int:
    from personal_assistant.services import envfiles, preflight

    cat = _cat()
    if a.fix:
        for st in envfiles.ensure_all(cat):
            print(f"env file {st.path}: {st.state}" + (f" ({st.detail})" if st.detail else ""))
    only = [a.name] if a.name else None
    findings = preflight.run(cat, only) + preflight.speech(cat, only)
    if a.json:
        print(json.dumps([f.__dict__ for f in findings], indent=2))
    else:
        for f in findings:
            mark = {"ok": "OK  ", "warn": "WARN", "fail": "FAIL"}[f.level]
            print(f"{mark}  {f.service:<12} {f.check:<12} {f.message}")
            if f.hint and f.level != "ok":
                print(f"{'':6}{'':<12} {'':<12} fix: {f.hint}")
        unit = unit_path()
        print(f"{'OK  ' if unit.is_file() else 'WARN'}  {'jarvis':<12} {'unit':<12} {unit} "
              f"{'installed' if unit.is_file() else 'not installed (optional: README, Start at login)'}")  # fmt: skip
    return 1 if any(f.level == "fail" for f in findings) else 0


def _smoke(a: argparse.Namespace) -> int:
    from personal_assistant.services import smoke

    return smoke.main(sandbox=a.sandbox, names=[a.name] if a.name else None, as_json=a.json, write=a.write)


def _run(a: argparse.Namespace) -> int:
    return daemon.run(once=a.once)


def _unit(a: argparse.Namespace) -> int:
    pa = a.pa or str(Path(sys.executable).with_name("pa"))
    if not a.pa and not Path(pa).is_file():
        print(
            f"error: {pa} does not exist; name the program: pa services unit --pa /path/to/pa",
            file=sys.stderr,
        )
        return 2
    try:
        sys.stdout.write(render(pa))
    except UnitError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


def _line_count(raw: str) -> int:
    n = int(raw)
    if n < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return n


def register(sub: Any) -> None:
    p = sub.add_parser(
        "services", help="Jarvis's background services: status, up, down, restart, logs, doctor, smoke"
    )
    ss = p.add_subparsers(dest="services_cmd", required=True)
    st = ss.add_parser("status", help="green/red per service, last error and fix")
    st.add_argument("name", nargs="?")
    st.add_argument("--json", action="store_true")
    st.set_defaults(func=_guard(_status))
    for verb, fn, helptext in (("up", _up, "start (all at-login services, or one)"),
                               ("down", _down, "stop (all, or one and what depends on it)")):  # fmt: skip
        x = ss.add_parser(verb, help=helptext)
        x.add_argument("name", nargs="?")
        x.set_defaults(func=_guard(fn))
    rs = ss.add_parser("restart", help="restart one service")
    rs.add_argument("name")
    rs.set_defaults(func=_guard(_restart))
    lg = ss.add_parser("logs", help="the last lines of a service's log")
    lg.add_argument("name")
    lg.add_argument("-n", "--lines", type=_line_count, default=80)
    lg.set_defaults(func=_guard(_logs))
    dr = ss.add_parser("doctor", help="preflight: can every service start without a password or unlock?")
    dr.add_argument("name", nargs="?")
    dr.add_argument(
        "--fix", action="store_true", help="create missing secret env files (mode 600, never printed)"
    )
    dr.add_argument("--json", action="store_true")
    dr.set_defaults(func=_guard(_doctor))
    sm = ss.add_parser("smoke", help="one real call per service through Jarvis's adapters")
    sm.add_argument("name", nargs="?")
    sm.add_argument(
        "--sandbox", action="store_true", help="start throwaway copies on ports 28450-28499 and test those"
    )
    sm.add_argument(
        "--write", action="store_true", help="production only: also create a smoke task/reminder/log"
    )
    sm.add_argument("--json", action="store_true")
    sm.set_defaults(func=_guard(_smoke))
    rn = ss.add_parser("run", help="the manager loop (what jarvis.service runs)")
    rn.add_argument("--once", action="store_true", help=argparse.SUPPRESS)
    rn.set_defaults(func=_guard(_run))
    un = ss.add_parser("unit", help="print the jarvis.service unit")
    un.add_argument("--pa", default="")
    un.set_defaults(func=_guard(_unit))


def _guard(fn: Any) -> Any:
    def inner(a: argparse.Namespace) -> int:
        try:
            return int(fn(a))
        except CatalogueError as e:
            print(f"error: {' '.join(str(e).split())}", file=sys.stderr)
            return 2

    return inner
