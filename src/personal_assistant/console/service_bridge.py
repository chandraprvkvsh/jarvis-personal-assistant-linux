"""The console's view of the apps when jarvis.service runs them.

Two things can start Jarvis's apps: the console supervisor (`pa console up`, `pa app` without a unit) and jarvis.service
(`pa services run`, one user unit for every app). Once the unit file exists it is the one launch path
(appshell/service_mode.py). The console page, `pa console status` and the console.* tools still asked the supervisor,
which knows only its own records and the old default ports: on a fresh `--all` install "what is running?" answered
"planner refused; vitalis refused; ... assistant refused" while everything was up.

With the unit installed, the console ids below are answered by the services manager (its control socket, else its
status file, else a direct health probe; all read-only), and start / stop are requests to that manager. Tools that
jarvis.service does not run (model-harness, tracefence, jarvis-computer-use-agent, voicelog) stay the console's own.
"""

from __future__ import annotations

import time
from typing import Any

from personal_assistant.console.supervisor import (
    DISABLED,
    REFUSED,
    RUNNING,
    STARTING,
    STOPPED,
    Result,
    Status,
)
from personal_assistant.services import daemon

UNIT = "jarvis.service"
START_HINT = f"start Jarvis's services: systemctl --user start {UNIT}"
# console id -> service name in the services catalogue
MAP = {
    "planner": "planner",
    "vitalis": "vitalis",
    "work": "work",
    "business_hub": "business-hub",
    "focus_shield": "work",  # Focus Shield is served by the Work app
    "daybook": "daybook",
    "wellbeing": "wellbeing",
    "searxng": "searxng",
    "reminders": "reminders",  # the planner's reminder clock: the unit's one, never a second `momentum daemon`
    "assistant": "assistant",
}
SELF = "assistant"
CACHE_S = 2.0  # one status round-trip serves a whole `status all`
_CACHE: dict[str, tuple[float, Any, list[dict[str, Any]]]] = {}
_STATE = {
    "running": RUNNING,
    "degraded": RUNNING,
    "starting": STARTING,
    "waiting": STARTING,
    "restarting": STARTING,
}


def active() -> bool:
    try:
        from personal_assistant.appshell import service_mode

        return service_mode.installed()
    except Exception:  # noqa: BLE001 - cannot tell: the console keeps its own view
        return False


def covers(sid: str) -> bool:
    return sid in MAP and active()


BROKEN_NOTE = "Jarvis's services.toml cannot be read (check: pa services doctor); this is what the running manager reports"
_NOTE: dict[str, str] = {"v": ""}


def _fallback_rows(cat: Any) -> list[dict[str, Any]]:
    from personal_assistant.services.cli import current_status

    return current_status(cat)[1]


def _snapshot(fresh: bool = False) -> tuple[Any, dict[str, dict[str, Any]]] | None:
    """(catalogue, rows by service name), or None when the catalogue cannot be read."""
    hit = _CACHE.get("v")
    if hit is not None and not fresh and time.monotonic() - hit[0] < CACHE_S:
        return hit[1], {r["name"]: r for r in hit[2]}
    try:
        from personal_assistant.services.catalogue import CatalogueError, builtin_path, load

        try:
            cat = load()
            _NOTE["v"] = ""
        except CatalogueError:
            # the user's override is damaged, but a manager that is already running still knows what it runs:
            # show that (it said "stopped" for every app while all of them ran)
            cat = load(builtin_path())
            _NOTE["v"] = BROKEN_NOTE
        reply = daemon.request({"op": "status"}, timeout=5)
        if reply and reply.get("ok"):
            rows = list(reply["services"])
        elif _NOTE["v"]:
            return None
        else:
            rows = _fallback_rows(cat)
    except Exception:  # noqa: BLE001 - a broken catalogue or socket: said as one row detail by the caller
        return None
    _CACHE["v"] = (time.monotonic(), cat, rows)
    return cat, {r["name"]: r for r in rows if isinstance(r, dict) and isinstance(r.get("name"), str)}


def _to_status(sid: str, cat: Any, row: dict[str, Any] | None) -> Status:
    name = MAP[sid]
    spec = cat.services.get(name)
    port = spec.port if spec is not None else None
    note = _NOTE["v"]
    if note and row is not None and isinstance(row.get("port"), int):
        port = row["port"]  # the built-in catalogue's port is not what the manager runs
    if spec is None or row is None:
        return Status(sid, STOPPED, f"{UNIT} does not list {name}", port=port)
    if not spec.enabled and not note:
        return Status(sid, DISABLED, f"disabled in Jarvis's services.toml ([service.{name}] enabled = false)", port=port)  # fmt: skip
    raw = str(row.get("state") or "")
    state = _STATE.get(raw, STOPPED)
    bits = [f"run by {UNIT}"] if state == RUNNING else []
    if raw not in ("running", "stopped"):
        bits.append(raw)
    for key in ("detail", "last_error", "hint"):
        v = " ".join(str(row.get(key) or "").split())
        if v and v not in bits and (state != RUNNING or key == "detail"):
            bits.append(v)
    if state == STOPPED and not bits:
        bits.append(f"not running; start it with: pa services up {name}")
    if note:
        bits.insert(0, note)
    url = f"http://127.0.0.1:{port}/" if port and state == RUNNING else None
    pid = row.get("pid") if isinstance(row.get("pid"), int) else None
    return Status(sid, state, "; ".join(bits)[:300], pid=pid, url=url, port=port)


def status_for(sid: str, *, fresh: bool = False) -> Status | None:
    """The service's state as jarvis.service sees it; None when this id is not one of its services (or no unit)."""
    if not covers(sid):
        return None
    snap = _snapshot(fresh)
    if snap is None:
        return Status(
            sid, STOPPED, "Jarvis's services catalogue could not be read; check: pa services doctor"
        )
    cat, rows = snap
    return _to_status(sid, cat, rows.get(MAP[sid]))


def _enabled(cat: Any, name: str) -> bool:
    spec = cat.services.get(name)
    return bool(spec is not None and spec.enabled)


def _needed_by_self(cat: Any) -> set[str]:
    """The services the assistant cannot run without: its hard dependencies, and theirs, and the host of each."""
    need: set[str] = set()
    todo = [MAP[SELF]]
    while todo:
        spec = cat.services.get(todo.pop())
        if spec is None:
            continue
        for n in (*spec.depends_on, *((spec.provided_by,) if spec.provided_by else ())):
            if n not in need:
                need.add(n)
                todo.append(n)
    return need


def _stop_refusal(sid: str, now: Status) -> Result | None:
    """The manager stops a service together with everything that depends on it. For an app the assistant depends on
    that is the assistant itself: the window dies and stays dead (a requested stop is not restarted). Refused here,
    with the two commands that do what the user may have meant."""
    snap = _snapshot()
    if snap is None or MAP[sid] not in _needed_by_self(snap[0]):
        return None
    name = MAP[sid]
    return Result(
        False,
        now,
        f"{sid}: Jarvis itself needs this app, so stopping it would stop Jarvis and this window. To restart it: "
        f"pa services restart {name}. To stop everything: systemctl --user stop {UNIT}",
    )


def act(sid: str, op: str, *, kill: bool = False) -> Result:
    """`up` or `down` for one console id, asked of the manager. The assistant is never stopped from its own console."""
    name = MAP[sid]
    now = status_for(sid) or Status(sid, STOPPED)
    if sid == SELF:
        if op == "up":
            return Result(now.state == RUNNING, now, f"{sid}: this is the assistant you are using; it is already running")  # fmt: skip
        return Result(False, now, f"{sid}: this is the assistant you are using; stop or restart it with: pa services restart assistant")  # fmt: skip
    if op == "up" and kill:
        st = Status(
            sid, REFUSED, "the kill switch is on; nothing starts until it is turned off", port=now.port
        )
        return Result(False, st, f"{sid}: {st.detail}")
    if now.state == DISABLED:
        return Result(False, now, f"{sid}: {now.detail}")
    if op == "down":
        refused = _stop_refusal(sid, now)
        if refused is not None:
            return refused
    return _send(op, [name], {sid: name})[0]


def _send(op: str, names: list[str], ids: dict[str, str]) -> list[Result]:
    try:
        reply = daemon.request({"op": op, "names": names}, timeout=180)
    except Exception:  # noqa: BLE001
        reply = None
    _CACHE.clear()
    out = []
    for sid in ids:
        st = status_for(sid, fresh=False) or Status(sid, STOPPED)
        if reply is None:
            out.append(Result(False, st, f"{sid}: the Jarvis manager is not running; {START_HINT}"))
        elif not reply.get("ok"):
            out.append(
                Result(False, st, f"{sid}: {' '.join(str(reply.get('error', 'refused')).split())[:200]}")
            )
        else:
            want = RUNNING if op == "up" else STOPPED
            ok = st.state == want or (op == "up" and st.state == STARTING)
            verb = {RUNNING: "is running", STARTING: "is starting", STOPPED: "stopped"}.get(
                st.state, st.state
            )
            extra = f" ({st.detail})" if st.detail and not ok else ""
            out.append(Result(ok, st, f"{sid}: {verb} (run by {UNIT}){extra}"))
    return out


def act_all(op: str, *, kill: bool = False) -> list[Result]:
    """`up all`: every enabled login service that is not running. `down all`: every running one. Never the assistant."""
    snap = _snapshot(True)
    if snap is None:
        st = Status(
            "planner", STOPPED, "Jarvis's services catalogue could not be read; check: pa services doctor"
        )
        return [Result(False, st, f"planner: {st.detail}")]
    cat, rows = snap
    ids: dict[str, str] = {}
    kept: list[Result] = []
    needed = _needed_by_self(cat) if op == "down" else set()
    for sid, name in MAP.items():
        if sid == SELF or name in ids.values() or not _enabled(cat, name):
            continue
        st = _to_status(sid, cat, rows.get(name))
        spec = cat.services[name]
        if name in needed:  # never in a stop request: the manager would stop the assistant with it
            if st.state != STOPPED:
                refused = _stop_refusal(sid, st)
                if refused is not None:
                    kept.append(refused)
            continue
        if (op == "up" and st.state != RUNNING and spec.start_at_login) or (
            op == "down" and st.state != STOPPED
        ):
            ids[sid] = name
    if not ids:
        return kept
    if op == "up" and kill:
        return [act(sid, "up", kill=True) for sid in ids]
    return [*_send(op, list(ids.values()), ids), *kept]


def open_url(sid: str, open_path: str = "/") -> str | None:
    st = status_for(sid)
    if st is None or st.port is None:
        return None
    return f"http://127.0.0.1:{st.port}{open_path}"
