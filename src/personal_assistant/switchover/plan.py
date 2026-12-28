"""Turn an inventory into conflicts, blockers and the ordered steps `apply` would take. Pure: reads files only."""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from personal_assistant.services import unit as jarvis_unit
from personal_assistant.services.catalogue import Catalogue, ServiceSpec
from personal_assistant.switchover import inventory
from personal_assistant.switchover.model import (
    JARVIS_BIN,
    JARVIS_DESKTOP,
    JARVIS_UNIT,
    MANAGED_BY,
    MANAGED_KEY,
    NOTIFIER_EXEC,
    RETIRE_UNITS,
    Finding,
    Inventory,
    Root,
    Step,
    UnitInfo,
)
from personal_assistant.switchover.systemctl import NoSystemctl, Systemctl

_SAFE_PATH = re.compile(r"\A/[A-Za-z0-9_./+-]+\Z")
_SAFE_ARG = re.compile(r"\A[A-Za-z0-9_./+=-]+\Z")
ON = ("enabled", "enabled-runtime")
RUNNING = ("active", "activating", "reloading")
UNIT_MARKER = f"# managed-by: {MANAGED_BY}"


def pa_runs_services(pa: str) -> bool:
    """Does this `pa` know `pa services` (what jarvis.service runs)? One `pa services --help`, nothing else. An older
    install (the trial install before) answers "invalid choice": with it jarvis.service could never start."""
    try:
        r = subprocess.run([pa, "services", "--help"], capture_output=True, timeout=120, check=False)  # noqa: S603
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0


@dataclass
class Ctx:
    root: Root
    catalogue: Catalogue
    pa: str  # the one `pa` program jarvis.service and the launcher run
    systemctl: Systemctl = field(default_factory=NoSystemctl)
    probe: inventory.Probe = lambda port: inventory.tcp_probe(port)  # looked up late: tests replace it
    launcher_args: tuple[str, ...] = ("app",)  # the app window; `open` is a tab in the default browser
    keep: frozenset[str] = frozenset()  # old units the user wants left running (shrinks the allow-list)
    start: bool = True
    accept_unused_data: bool = False
    suite: str = ""
    now: Callable[[], datetime] = lambda: datetime.now(UTC)
    pa_ok: Callable[[str], bool] = lambda pa: pa_runs_services(pa)  # looked up late: tests replace it


@dataclass
class Plan:
    inventory: Inventory
    conflicts: list[Finding]
    blockers: list[Finding]
    steps: list[Step]
    kept: list[str]

    @property
    def retire_units(self) -> list[str]:
        return [s.target for s in self.steps if s.kind == "disable-unit"]


def _provider(cat: Catalogue, s: ServiceSpec) -> ServiceSpec:
    return cat.services.get(s.provided_by, s) if s.provided_by else s


def _live(u: UnitInfo) -> bool:
    return u.enabled in ON or u.active in RUNNING


def assistant_port(cat: Catalogue) -> int | None:
    s = cat.services.get("assistant")
    return s.port if s else None


def launcher_text(ctx: Ctx) -> str:
    port = assistant_port(ctx.catalogue)
    env = f"PA_PORT={port} " if port else ""
    return (
        "#!/bin/sh\n"
        f"# managed-by: {MANAGED_BY} (the one Jarvis launcher; `pa switchover restore` puts the old ones back)\n"
        f'{env}exec {ctx.pa} {" ".join(ctx.launcher_args)} "$@"\n'
    )


def desktop_text(ctx: Ctx) -> str:
    return "\n".join([
        "[Desktop Entry]", "Type=Application", "Version=1.5", "Name=Jarvis", "GenericName=Personal assistant",
        "Comment=Your private assistant: talk or type, see your day, start your apps",
        f"Exec={ctx.root.bin / JARVIS_BIN}", "Icon=jarvis", "Terminal=false", "Categories=Utility;",
        "StartupNotify=true", f"{MANAGED_KEY}={MANAGED_BY}", "",
    ])  # fmt: skip


def _coverage(ctx: Ctx, inv: Inventory, retire: list[UnitInfo]) -> list[Finding]:
    """Refuse to retire an old app whose records the new services would not pick up."""
    out: list[Finding] = []
    cat = ctx.catalogue
    bindir = Path(ctx.pa).parent
    for u in retire:
        old = RETIRE_UNITS[u.name]
        svc = cat.services.get(old.replaced_by)
        prov = _provider(cat, svc) if svc else None
        ok = bool(svc and prov and svc.enabled and prov.enabled and prov.start_at_login)
        if old.data_app and u.data_exists:
            if not (ok and svc and svc.data_dir == old.data_dir):
                out.append(Finding("uncovered-data", "BLOCK",
                    f"{u.name} works on {ctx.root.data / str(old.data_dir)} and no enabled Jarvis service "
                    f"([service.{old.replaced_by}], data_dir = \"{old.data_dir}\", start_at_login) covers that folder",
                    f"enable that service in services.toml, or keep the old unit: --keep {u.name}"))  # fmt: skip
                continue
        elif not ok:
            out.append(Finding("no-replacement", "BLOCK",
                f"{u.name} would be retired but Jarvis's [service.{old.replaced_by}] is missing or disabled",
                f"enable it in services.toml, or keep the old unit: --keep {u.name}"))  # fmt: skip
            continue
        if prov and prov.kind == "process" and prov.command:
            prog = bindir / Path(prov.command[0]).name if prov.command[0].startswith("{bin}/") else None
            if prog is not None and not os.access(prog, os.X_OK):
                out.append(Finding("program-missing", "BLOCK",
                    f"{u.name} would be retired but its replacement's program {prog} is not installed",
                    "install the suite into that environment first, or pass --pa for the right one"))  # fmt: skip
    uniq: dict[str, Finding] = {}
    for f in out:
        uniq.setdefault(f.text, f)
    return list(uniq.values())


def _unused_assistant_data(ctx: Ctx, inv: Inventory, retire: list[UnitInfo]) -> list[Finding]:
    """An old assistant install with its own database folder: the one Jarvis reads <data>/personal-assistant only.
    BLOCK when that install's unit is about to be retired (unless accepted); WARN when it is merely installed."""
    out: list[Finding] = []
    retiring = {RETIRE_UNITS[u.name].data_dir for u in retire if not RETIRE_UNITS[u.name].data_app}
    seen = {RETIRE_UNITS[u.name].data_dir for u in inv.units
            if u.role == "old" and u.installed and not RETIRE_UNITS[u.name].data_app}  # fmt: skip
    for d in sorted(n for n in seen if n and n != "personal-assistant"):
        base = ctx.root.data / d
        dbs = [p for pat in ("assistant.db", "*/assistant.db", "*/*/assistant.db") for p in base.glob(pat)]
        if dbs:
            block = d in retiring and not ctx.accept_unused_data
            out.append(Finding("unused-assistant-data", "BLOCK" if block else "WARN",
                f"{dbs[0]} is a separate assistant database: the one Jarvis reads "
                f"{ctx.root.data / 'personal-assistant'} and will not show those conversations, tasks or memories "
                "(the file stays on disk, untouched)",
                "import it first (pa import), or pass --accept-unused-data to go ahead without it"))  # fmt: skip
    return out


def _conflicts(ctx: Ctx, inv: Inventory) -> list[Finding]:
    out: list[Finding] = []
    cat = ctx.catalogue
    for u in inv.units:
        if u.role != "old" or not _live(u):
            continue
        old = RETIRE_UNITS[u.name]
        state = f"{u.enabled}/{u.active}"
        if old.replaced_by in cat.services and old.data_dir:
            out.append(Finding("same-data", "WARN",
                f"{u.name} ({state}) and Jarvis's `{old.replaced_by}` service both work on "
                f"{ctx.root.data / old.data_dir}: two copies of {old.app}"))  # fmt: skip
        if old.notifies:
            out.append(Finding("double-notify", "WARN",
                f"{u.name} ({state}) notifies or speaks, and so does Jarvis's `{old.replaced_by}` service: "
                "every reminder would arrive twice"))  # fmt: skip
        if old.microphone:
            out.append(Finding("two-microphones", "WARN",
                f"{u.name} ({state}) listens on the microphone, and so does Jarvis's `voice` service"))  # fmt: skip
    by_port: dict[int, list[str]] = {}
    for u in inv.units:
        if u.port is not None and u.installed and u.role in ("old", "jarvis", "unlisted"):
            by_port.setdefault(u.port, []).append(u.name)
    for port, names in sorted(by_port.items()):
        if len(names) > 1:
            out.append(Finding("same-port", "WARN", f"port {port} is claimed by {', '.join(names)}"))
    for u in inv.units:
        if u.role == "old" and u.listening and u.active not in RUNNING:
            out.append(Finding("orphan-port", "WARN",
                f"port {u.port} answers but {u.name} is {u.active}: something outside systemd started that copy",
                "find it with: ss -ltnp | grep " + str(u.port)))  # fmt: skip
        if u.role == "unlisted" and u.installed:
            twice = " It notifies: reminders may arrive twice." if NOTIFIER_EXEC.search(u.exec_start) else ""
            out.append(Finding("unlisted-unit", "WARN",
                f"{u.name} ({u.enabled}/{u.active}) looks like part of an old install but is not on the "
                f"allow-list: left alone.{twice}",
                f"retire it by hand if it is a duplicate: systemctl --user disable --now {u.name}"))  # fmt: skip
    for f in inv.files:
        if f.role == "unlisted":
            out.append(Finding("unlisted-entry", "INFO",
                f"{f.path} mentions Jarvis but is not on the allow-list: left alone"))  # fmt: skip
    for kind, label in (("desktop", "menu entries"), ("bin", "launchers"), ("autostart", "login entries")):
        n = [f.name for f in inv.files if f.kind == kind and f.role in ("old", "jarvis")]
        if len(n) > 1:
            out.append(Finding("duplicate-entries", "WARN", f"{len(n)} Jarvis {label}: {', '.join(n)}"))
    return out


def build(ctx: Ctx) -> Plan:
    cat = ctx.catalogue
    dirs = tuple(s.data_dir for s in cat.services.values() if s.data_dir)
    inv = inventory.take(ctx.root, ctx.systemctl, ctx.probe, new_port=assistant_port(cat), data_dirs=dirs)
    blockers: list[Finding] = []
    steps: list[Step] = []
    kept = sorted(u.name for u in inv.units if u.role == "old" and u.name in ctx.keep and _live(u))
    retire = [u for u in inv.units if u.role == "old" and u.name not in ctx.keep and _live(u)]

    if not inv.systemctl_ok:
        blockers.append(Finding("no-systemctl", "BLOCK", "systemctl --user did not answer: unit states are unknown",
                                "run inside your desktop session (or pass --systemctl with --root)"))  # fmt: skip
    if not _SAFE_PATH.match(ctx.pa) or not all(_SAFE_ARG.match(a) for a in ctx.launcher_args):
        blockers.append(Finding("unsafe-path", "BLOCK",
                                f"{ctx.pa}: the pa path and launcher words may hold only letters, digits and _ . / + = -"))  # fmt: skip
    elif not os.access(ctx.pa, os.X_OK):
        blockers.append(Finding("pa-missing", "BLOCK", f"{ctx.pa} is not an installed program",
                                "pass --pa /path/to/venv/bin/pa"))  # fmt: skip
    elif not ctx.pa_ok(ctx.pa):
        blockers.append(Finding("pa-too-old", "BLOCK",
                                f"{ctx.pa} has no `pa services` command: jarvis.service would run `{ctx.pa} services "
                                "run` and could never start, while the old units are already stopped",
                                "install the current suite into that environment first (README, Connect other apps "
                                "--apply), or pass --pa for an environment that has it"))  # fmt: skip
    if not _SAFE_PATH.match(str(ctx.root.bin / JARVIS_BIN)):
        blockers.append(
            Finding("unsafe-path", "BLOCK", f"{ctx.root.bin}: cannot go into a menu entry's Exec line")
        )
    blockers += _coverage(ctx, inv, retire) + [
        f for f in _unused_assistant_data(ctx, inv, retire) if f.level == "BLOCK"
    ]
    jarvis = inv.unit(JARVIS_UNIT)
    assert jarvis is not None
    if inv.new_port_listening and jarvis.active not in RUNNING:
        blockers.append(Finding("port-busy", "BLOCK",
                                f"port {inv.new_port} (the one Jarvis) already answers but {JARVIS_UNIT} is not running",
                                f"find what holds it: ss -ltnp | grep {inv.new_port}"))  # fmt: skip

    for u in retire:
        steps.append(Step("disable-unit", u.name, {"enabled": u.enabled, "active": u.active}))
    for f in inv.files:
        if f.role == "old":
            steps.append(Step("move", f.path, {"kind": f.kind}))
    unit_file = ctx.root.units / JARVIS_UNIT
    wrote_unit = False
    if (
        not unit_file.exists()
        and not unit_file.is_symlink()
        and not any(b.code in ("unsafe-path",) for b in blockers)
    ):
        try:
            text = jarvis_unit.render(ctx.pa, marker=UNIT_MARKER, suite=ctx.suite)
            steps.append(Step("write", str(unit_file), {"content": text, "mode": 0o644}))
            wrote_unit = True
        except jarvis_unit.UnitError as e:
            blockers.append(Finding("unsafe-path", "BLOCK", str(e)))
    for path, text, mode in ((ctx.root.bin / JARVIS_BIN, launcher_text(ctx), 0o755),
                             (ctx.root.applications / JARVIS_DESKTOP, desktop_text(ctx), 0o644)):  # fmt: skip
        cur = inventory._read(path) if path.is_file() and not path.is_symlink() else None
        if cur == text:
            continue
        if (
            cur is not None
            and path.name == JARVIS_DESKTOP
            and f"{MANAGED_KEY}=" in cur
            and MANAGED_BY not in cur
        ):
            continue  # `pa app install-desktop` owns this menu entry: it is already the one launcher
        steps.append(Step("write", str(path), {"content": text, "mode": mode}))
    if wrote_unit:
        steps.append(Step("daemon-reload", JARVIS_UNIT))
    if jarvis.enabled not in ON or (ctx.start and jarvis.active not in RUNNING):
        steps.append(Step("enable-unit", JARVIS_UNIT,
                          {"enabled": jarvis.enabled, "active": jarvis.active, "start": ctx.start}))  # fmt: skip
    conflicts = _conflicts(ctx, inv) + [
        f for f in _unused_assistant_data(ctx, inv, retire) if f.level != "BLOCK"
    ]
    return Plan(inv, conflicts, blockers, steps, kept)


@dataclass
class Check:
    name: str
    ok: bool | None  # None: cannot tell yet (not a failure)
    detail: str


def verify(ctx: Ctx, *, never_before: dict[str, list[str]] | None = None) -> list[Check]:
    """After apply (and for `status`): is exactly one Jarvis left? Units, ports, menu entries, launchers, login."""
    inv = build(ctx).inventory
    old_live = [u.name for u in inv.units if u.role == "old" and _live(u)]
    jarvis = inv.unit(JARVIS_UNIT)
    assert jarvis is not None
    old_ports = sorted({u.port for u in inv.units if u.role == "old" and u.listening and u.port is not None})
    out = [
        Check("units", not old_live, "no old unit enabled or running" if not old_live
              else "still enabled or running: " + ", ".join(old_live)),
        Check("jarvis.service", jarvis.installed and jarvis.enabled in ON,
              f"{'installed' if jarvis.installed else 'not installed'}, {jarvis.enabled}, {jarvis.active}"),
        Check("old ports", not old_ports, "no old app port answers" if not old_ports
              else "still answering: " + ", ".join(map(str, old_ports))),
        Check("jarvis port", True if inv.new_port_listening else None,
              f"port {inv.new_port} " + ("answers" if inv.new_port_listening else "does not answer yet")),
    ]  # fmt: skip
    for kind, label, want in (
        ("desktop", "menu entry", 1),
        ("bin", "launcher", 1),
        ("autostart", "login entry", 0),
    ):
        old = [f.name for f in inv.files if f.kind == kind and f.role == "old"]
        new = [f.name for f in inv.files if f.kind == kind and f.role == "jarvis"]
        ok = not old and (len(new) == want if want else len(new) <= 1)
        out.append(Check(label, ok, f"Jarvis: {', '.join(new) or 'none'}; old: {', '.join(old) or 'none'}"))
    out.append(Check("login start", jarvis.enabled in ON and not old_live,
                     f"{JARVIS_UNIT} is the one thing started at login" if jarvis.enabled in ON and not old_live
                     else "more or fewer than one Jarvis starts at login"))  # fmt: skip
    if never_before is not None:
        now = {u.name: [u.enabled, u.active] for u in inv.units if u.role == "never"}
        same = all(now.get(k) == v for k, v in never_before.items())
        out.append(Check("never-touch", same, "ydotool/Vocalinux units unchanged" if same
                         else f"changed: before {never_before}, now {now}"))  # fmt: skip
    return out


def one_jarvis(checks: list[Check]) -> bool:
    return all(c.ok is not False for c in checks)
