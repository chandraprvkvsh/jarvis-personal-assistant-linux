"""Carry out a plan, and put it back. Nothing is ever deleted.

apply:   <data>/jarvis-retired/<UTC timestamp>/ gets manifest.json (rewritten after every step, so a half-finished run
         can still be restored), restore.sh, and files/<kind>/<name> for every moved entry.
restore: reverses the finished steps in reverse order. A file this tool wrote is MOVED into undone/ (not removed); a
         moved entry goes back to its old path, unless something new sits there (then it stays in the retired folder
         and the restore reports it). restored.json marks the snapshot so a second restore does nothing.
Every path is checked by Root.check_writable and every unit by systemctl.Guarded before anything happens.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shlex
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from personal_assistant.switchover import databases
from personal_assistant.switchover.model import CONFIRM_PHRASE, JARVIS_UNIT, Refused, Root, Step
from personal_assistant.switchover.plan import ON, RUNNING, Check, Ctx, Plan, build, one_jarvis, verify
from personal_assistant.switchover.systemctl import Guarded

MANIFEST = "manifest.json"
RESTORE_SH = "restore.sh"
RESTORED = "restored.json"


@dataclass
class Result:
    changed: bool
    snapshot: Path | None = None
    lines: list[str] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    ok: bool = True


def _sha(p: Path) -> str:
    if p.is_symlink():
        return "link:" + os.readlink(p)
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _exists(p: Path) -> bool:
    return p.exists() or p.is_symlink()


def move(src: Path, dst: Path) -> None:
    """Rename; across filesystems copy, compare, then drop the source. Never replaces an existing destination."""
    if _exists(dst):
        raise Refused(f"{dst} already exists; {src} was left where it is")
    if src.is_dir() and not src.is_symlink():
        raise Refused(f"{src} is a folder; pa switchover moves single entries only")
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.rename(src, dst)
        return
    except OSError as e:
        if e.errno != errno.EXDEV:
            raise
    if src.is_symlink():
        os.symlink(os.readlink(src), dst)
    else:
        shutil.copy2(src, dst)
        if _sha(src) != _sha(dst):
            raise Refused(f"copy of {src} to {dst} does not match; the original was kept")
    os.unlink(src)


def _mkdirs(p: Path, created: list[str]) -> None:
    missing = []
    d = p
    while not d.exists():
        missing.append(d)
        d = d.parent
    for m in reversed(missing):
        m.mkdir()
        created.append(str(m))


def _save(snap: Path, manifest: dict[str, Any]) -> None:
    _write_durable(snap / MANIFEST, json.dumps(manifest, indent=2, sort_keys=True) + "\n", 0o600)


def _write_durable(path: Path, text: str, mode: int) -> None:
    """Whole file or the previous one, also after a power cut: these files are the way back."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        os.fchmod(fh.fileno(), mode)
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _snapshot_dir(ctx: Ctx) -> Path:
    stamp = ctx.now().strftime("%Y%m%dT%H%M%SZ")
    snap, n = ctx.root.retired / stamp, 1
    while snap.exists():
        n += 1
        snap = ctx.root.retired / f"{stamp}-{n}"
    return snap


def _retired_path(root: Root, snap: Path, step: Step) -> Path:
    return root.check_writable(snap / "files" / str(step.detail["kind"]) / Path(step.target).name)


def _backup_path(root: Root, snap: Path, target: Path) -> Path:
    return root.check_writable(snap / "replaced" / target.parent.name / target.name)


def _undone_path(root: Root, snap: Path, target: Path) -> Path:
    return root.check_writable(snap / "undone" / target.parent.name / target.name)


def restore_script(root: Root, snap: Path, steps: list[dict[str, Any]], created_dirs: list[str]) -> str:
    q = shlex.quote
    out = [
        "#!/bin/sh",
        f"# Written by `pa switchover apply` ({snap.name}). Puts back what that run changed. Deletes nothing:",
        "# files Jarvis's switch-over wrote are moved into undone/ next to this script.",
        "set -u",
        'SYSTEMCTL="${SYSTEMCTL:-systemctl}"',
        f"HERE={q(str(snap))}",
        'if [ -e "$HERE/restored.json" ]; then echo "already restored: nothing to do"; exit 0; fi',
        "FAIL=0",
        'back() { if [ -e "$1" ] || [ -L "$1" ]; then if [ -e "$2" ] || [ -L "$2" ]; then '
        'echo "restore: $2 exists; $1 stays in the retired folder" >&2; FAIL=1; else mv -- "$1" "$2" || FAIL=1; fi; fi; }',
        'away() { if [ -e "$1" ] || [ -L "$1" ]; then mkdir -p -- "$(dirname -- "$2")" && mv -- "$1" "$2" || FAIL=1; fi; }',
        'sc() { "$SYSTEMCTL" --user "$@" || FAIL=1; }',
    ]
    reload = False
    steps = [s for s in steps if s.get("done")]  # "started" or True: only what this run really reached
    for s in reversed(steps):
        kind, target, d = s["kind"], s["target"], s["detail"]
        if kind == "enable-unit":
            if d["enabled"] not in ON and d["active"] not in RUNNING:
                out.append(f"sc disable --now {q(target)}")
            elif d["enabled"] not in ON:
                out.append(f"sc disable {q(target)}")
            elif d["active"] not in RUNNING and d.get("start"):
                out.append(f"sc stop {q(target)}")
        elif kind == "write":
            t = Path(target)
            away = f"away {q(target)} {q(str(_undone_path(root, snap, t)))}"
            backup = q(str(_backup_path(root, snap, t)))
            if d.get("replaced"):  # an older file stood here: undo only once it is safely in the snapshot
                out.append(
                    f"if [ -e {backup} ] || [ -L {backup} ]; then {away}; back {backup} {q(target)}; fi"
                )
            else:
                out.append(away)
            reload = reload or t.name == JARVIS_UNIT
        elif kind == "move":
            out.append(f"back {q(d['to'])} {q(target)}")
    if reload:
        out.append("sc daemon-reload")
    for s in reversed(steps):
        if s["kind"] == "disable-unit":
            d = s["detail"]
            if d["enabled"] in ON:
                out.append(f"sc enable {q(s['target'])}")
            if d["active"] in RUNNING:
                out.append(f"sc start {q(s['target'])}")
    for c in reversed(created_dirs):
        out.append(f"rmdir -- {q(c)} 2>/dev/null || true")
    out += [
        'if [ "$FAIL" = 0 ]; then printf \'{"by": "restore.sh"}\\n\' > "$HERE/restored.json"; echo "restored"; '
        'else echo "restore finished with problems (see above); nothing was deleted" >&2; exit 1; fi',
        "",
    ]
    return "\n".join(out)


def apply(ctx: Ctx, *, confirmed: str, plan: Plan | None = None) -> Result:
    """Run the plan. `confirmed` must be the typed phrase. Raises Refused before the first change on any blocker."""
    if confirmed.strip() != CONFIRM_PHRASE:
        raise Refused(f'not confirmed (type exactly: "{CONFIRM_PHRASE}")')
    plan = plan or build(ctx)
    if plan.blockers:
        raise Refused("blocked: " + "; ".join(f"[{b.code}] {b.text}" for b in plan.blockers))
    if not plan.steps:
        checks = verify(ctx)
        return Result(
            False, lines=["nothing to do: already switched over"], checks=checks, ok=one_jarvis(checks)
        )
    root, sc = ctx.root, Guarded(ctx.systemctl)
    # validate every step before the first change
    for s in plan.steps:
        if s.kind in ("disable-unit", "enable-unit"):
            sc.check(s.target)
            if s.kind == "disable-unit" and (s.target == JARVIS_UNIT or s.target in ctx.keep):
                raise Refused(f"{s.target}: not an old unit to retire")
            if s.kind == "enable-unit" and s.target != JARVIS_UNIT:
                raise Refused(f"{s.target}: only {JARVIS_UNIT} is ever enabled")
        elif s.kind == "move":
            root.check_retirable(Path(s.target))
        elif s.kind == "write":
            root.check_installable(Path(s.target))
        elif s.kind != "daemon-reload":
            raise Refused(f"{s.kind}: unknown step")

    never = {u.name: [u.enabled, u.active] for u in plan.inventory.units if u.role == "never"}
    created: list[str] = []
    root.retired.mkdir(parents=True, exist_ok=True)  # stays after a restore: it holds the record
    snap = _snapshot_dir(ctx)
    snap.mkdir(mode=0o700)
    steps: list[dict[str, Any]] = []
    for s in plan.steps:
        d = {k: v for k, v in s.detail.items() if k != "content"}
        if s.kind == "move":
            d["to"] = str(_retired_path(root, snap, s))
            d["sha256"] = _sha(Path(s.target))
        if s.kind == "write":
            d["sha256"] = hashlib.sha256(str(s.detail["content"]).encode()).hexdigest()
            d["replaced"] = _exists(Path(s.target))
        steps.append({"kind": s.kind, "target": s.target, "detail": d, "done": False})
    manifest: dict[str, Any] = {
        "version": 1, "id": snap.name, "created_utc": ctx.now().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "root": {"home": str(root.home), "config": str(root.config), "data": str(root.data)},
        "never_touch_before": never, "created_dirs": created, "steps": steps, "finished": False,
    }  # fmt: skip
    for s in plan.steps:  # folders the writes need: known up front so restore.sh can remove the empty ones
        if s.kind == "write":
            _mkdirs(Path(s.target).parent, created)
    script = snap / RESTORE_SH

    def save() -> None:
        _save(snap, manifest)
        _write_durable(script, restore_script(root, snap, steps, created), 0o700)

    save()

    res = Result(True, snapshot=snap)
    try:
        for s, rec in zip(plan.steps, steps, strict=True):
            t = Path(s.target)
            if (
                s.kind != "disable-unit" and "databases" not in manifest
            ):  # the old apps are stopped, Jarvis is not up
                saved = manifest["databases"] = databases.copy_all(root, snap)
                was = {
                    x["target"]
                    for x in steps
                    if x["kind"] == "disable-unit" and x["detail"]["active"] in RUNNING
                }
                old = snap / databases.SCRIPT
                _write_durable(old, databases.script(root, snap, saved, was), 0o700)
                res.lines.append(f"copied {len(saved)} databases to {snap / 'databases'}")
            rec["done"] = "started"
            save()
            if s.kind == "disable-unit":
                sc.disable_now(s.target)
                res.lines.append(f"disabled and stopped {s.target}")
            elif s.kind == "move":
                move(t, Path(rec["detail"]["to"]))
                res.lines.append(f"moved {s.target} -> {rec['detail']['to']}")
            elif s.kind == "write":
                if _exists(t):
                    move(t, _backup_path(root, snap, t))
                fd = os.open(t, os.O_WRONLY | os.O_CREAT | os.O_EXCL, int(str(s.detail["mode"])))
                with os.fdopen(fd, "w") as f:
                    f.write(str(s.detail["content"]))
                os.chmod(t, int(str(s.detail["mode"])))
                res.lines.append(f"wrote {s.target}")
            elif s.kind == "daemon-reload":
                sc.daemon_reload()
            elif s.kind == "enable-unit":
                sc.enable(s.target, now=bool(s.detail.get("start")))
                res.lines.append(f"enabled {s.target}" + (" and started it" if s.detail.get("start") else ""))
            rec["done"] = True
            save()
    except (Refused, OSError) as e:
        res.ok = False
        res.lines.append(f"STOPPED: {e}")
        res.lines.append(
            f"undo what was done so far: pa switchover restore {snap.name} --apply  (or sh {script})"
        )
        return res
    manifest["finished"] = True
    save()
    res.checks = verify(ctx, never_before=never)
    res.ok = one_jarvis(res.checks)
    return res


# ---------------------------------------------------------------------------------------------------------- restore
def snapshots(root: Root) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not root.retired.is_dir():
        return out
    for d in sorted(root.retired.iterdir()):
        try:
            m = json.loads((d / MANIFEST).read_text())
        except (OSError, ValueError):
            continue
        if isinstance(m, dict) and isinstance(m.get("steps"), list):
            out.append({"id": d.name, "path": str(d), "restored": (d / RESTORED).exists(),
                        "finished": bool(m.get("finished")), "steps": len(m["steps"]), "manifest": m})  # fmt: skip
    return out


def pick(root: Root, snap_id: str | None) -> dict[str, Any]:
    snaps = snapshots(root)
    if snap_id is not None:
        for s in snaps:
            if s["id"] == snap_id:
                return s
        raise Refused(f"{snap_id}: no such snapshot in {root.retired}")
    live = [s for s in snaps if not s["restored"]]
    if not live:
        raise Refused(f"nothing to restore in {root.retired}")
    return live[-1]


def restore(ctx: Ctx, snap_id: str | None = None, *, dry_run: bool = True) -> Result:
    root = ctx.root
    s = pick(root, snap_id)
    snap = Path(s["path"])
    if s["restored"]:
        return Result(False, snapshot=snap, lines=[f"{s['id']} is already restored: nothing to do"])
    m = s["manifest"]
    if m.get("root", {}).get("home") != str(root.home):
        raise Refused(f"{s['id']} was made for {m.get('root', {}).get('home')}, not {root.home}")
    sc = Guarded(ctx.systemctl)
    done = [x for x in m["steps"] if x.get("done")]
    # validate first: a manifest is a file anyone with the account can edit
    for x in done:
        if x["kind"] in ("disable-unit", "enable-unit"):
            sc.check(str(x["target"]))
        elif x["kind"] == "write":
            root.check_installable(Path(x["target"]))
        elif x["kind"] == "move":
            root.check_retirable(Path(x["target"]))
            to = root.check_writable(Path(x["detail"]["to"]))
            if snap not in to.parents:
                raise Refused(f"{to}: not inside this snapshot")
        elif x["kind"] != "daemon-reload":
            raise Refused(f"{x['kind']}: unknown step")
    res = Result(not dry_run, snapshot=snap)
    say = res.lines.append
    word = "would " if dry_run else ""
    reload = False
    for x in reversed(done):
        kind, target, d = x["kind"], str(x["target"]), x["detail"]
        t = Path(target)
        if kind == "enable-unit":
            was_on, was_up = d["enabled"] in ON, d["active"] in RUNNING
            if not was_on:
                say(f"{word}disable {target}" + ("" if was_up else " and stop it"))
                if not dry_run:
                    sc.disable(target) if was_up else sc.disable_now(target)
            elif not was_up and d.get("start"):
                say(f"{word}stop {target}")
                if not dry_run:
                    sc.stop(target)
        elif kind == "write":
            reload = reload or t.name == JARVIS_UNIT
            backup = _backup_path(root, snap, t)
            if d.get("replaced") and not _exists(backup):
                continue  # stopped before the older file was set aside: it is still in place
            if _exists(t):
                say(f"{word}move {target} -> {_undone_path(root, snap, t)}")
                if not dry_run:
                    move(t, _undone_path(root, snap, t))
            if _exists(backup):
                say(f"{word}put back {target}")
                if not dry_run:
                    move(backup, t)
        elif kind == "move":
            src = Path(d["to"])
            if not _exists(src):
                continue
            if _exists(t):
                res.ok = False
                say(f"PROBLEM: {target} exists now; the old one stays at {src}")
                continue
            say(f"{word}put back {target}")
            if not dry_run:
                move(src, t)
    if reload:
        say(f"{word}reload systemd user units")
        if not dry_run:
            sc.daemon_reload()
    for x in reversed(done):
        if x["kind"] != "disable-unit":
            continue
        d, target = x["detail"], str(x["target"])
        if d["enabled"] in ON:
            say(f"{word}enable {target}")
            if not dry_run:
                sc.enable(target)
        if d["active"] in RUNNING:
            say(f"{word}start {target}")
            if not dry_run:
                sc.start(target)
    if not dry_run:
        for c in reversed([str(c) for c in m.get("created_dirs", [])]):
            p = Path(c)
            anchors = (root.units, root.applications, root.autostart, root.bin)
            inside = root.home in p.parents and any(
                a == p or a in p.parents or p in a.parents for a in anchors
            )
            if inside and p.is_dir() and not p.is_symlink():
                try:
                    os.rmdir(p)  # only ever an EMPTY folder this tool created
                except OSError:
                    pass
        if res.ok:
            newer = databases.upgraded(m.get("databases") or [], root)
            if newer:
                res.lines += newer
                say(
                    f"to put the data back as it was at the switch-over (newer files are kept): sh {snap / databases.SCRIPT}"
                )
            (snap / RESTORED).write_text(json.dumps({"by": "pa switchover restore"}) + "\n")
            say("restored")
    return res
