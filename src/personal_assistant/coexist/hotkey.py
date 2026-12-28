"""`pa hotkey --check|--print|--install`: GNOME custom keybindings for `pa ptt toggle` and `pa voice stop`.

Read-only unless `--install --yes`. Install only APPENDS to the `custom-keybindings` list: replacing the list would
delete the user's Vocalinux Alt+V entry (conflict B15 in the audit). An existing slot is left alone; `--replace` rewrites
only the assistant's own two slots, and only when they still run the same assistant command (of an older install).
Ubuntu's Super+Space switches the input source, so the recommended keys are Super+Alt+Space and Super+Alt+Escape.
"""

from __future__ import annotations

import ast
import re
import shlex
import sys
from collections.abc import Callable
from dataclasses import dataclass, field

from personal_assistant.coexist.runner import Runner, default_runner

MEDIA_KEYS = "org.gnome.settings-daemon.plugins.media-keys"
LIST_KEY = "custom-keybindings"
SLOT_SCHEMA = f"{MEDIA_KEYS}.custom-keybinding"
SLOT_BASE = "/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings"
SCAN_SCHEMAS = (
    "org.gnome.desktop.wm.keybindings",
    "org.gnome.shell.keybindings",
    MEDIA_KEYS,
    "org.gnome.mutter.keybindings",
    "org.gnome.mutter.wayland.keybindings",
    "org.freedesktop.ibus.general.hotkey",
)
PTT_BINDING = "<Super><Alt>space"
STOP_BINDING = "<Super><Alt>Escape"
# Known uses that gsettings may not show (Vocalinux listens for double-tap Right Alt itself).
KNOWN_CLAIMS = {
    "<Super>space": "Ubuntu input-source switch (also an IBus trigger)",
    "<Alt>v": "Vocalinux toggle",
    "Alt_R": "Vocalinux double-tap Right Alt (push-to-talk)",
    "<Control><Alt>space": "Freefall",
    "<Control><Alt>s": "Freefall",
}
_MODS = {"super": "super", "alt": "alt", "mod1": "alt", "control": "ctrl", "ctrl": "ctrl", "primary": "ctrl",
         "shift": "shift", "mod4": "super", "meta": "alt"}  # fmt: skip
_TOKEN = re.compile(r"<([^<>]+)>")  # a '<' never scans past the next '<' (redos-7)


def normalise(accel: str) -> str:
    """'<Super><Alt>space' and '<Alt><Super>Space' are the same key: modifiers sorted, key lower-cased."""
    mods = sorted({_MODS.get(m.lower(), m.lower()) for m in _TOKEN.findall(accel)})
    key = _TOKEN.sub("", accel).strip().lower()
    return "+".join([*mods, key])


@dataclass(frozen=True)
class Slot:
    path: str
    name: str = ""
    command: str = ""
    binding: str = ""


@dataclass(frozen=True)
class Wanted:
    slot: str  # last path component
    name: str
    command: str
    binding: str

    @property
    def path(self) -> str:
        return f"{SLOT_BASE}/{self.slot}/"


@dataclass
class State:
    available: bool
    paths: list[str] = field(default_factory=list)
    slots: list[Slot] = field(default_factory=list)
    claims: dict[str, list[str]] = field(default_factory=dict)  # normalised shortcut -> owners
    notes: list[str] = field(default_factory=list)


def _literal(value: str) -> object:
    v = value.strip()
    v = re.sub(r"^@\w+\s+", "", v)  # '@as []'
    v = re.sub(r"\buint32\s+", "", v)
    return ast.literal_eval(v)


def _strings(obj: object) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, (list, tuple)):
        return [s for o in obj for s in _strings(o)]
    return []


def read_state(run: Runner = default_runner) -> State:
    """Read-only. `available` is False when gsettings is missing or the media-keys schema is absent."""
    rc, out = run(["gsettings", "get", MEDIA_KEYS, LIST_KEY])
    if rc != 0:
        return State(False, notes=["gsettings is not available or this is not GNOME"])
    try:
        paths = [p for p in _strings(_literal(out)) if p]
    except (ValueError, SyntaxError):
        return State(False, notes=["could not parse the custom-keybindings list"])
    st = State(True, paths=paths)
    for p in paths:
        fields = {}
        for k in ("name", "command", "binding"):
            rc, o = run(["gsettings", "get", f"{SLOT_SCHEMA}:{p}", k])
            try:
                fields[k] = _strings(_literal(o))[0] if rc == 0 else ""
            except (ValueError, SyntaxError, IndexError):
                fields[k] = ""
        slot = Slot(p, **fields)
        st.slots.append(slot)
        if slot.binding:
            st.claims.setdefault(normalise(slot.binding), []).append(f"custom shortcut '{slot.name or p}'")
    for schema in SCAN_SCHEMAS:
        rc, out = run(["gsettings", "list-recursively", schema])
        if rc != 0:
            st.notes.append(f"{schema}: not readable")
            continue
        for line in out.splitlines():
            parts = line.split(" ", 2)
            if len(parts) < 3 or parts[1] == LIST_KEY:
                continue
            try:
                accels = _strings(_literal(parts[2]))
            except (ValueError, SyntaxError):
                continue
            for a in accels:
                if a and ("<" in a or a.startswith("XF86")):
                    st.claims.setdefault(normalise(a), []).append(f"{parts[0].split('.')[-1]} {parts[1]}")
    for accel, owner in KNOWN_CLAIMS.items():
        owners = st.claims.setdefault(normalise(accel), [])
        if owner not in owners and not any("Vocalinux" in o or "vocalinux" in o for o in owners):
            owners.append(owner)
    return st


def pa_command(pa_path: str | None = None) -> str:
    """The command a shortcut runs. --pa-path wins; else PA_LAUNCHER (the install's wrapper, e.g. `jpa`); else this
    install's `pa` with its folder/port variables pinned (`/usr/bin/env K=V ... pa`). the bare venv `pa`
    has none of an isolated install's environment, so push-to-talk talked to another assistant on port 8780."""
    if pa_path:
        return pa_path
    from personal_assistant import isolation

    # GNOME splits the command with shell quoting rules (g_shell_parse_argv), so a venv path with a space needs quotes.
    # IsolationError propagates: never fall back to a bare `pa` silently
    return shlex.join(isolation.pa_argv())


def wanted(pa: str, ptt: str = PTT_BINDING, stop: str = STOP_BINDING) -> list[Wanted]:
    return [
        Wanted("personal-assistant-ptt", "Assistant push-to-talk", f"{pa} ptt toggle --notify", ptt),
        Wanted("personal-assistant-stop", "Assistant stop speaking", f"{pa} voice stop", stop),
    ]


@dataclass
class Verdict:
    want: Wanted
    status: str  # free | installed | outdated | conflict | slot-taken
    detail: str = ""


def _runs_the_same(old: str, new: str) -> bool:
    """`old` is the same assistant command as `new` (`... ptt toggle`, `... voice stop`), whichever install it runs."""

    def action(cmd: str) -> list[str]:
        try:
            words = shlex.split(cmd)
        except ValueError:
            return []
        return [w for w in words if w != "--notify"][-2:]

    return len(action(old)) == 2 and action(old) == action(new)


def _other_owners(st: State, w: Wanted) -> list[str]:
    """Who else uses this key: the claims without the slot's own entry."""
    owners = list(st.claims.get(normalise(w.binding), []))
    for s in st.slots:
        mine = f"custom shortcut '{s.name or s.path}'"
        if s.path == w.path and normalise(s.binding) == normalise(w.binding) and mine in owners:
            owners.remove(mine)
    return owners


def evaluate(st: State, wants: list[Wanted]) -> list[Verdict]:
    out = []
    by_path = {s.path: s for s in st.slots}
    for w in wants:
        cur = by_path.get(w.path)
        owners = _other_owners(st, w)
        if cur is not None:
            same = (cur.binding, cur.command) == (w.binding, w.command)
            if not same and not owners and _runs_the_same(cur.command, w.command):
                out.append(
                    Verdict(w, "outdated", f"the shortcut runs {cur.command!r} on {cur.binding!r}: left untouched "
                                           "(--install --replace points it at this install)")
                )  # fmt: skip
                continue
            out.append(
                Verdict(w, "installed" if same else "slot-taken",
                        "already installed" if same else
                        f"slot exists with binding {cur.binding!r}, command {cur.command!r}: left untouched")
            )  # fmt: skip
            continue
        if owners:
            out.append(Verdict(w, "conflict", f"{w.binding} is already used by: {'; '.join(owners)}"))
        else:
            out.append(Verdict(w, "free", f"{w.binding} is not bound to anything"))
    return out


def gvariant_str(s: str) -> str:
    return "'" + s.replace("\\", "\\\\").replace("'", "\\'") + "'"


def gvariant_list(items: list[str]) -> str:
    return "[" + ", ".join(gvariant_str(i) for i in items) + "]" if items else "@as []"


def shown(argv: list[str]) -> str:
    """Shell text for an argv; GVariant values like 'x' or ['a', 'b'] are wrapped in double quotes to stay readable."""
    parts = []
    for a in argv:
        if a[:1] in {"'", "["} and not re.search(r'[\\"$`]', a):
            parts.append(f'"{a}"')
        else:
            parts.append(shlex.quote(a))
    return " ".join(parts)


def install_commands(st: State, todo: list[Wanted]) -> list[list[str]]:
    """Slot keys first, then ONE append to the existing list (every old entry kept, in order)."""
    cmds: list[list[str]] = []
    for w in todo:
        for k, v in (("name", w.name), ("command", w.command), ("binding", w.binding)):
            cmds.append(["gsettings", "set", f"{SLOT_SCHEMA}:{w.path}", k, gvariant_str(v)])
    new_list = [*st.paths, *[w.path for w in todo if w.path not in st.paths]]
    cmds.append(["gsettings", "set", MEDIA_KEYS, LIST_KEY, gvariant_list(new_list)])
    return cmds


def format_state(st: State, verdicts: list[Verdict]) -> str:
    lines = ["Existing custom shortcuts:"]
    lines += [f"  {s.binding or '(none)':<18} {s.name or s.path}  ->  {s.command}" for s in st.slots] or [
        "  (none)"
    ]
    lines.append("Recommended:")
    for v in verdicts:
        mark = {
            "free": "OK      ",
            "installed": "OK      ",
            "outdated": "OUTDATED",
            "conflict": "CONFLICT",
            "slot-taken": "SLOT USED",
        }[v.status]
        lines.append(f"  [{mark}] {v.want.binding:<20} {v.want.command}: {v.detail}")  # fmt: skip
    lines += [f"  note: {n}" for n in st.notes]
    lines.append(
        "Not to use: Super+Space (input source), Alt+V and double-tap Right Alt (Vocalinux), Ctrl+Alt+Space and Ctrl+Alt+S (Freefall)."
    )
    return "\n".join(lines)


def macos_steps(pa: str) -> str:
    return (
        "macOS: global shortcuts come from the Shortcuts app (no command-line install).\n"
        "  1. Open Shortcuts, create a shortcut 'Assistant push-to-talk' with one action: Run Shell Script.\n"
        f"     Script: {pa} ptt toggle\n"
        "  2. Shortcut details (the i button) > Add Keyboard Shortcut > press e.g. Control+Option+Space.\n"
        "  3. Repeat for 'Assistant stop' with script: "
        + f"{pa} voice stop"
        + " and e.g. Control+Option+Escape.\n"
        "  Avoid Command+Space (Spotlight) and Control+Space (input source)."
    )


def run_cli(
    *, mode: str, dry_run: bool, yes: bool, pa_path: str | None, ptt: str, stop: str,
    run: Runner = default_runner, platform: str = sys.platform, out: Callable[[str], object] = print,
    replace: bool = False,
) -> int:  # fmt: skip
    from personal_assistant import isolation

    try:
        pa = pa_command(pa_path)
    except isolation.IsolationError as e:
        out(f"error: {e}")
        return 2
    if platform == "darwin":
        out(macos_steps(pa))
        return 0
    st = read_state(run)
    if not st.available:
        out(f"cannot read GNOME shortcuts: {'; '.join(st.notes)}")
        return 3
    wants = wanted(pa, ptt, stop)
    writable = {"free", "outdated"} if replace else {"free"}
    blocked = {"conflict", "slot-taken", "outdated"} - writable
    verdicts = evaluate(st, wants)
    if mode == "print":
        todo = [v.want for v in verdicts if v.status in writable]
        out("# Exact commands --install would run (nothing is run by --print):")
        for c in install_commands(st, todo) if todo else []:
            out(shown(c))
        if not todo:
            out("# nothing to install")
        return 0
    out(format_state(st, verdicts))
    bad = any(v.status in blocked for v in verdicts)
    if mode == "check":
        return 1 if bad else 0
    # install
    nothing = "nothing to install"
    resolve = " (resolve the lines above: --replace for OUTDATED ones, or choose keys with --ptt-binding/--stop-binding)"
    todo = [v.want for v in verdicts if v.status in writable]
    if not todo:
        out(nothing + (resolve if bad else ""))
        return 1 if bad else 0
    cmds = install_commands(st, todo)
    out("Commands (the list is appended to, never replaced):")
    for c in cmds:
        out("  " + shown(c))
    if dry_run:
        out("dry run: nothing changed")
        return 1 if bad else 0
    if not yes:
        out("not applied: add --yes to run these commands")
        return 2
    fresh = read_state(run)  # re-read right before writing: another tool may have added a shortcut meanwhile
    if not fresh.available:  # writing from its empty list would drop every existing entry
        out(f"error: cannot read GNOME shortcuts any more ({'; '.join(fresh.notes)}); nothing changed")
        return 3
    now = evaluate(fresh, wants)
    if now != verdicts:
        out("The shortcuts changed meanwhile:")
        out(format_state(fresh, now))
    bad = any(v.status in blocked for v in now)
    todo = [v.want for v in now if v.status in writable]
    if not todo:
        out(nothing + (resolve if bad else ""))
        return 1 if bad else 0
    for c in install_commands(fresh, todo):
        rc, _ = run(c)
        if rc != 0:
            out(f"failed: {shown(c)}")
            return 1
    after = read_state(run)
    if not all(p in after.paths for p in [*fresh.paths, *(w.path for w in todo)]):
        restore = ["gsettings", "set", MEDIA_KEYS, LIST_KEY, gvariant_list(fresh.paths)]
        rc, _ = run(restore)
        back = read_state(run)
        if rc == 0 and back.available and back.paths == fresh.paths:
            out("error: the list did not read back as expected; the original list was restored")
        else:
            out("error: the list did not read back as expected and could NOT be restored. Run this by hand:")
            out("  " + shown(restore))
        return 1
    out(f"installed {len(todo)} shortcut(s); {len(fresh.paths)} existing kept")
    return 1 if bad else 0
