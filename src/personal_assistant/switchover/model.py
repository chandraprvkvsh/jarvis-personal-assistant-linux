"""Allow-lists, the folders the tool may write to, and the plain data types.

Everything the tool may change is named HERE and nowhere else:
- RETIRE_UNITS      the old duplicate user units it may `disable --now` (and re-enable on restore)
- RETIRE_DESKTOP    old menu entries (applications/) and login entries (autostart/) it may move away
- RETIRE_BIN        old launchers in ~/.local/bin it may move away
- JARVIS_UNIT, JARVIS_DESKTOP, JARVIS_BIN   the one unit, one menu entry and one launcher it installs
NEVER (ydotool, Vocalinux) wins over every list: a name or command that matches is refused even if listed above.
Data folders are never a target: `Root.check_writable` accepts only the four entry folders and the retired folder.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from personal_assistant import paths

JARVIS_UNIT = "jarvis.service"
JARVIS_DESKTOP = "jarvis.desktop"
JARVIS_AUTOSTART = (
    "jarvis-autostart.desktop"  # written by `pa app autostart on` (window/tray opener), never by us
)
JARVIS_BIN = "jarvis"
MANAGED_KEY = "X-Jarvis-Managed-By"
MANAGED_BY = "pa switchover"
RETIRED_DIR = "jarvis-retired"
CONFIRM_PHRASE = "switch to one jarvis"

NEVER = re.compile(r"ydotool|vocalinux", re.IGNORECASE)


class Refused(Exception):
    """The tool will not do this (not on an allow-list, outside its folders, a blocker, a wrong confirmation)."""


@dataclass(frozen=True)
class OldUnit:
    name: str
    app: str  # what it is, in the user's words
    data_dir: str | None  # folder name under the data home that this old unit works on
    replaced_by: str  # the services.toml service that takes its job over
    data_app: bool  # True: the folder holds the user's records and MUST be covered by `replaced_by`
    notifies: bool = False  # sends desktop notifications or speaks: two copies notify twice
    microphone: bool = False
    default_port: int | None = None


RETIRE_UNITS: dict[str, OldUnit] = {
    u.name: u
    for u in (
        OldUnit("personal-assistant.service", "old assistant (web app, reminders, briefings)",
                "personal-assistant", "assistant", False, notifies=True, default_port=8780),
        OldUnit("personal-assistant-voice.service", "old assistant voice daemon",
                "personal-assistant", "voice", False, notifies=True, microphone=True),
        OldUnit("jarvis-console.service", "Jarvis Console (second assistant install)",
                "jarvis-console", "assistant", False, notifies=True, default_port=8780),
        OldUnit("jarvis-console-voice.service", "Jarvis Console voice daemon",
                "jarvis-console", "voice", False, notifies=True, microphone=True),
        OldUnit("momentum.service", "Momentum (planner) web app", "momentum", "planner", True),
        OldUnit("vitalis.service", "Vitalis (health) web app", "vitalis", "vitalis", True),
        OldUnit("business-hub.service", "Business Hub web app and job worker", "business-hub", "business-hub", True),
        OldUnit("focus-shield.service", "Focus Shield notification daemon", "focus-shield", "work", True, notifies=True),
        OldUnit("focus-shield-web.service", "Focus Shield web app", "focus-shield", "work", True),
    )
}  # fmt: skip

RETIRE_DESKTOP = frozenset({
    "jarvis-console.desktop", "jarvis-console-voice.desktop", "jarvis-voice.desktop",
    "personal-assistant.desktop", "personal-assistant-voice.desktop",
})  # fmt: skip
RETIRE_BIN = frozenset({"jarvis-voice", "jpa"})

# ExecStart shapes that notify the user; an unlisted unit matching one is reported (never touched).
NOTIFIER_EXEC = re.compile(r"\b(momentum|focus-shield|work)\s+daemon\b|\bpa\s+(serve|voice)\b")
JARVIS_LIKE = re.compile(
    r"jarvis|jarvis-console|personal-assistant|momentum|vitalis|focus-shield|business-hub|wellbeing|daybook"
    r"|(^|[/\s])j?pa(\s|$)",
    re.IGNORECASE,
)


def is_never(*texts: str) -> bool:
    return any(NEVER.search(t or "") for t in texts)


@dataclass(frozen=True)
class Root:
    """Where everything lives. Tests and `--root` pass a temp home; nothing here reads the real one by itself."""

    home: Path
    config: Path
    data: Path

    @classmethod
    def from_home(cls, home: Path) -> Root:
        h = Path(os.path.abspath(home))
        return cls(h, paths.user_config_home(home=h), h / ".local" / "share")

    @classmethod
    def from_env(cls) -> Root:
        h = Path(os.path.abspath(os.environ.get("HOME") or Path.home()))

        v = os.environ.get("XDG_DATA_HOME", "").strip()
        data = Path(v) if v and os.path.isabs(v) else h / ".local" / "share"
        cfg = os.environ.get("XDG_CONFIG_HOME", "").strip()
        return cls(h, Path(cfg) if cfg and os.path.isabs(cfg) else paths.user_config_home(home=h), data)

    @property
    def units(self) -> Path:
        return self.config / "systemd" / "user"

    @property
    def applications(self) -> Path:
        return self.data / "applications"

    @property
    def autostart(self) -> Path:
        return self.config / "autostart"

    @property
    def bin(self) -> Path:
        return self.home / ".local" / "bin"

    @property
    def retired(self) -> Path:
        return self.data / RETIRED_DIR

    def entry_dirs(self) -> dict[str, Path]:
        return {"desktop": self.applications, "autostart": self.autostart, "bin": self.bin}

    def check_retirable(self, p: Path) -> Path:
        """An entry `apply` may move away (and `restore` may put back): a name on RETIRE_DESKTOP / RETIRE_BIN, in
        the folder that list is for."""
        p = self.check_writable(p)
        ok = (p.parent == self.bin and p.name in RETIRE_BIN) or (
            p.parent in (self.applications, self.autostart) and p.name in RETIRE_DESKTOP
        )
        if not ok:
            raise Refused(f"{p}: not an old entry on the allow-list")
        return p

    def check_installable(self, p: Path) -> Path:
        """One of the three files `apply` writes: jarvis.service, ~/.local/bin/jarvis, applications/jarvis.desktop."""
        p = self.check_writable(p)
        if p not in (self.units / JARVIS_UNIT, self.bin / JARVIS_BIN, self.applications / JARVIS_DESKTOP):
            raise Refused(f"{p}: not a file pa switchover installs")
        return p

    def check_writable(self, p: Path) -> Path:
        """The ONLY places a file may be moved from, moved to or written: a direct child of applications/, autostart/
        or ~/.local/bin, the file systemd/user/jarvis.service, or anything inside jarvis-retired/. No `..`, no folder
        reached through a symlink. Anything else (every data folder included) raises Refused."""
        p = Path(p)
        if not p.is_absolute() or ".." in p.parts:
            raise Refused(f"{p}: not an absolute, normal path")
        if p == self.units / JARVIS_UNIT:
            parent_ok = True
        elif p.parent in (self.applications, self.autostart, self.bin):
            parent_ok = True
        else:
            parent_ok = self.retired in p.parents
        if not parent_ok:
            raise Refused(f"{p}: outside the folders pa switchover may change")
        d = p.parent
        while d not in (self.home, self.config, self.data, d.parent):
            if d.is_symlink():
                raise Refused(f"{p}: its folder {d} is a symlink")
            d = d.parent
        if is_never(p.name):
            raise Refused(f"{p.name}: on the never-touch list")
        return p


@dataclass
class UnitInfo:
    name: str
    role: str  # old | jarvis | never | unlisted | other
    installed: bool = False
    enabled: str = "not-found"
    active: str = "inactive"
    exec_start: str = ""
    port: int | None = None
    listening: bool | None = None
    data_dir: str | None = None
    data_exists: bool = False
    dropins: list[str] = field(default_factory=list)


@dataclass
class FileInfo:
    kind: str  # desktop | autostart | bin
    name: str
    path: str
    role: str  # old | jarvis | never | unlisted | other
    exec: str = ""
    symlink: bool = False
    managed: bool = False


@dataclass
class Finding:
    code: str
    level: str  # INFO | WARN | BLOCK
    text: str
    fix: str = ""


@dataclass
class Step:
    kind: str  # disable-unit | move | write | daemon-reload | enable-unit
    target: str
    detail: dict[str, object] = field(default_factory=dict)


@dataclass
class Inventory:
    units: list[UnitInfo]
    files: list[FileInfo]
    data_dirs: dict[str, bool]
    new_port: int | None
    new_port_listening: bool | None
    systemctl_ok: bool

    def unit(self, name: str) -> UnitInfo | None:
        return next((u for u in self.units if u.name == name), None)
