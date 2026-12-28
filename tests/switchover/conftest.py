# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Switch-over tests: a temp home shaped like the user's machine, and a fake systemctl (never the real one).

The fake keeps its state in a JSON file OUTSIDE the temp home, creates and removes the `<target>.wants/` symlinks the
way systemd does, and logs every call. The same code runs in-process (FakeSystemctl) and as a program (for restore.sh
and the CLI), so both paths are checked against one behaviour.
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import stat
import sys
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from personal_assistant.services import catalogue
from personal_assistant.switchover.model import Root
from personal_assistant.switchover.plan import Ctx

FAKE_SRC = r"""
import json, os, sys

def fake_systemctl(state_file, units_dir, args):
    st = json.load(open(state_file))
    st["calls"].append(list(args))
    def save():
        json.dump(st, open(state_file, "w"))
    def known(u):
        return u in st["system"] or os.path.exists(os.path.join(units_dir, u))
    def wants(u):
        try:
            text = open(os.path.join(units_dir, u)).read()
        except OSError:
            return None
        for ln in text.splitlines():
            if ln.startswith("WantedBy="):
                return os.path.join(units_dir, ln.split("=", 1)[1].strip() + ".wants", u)
        return None
    args = [a for a in args if a != "--user"]
    verb, rest = args[0], args[1:]
    if verb in st.get("fail", []):
        save()
        return 1, "boom: %s failed" % verb
    now = "--now" in rest
    units = [a for a in rest if not a.startswith("-")]
    rc, out = 0, ""
    if verb == "daemon-reload":
        pass
    elif verb == "is-enabled":
        u = units[0]
        if not known(u):
            rc, out = 4, "not-found"
        else:
            out = "enabled" if st["enabled"].get(u) else "disabled"
            rc = 0 if out == "enabled" else 1
    elif verb == "is-active":
        u = units[0]
        out = "active" if st["active"].get(u) else "inactive"
        rc = 0 if out == "active" else 3
    elif verb in ("enable", "disable", "start", "stop"):
        for u in units:
            if not known(u):
                save()
                return 5, "Unit %s not found." % u
            if verb in ("enable", "disable"):
                st["enabled"][u] = verb == "enable"
                link = wants(u)
                if link and verb == "enable" and not os.path.lexists(link):
                    os.makedirs(os.path.dirname(link), exist_ok=True)
                    os.symlink(os.path.join(units_dir, u), link)
                if link and verb == "disable" and os.path.islink(link):
                    os.unlink(link)
            if verb == "start" or (verb == "enable" and now):
                st["active"][u] = True
            if verb == "stop" or (verb == "disable" and now):
                st["active"][u] = False
    else:
        rc, out = 1, "unknown verb"
    save()
    return rc, out
"""
_ns: dict[str, Any] = {}
exec(FAKE_SRC, _ns)  # noqa: S102
fake_systemctl = _ns["fake_systemctl"]

OLD_PORTS = {
    "personal-assistant.service": 8780, "jarvis-console.service": 28780, "momentum.service": 8765,
    "vitalis.service": 8766, "business-hub.service": 8767, "focus-shield-web.service": 8768,
}  # fmt: skip
JARVIS_PORT = 28610


class FakeSystemctl:
    def __init__(self, state_file: Path, units_dir: Path) -> None:
        self.state_file, self.units_dir = state_file, units_dir

    def query(self, verb, unit):
        return fake_systemctl(str(self.state_file), str(self.units_dir), [verb, unit])[1] or "unknown"

    def change(self, args):
        return fake_systemctl(str(self.state_file), str(self.units_dir), list(args))

    # ---- test helpers
    def state(self):
        return json.loads(self.state_file.read_text())

    def set(self, **kw):
        st = self.state()
        st.update(kw)
        self.state_file.write_text(json.dumps(st))

    def units_state(self):
        st = self.state()
        return {
            "enabled": {k: v for k, v in st["enabled"].items() if v},
            "active": {k: v for k, v in st["active"].items() if v},
        }

    def changes(self):
        calls = [[a for a in c if a != "--user"] for c in self.state()["calls"]]
        return [c for c in calls if c and c[0] not in ("is-enabled", "is-active")]

    def clear_calls(self):
        self.set(calls=[])

    def probe(self, port: int) -> bool:
        st = self.state()
        if port in st.get("orphan_ports", []):
            return True
        if port == JARVIS_PORT:
            return bool(st["active"].get("jarvis.service"))
        return any(p == port and st["active"].get(u) for u, p in OLD_PORTS.items())

    def script(self) -> Path:
        p = self.state_file.parent / "systemctl"
        p.write_text(
            f"#!{sys.executable}\n{FAKE_SRC}\n"
            f"rc, out = fake_systemctl({str(self.state_file)!r}, {str(self.units_dir)!r}, sys.argv[1:])\n"
            "print(out) if out else None\nsys.exit(rc)\n"
        )
        p.chmod(0o755)
        return p


def _w(p: Path, text: str, mode: int = 0o644) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    p.chmod(mode)
    return p


def _unit(desc: str, exec_start: str, wanted: str = "default.target", extra: str = "") -> str:
    return f"[Unit]\nDescription={desc}\n\n[Service]\n{extra}ExecStart={exec_start}\n\n[Install]\nWantedBy={wanted}\n"


def tree(home: Path) -> dict[str, tuple[Any, ...]]:
    """Every entry under home except the retired folder: kind, mode and bytes (or link target)."""
    out: dict[str, tuple[Any, ...]] = {}
    for d, dirs, files in os.walk(home):
        if Path(d) == home / ".local" / "share":
            dirs[:] = [x for x in dirs if x != "jarvis-retired"]
        for n in dirs + files:
            p = Path(d) / n
            rel = str(p.relative_to(home))
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode):
                out[rel] = ("l", os.readlink(p))
            elif stat.S_ISDIR(st.st_mode):
                out[rel] = ("d", stat.S_IMODE(st.st_mode))
            else:
                out[rel] = ("f", stat.S_IMODE(st.st_mode), p.read_bytes())
    return out


def contents(root_dir: Path) -> list[str]:
    """Sorted content hashes of every regular file and symlink target under root_dir (the retired folder included)."""
    out = []
    for d, _dirs, files in os.walk(root_dir):
        if d.endswith(".wants"):
            continue  # systemd's own enablement links (`systemctl disable` removes them, `enable` recreates them)
        for n in files:
            p = Path(d) / n
            out.append(
                "l:" + os.readlink(p) if p.is_symlink() else hashlib.sha256(p.read_bytes()).hexdigest()
            )
    return sorted(out)


def with_add_ons(cat: catalogue.Catalogue) -> catalogue.Catalogue:
    """The catalogue as a user who has the add-on apps sets it: they start at login."""
    on = {
        n: replace(s, start_at_login=True)
        for n, s in cat.services.items()
        if n in ("work", "business-hub", "daybook")
    }
    return replace(cat, services={**cat.services, **on})


class Box:
    def __init__(self, tmp: Path) -> None:
        self.home = tmp / "home"
        self.root = Root.from_home(self.home)
        self.venv = tmp / "venv" / "bin"
        r = self.root
        for prog in ("pa", "momentum", "vitalis", "work", "daybook"):
            _w(self.venv / prog, "#!/bin/sh\nexit 0\n", 0o755)
        old = "/old/.venv/bin"
        u = r.units
        _w(
            u / "personal-assistant.service",
            _unit(
                "Personal assistant (127.0.0.1:8780)",
                f"{old}/pa serve",
                extra="Environment=PRIVATE_SETTING=canary-value-7731\n",
            ),
        )
        _w(
            u / "personal-assistant-voice.service",
            _unit("old voice", f"{old}/pa voice", "graphical-session.target"),
        )
        _w(u / "jarvis-console.service", _unit("Jarvis Console", "/fc/venv/bin/pa serve"))
        _w(
            u / "jarvis-console.service.d" / "jarvis-isolation.conf",
            "[Service]\nEnvironmentFile=%h/.config/jarvis-console/jarvis.env\n",
        )
        _w(r.config / "jarvis-console" / "jarvis.env", "PA_PORT=28780\nOTHER_SETTING=also-private\n", 0o600)
        _w(
            u / "jarvis-console-voice.service",
            _unit("FC voice", "/fc/venv/bin/pa voice", "graphical-session.target"),
        )
        _w(u / "momentum.service", _unit("momentum", f"{old}/momentum serve --port 8765"), 0o600)
        _w(u / "vitalis.service", _unit("vitalis", f"{old}/vitalis serve --port 8766"), 0o600)
        _w(u / "business-hub.service", _unit("hub", "%h/fh/.venv/bin/business-hub serve --port 8767"))
        _w(
            u / "focus-shield.service",
            _unit("focus-shield notification daemon", "%h/fg/.venv/bin/focus-shield daemon"),
        )
        _w(
            u / "focus-shield-web.service",
            _unit("focus web", "%h/fg/.venv/bin/focus-shield serve --port 8768"),
        )
        _w(u / "aw-server.service", _unit("ActivityWatch", "/opt/aw/aw-server --port 5600"))
        _w(u / "homepage.service", _unit("Homepage", "/usr/bin/docker compose up -d"))
        _w(
            u / "project-wellbeing.service",
            _unit("Project Wellbeing", "/usr/bin/node /pw/serve-native.mjs"),
            0o600,
        )
        apps = r.applications
        _w(
            apps / "jarvis-console.desktop",
            "[Desktop Entry]\nType=Application\nName=Jarvis Console\nExec=/fc/bin/jpa console window\n",
        )
        _w(
            apps / "jarvis-voice.desktop",
            "[Desktop Entry]\nType=Application\nName=Jarvis Voice\nExec=/home/x/.local/bin/jarvis-voice\n",
            0o600,
        )
        _w(
            apps / "vocalinux.desktop",
            "[Desktop Entry]\nType=Application\nName=Vocalinux\nExec=/home/x/.local/bin/vocalinux\n",
        )
        _w(apps / "kitty.desktop", "[Desktop Entry]\nType=Application\nName=kitty\nExec=kitty\n")
        _w(apps / "mimeapps.list", "")
        _w(r.bin / "jarvis-voice", "#!/usr/bin/env bash\nexec jarvis --listen\n", 0o711)
        os.symlink("/fc/bin/jpa", r.bin / "jpa")
        _w(r.bin / "vocalinux", "#!/bin/sh\nexec vocalinux-real\n", 0o775)
        _w(r.bin / "uv", "\x7fELF-not-really\n", 0o755)
        _w(
            r.autostart / "vocalinux.desktop",
            "[Desktop Entry]\nType=Application\nName=Vocalinux\nExec=vocalinux --start-minimized\n",
        )
        _w(r.autostart / "firefox.desktop", "[Desktop Entry]\nHidden=true\n")
        _w(
            r.autostart / "jarvis-console.desktop",
            "[Desktop Entry]\nType=Application\nName=Jarvis Console\nExec=/fc/bin/jpa app --background\n",
        )
        for d, f in (("momentum", "app.db"), ("vitalis", "app.db"), ("focus-shield", "app.db"), ("business-hub", "app.db"),
                     ("personal-assistant", "assistant.db")):  # fmt: skip
            _w(r.data / d / f, "", 0o600)
            with closing(sqlite3.connect(r.data / d / f)) as c, c:
                c.execute("CREATE TABLE records(x)")
                c.execute("INSERT INTO records VALUES(?)", (f"records of {d}",))
        for d, f in (("vocalinux", "settings.json"), ("daybook", "daybook.db")):
            _w(r.data / d / f, f"records of {d}\n", 0o600)
        self.state_file = tmp / "sc" / "state.json"
        self.state_file.parent.mkdir()
        on = ["personal-assistant.service", "momentum.service", "vitalis.service", "business-hub.service",
              "focus-shield.service", "focus-shield-web.service", "aw-server.service", "homepage.service",
              "project-wellbeing.service", "ydotool.service"]  # fmt: skip
        self.state_file.write_text(json.dumps({
            "enabled": {n: True for n in on}, "active": {n: True for n in on},
            "system": ["ydotool.service", "app-vocalinux@" + "autostart.service"], "calls": [], "fail": [],
        }))  # fmt: skip
        self.sc = FakeSystemctl(self.state_file, u)
        for n in on:
            if (u / n).exists():
                link = u / "default.target.wants" / n
                link.parent.mkdir(exist_ok=True)
                os.symlink(u / n, link)
        self.clock = [datetime(2026, 12, 23, 12, 0, 0, tzinfo=UTC)]

    def now(self) -> datetime:
        t = self.clock[0]
        self.clock[0] = t.replace(second=(t.second + 1) % 60, minute=t.minute + (t.second + 1) // 60)
        return t

    def ctx(self, **kw) -> Ctx:
        base: dict[str, Any] = dict(root=self.root, catalogue=with_add_ons(catalogue.load(catalogue.builtin_path())), pa=str(self.venv / "pa"),
                    systemctl=self.sc, probe=self.sc.probe, now=self.now)  # fmt: skip
        base.update(kw)
        return Ctx(**base)

    def add_jarvis_console_db(self) -> Path:
        return _w(
            self.root.data / "jarvis-console" / "data" / "personal-assistant" / "assistant.db",
            "fc records\n",
            0o600,
        )


@pytest.fixture
def box(tmp_path: Path) -> Box:
    return Box(tmp_path)
