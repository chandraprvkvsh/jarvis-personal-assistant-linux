"""Desktop state for the policy: Do Not Disturb, screen lock, meeting (mic or camera in use), headphones.

Everything goes through a swappable `Runner` so tests never touch the real desktop. Checked on the author's
machine (Ubuntu GNOME on Wayland, PipeWire, no pactl installed):
- DND: `gsettings get org.gnome.desktop.notifications show-banners` works; `false` means DND is on.
- Lock: `XDG_SESSION_ID` is not set in every process, so the session id comes from
  `loginctl show-user <uid> -p Display --value`; `loginctl show-session <id> -p LockedHint --value` then works.
  Fallback `gdbus ... org.gnome.ScreenSaver.GetActive` (reports blanking as well as locking).
- Mic: `pactl` is absent here, so streams come from `pw-dump` (a running `Stream/Input/Audio` node owned by
  another process); `pactl list source-outputs` is the fallback where it exists.
- Camera: a /proc scan for open /dev/video* descriptors of other processes (no fuser or lsof).
- Headphones: conservative. Only an explicit form factor of headphone or headset, or an available analog
  "headphones" route, counts; a Bluetooth soundbar reports a "headset" profile and counts as speakers.
"""

from __future__ import annotations

import copy
import json
import os
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from personal_assistant.announce.models import SysState

_UNSET: Any = object()
Runner = Callable[[list[str]], tuple[int, str]]
_OUR_BINARIES = {"pa", "personal-assistant", "personal-assistant-voice"}


def default_runner(argv: list[str]) -> tuple[int, str]:
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=5, check=False)  # noqa: S603
    except (OSError, subprocess.SubprocessError):
        return 127, ""
    return p.returncode, p.stdout


class SystemProbe:
    def __init__(
        self,
        runner: Runner = default_runner,
        *,
        proc_root: Path | str = "/proc",
        env: dict[str, str] | None = None,
        uid: int | None = None,
        own_pid: int | None = None,
        coexist: Any = None,
        speech_lock: Any = None,
    ) -> None:
        self.run, self.proc = runner, Path(proc_root)
        self.env = os.environ if env is None else env
        self.uid = os.getuid() if uid is None else uid
        self.own_pid = os.getpid() if own_pid is None else own_pid
        self._pw_cache: Any = _UNSET
        self.coexist, self.speech_lock = coexist, speech_lock

    def fresh(self) -> SystemProbe:
        """A copy that has asked the desktop nothing yet. For a caller that decides on the answer (a spoken approval): it
        never sees an earlier `pw-dump`, its own or another thread's."""
        p = copy.copy(self)
        p._pw_cache = _UNSET
        return p

    # ---- individual signals; each returns (value, how). None means "could not tell".
    def dnd(self) -> tuple[bool | None, str]:
        rc, out = self.run(["gsettings", "get", "org.gnome.desktop.notifications", "show-banners"])
        v = out.strip().lower()
        if rc == 0 and v in {"true", "false"}:
            return v == "false", "gsettings"
        return None, "unavailable"

    def _session_id(self) -> str | None:
        sid = self.env.get("XDG_SESSION_ID")
        if sid:
            return sid
        rc, out = self.run(["loginctl", "show-user", str(self.uid), "-p", "Display", "--value"])
        sid = out.strip()
        return sid if rc == 0 and re.fullmatch(r"[A-Za-z0-9_-]+", sid) else None

    def locked(self) -> tuple[bool | None, str]:
        sid = self._session_id()
        if sid:
            rc, out = self.run(["loginctl", "show-session", sid, "-p", "LockedHint", "--value"])
            v = out.strip().lower()
            if rc == 0 and v in {"yes", "no"}:
                return v == "yes", "loginctl"
        rc, out = self.run(
            [
                "gdbus",
                "call",
                "--session",
                "--dest",
                "org.gnome.ScreenSaver",
                "--object-path",
                "/org/gnome/ScreenSaver",
                "--method",
                "org.gnome.ScreenSaver.GetActive",
            ]  # fmt: skip
        )
        m = re.search(r"\((true|false),?\)", out.strip().lower())
        if rc == 0 and m:
            return m.group(1) == "true", "gdbus"
        return None, "unavailable"

    def _is_ours(self, pid: int) -> bool:
        """Our own pid, or a process whose argv0 (or `python -m` module) is this app. A path that merely contains
        the app name (a browser opened in the repo folder) does not count."""
        if pid == self.own_pid:
            return True
        try:
            raw = (self.proc / str(pid) / "cmdline").read_bytes()
        except OSError:
            return False
        argv = [a for a in raw.decode(errors="replace").split("\0") if a]
        if not argv:
            return False
        base = os.path.basename(argv[0])
        if base in _OUR_BINARIES:
            return True
        if base.startswith("python") and len(argv) > 1:
            if argv[1] == "-m" and len(argv) > 2:
                return argv[2].startswith("personal_assistant")
            return os.path.basename(argv[1]) in _OUR_BINARIES
        return False

    def _pw(self) -> Any:
        """pw-dump parsed once and kept: `snapshot()` clears it, other callers take a `fresh()` probe per check."""
        if self._pw_cache is _UNSET:
            rc, out = self.run(["pw-dump"])
            try:
                # a real dump always lists PipeWire's own objects: an empty one is no answer, not "nobody"
                self._pw_cache = (json.loads(out) or None) if rc == 0 else None
            except ValueError:
                self._pw_cache = None
        return self._pw_cache

    def mic_in_use(self, ignore_apps: list[str] | None = None) -> tuple[bool | None, str]:
        holders, how = self._mic_holders(ignore_apps)
        return (None if holders is None else bool(holders)), how

    def mic_holder(self, ignore_apps: list[str] | None = None) -> str | None:
        """The application name of the first other process capturing the microphone, when the desktop reports one
        (said in the voice-approval refusal). None when unknown or nobody holds it."""
        holders, _ = self._mic_holders(ignore_apps)
        return next((h for h in holders or [] if h), None)

    def _mic_holders(self, ignore_apps: list[str] | None) -> tuple[list[str] | None, str]:
        """Application names (may be "") of running capture streams that are not ours; None when unknown."""
        return self._others("Stream/Input/Audio", "source-outputs", "Source Output #", ignore_apps)

    def playing_apps(self) -> tuple[list[str] | None, str]:
        """Application names (may be "") of other processes playing any sound now; None when unknown. Unlike
        `other_speech` this is every app, not only the known speech tools."""
        return self._others("Stream/Output/Audio", "sink-inputs", "Sink Input #", None)

    def _others(
        self, media_class: str, pactl_list: str, pactl_block: str, ignore_apps: list[str] | None
    ) -> tuple[list[str] | None, str]:
        ignore = {a.lower() for a in ignore_apps or []}
        nodes = self._pw()
        if isinstance(nodes, list):
            # an ALSA client (our own voice daemon) has its process id on the Client object, not on the stream
            clients = {
                o.get("id"): (o.get("info") or {}).get("props") or {}
                for o in nodes
                if o.get("type") == "PipeWire:Interface:Client"
            }
            found: list[str] = []
            for o in nodes:
                p = (o.get("info") or {}).get("props") or {}
                if o.get("type") != "PipeWire:Interface:Node" or p.get("media.class") != media_class:
                    continue
                if (o["info"].get("state") or "") != "running":
                    continue
                pid = p.get("application.process.id")
                if pid is None:
                    pid = clients.get(p.get("client.id"), {}).get("application.process.id")
                app = str(p.get("application.name") or "")
                if app.lower() in ignore or (isinstance(pid, int) and self._is_ours(pid)):
                    continue
                found.append(app)
            return found, "pw-dump"
        rc, out = self.run(["pactl", "list", pactl_list])
        if rc == 0:
            found = []
            for block in out.split(pactl_block)[1:]:
                if re.search(r"Corked:\s*yes", block):
                    continue
                m = re.search(r'application\.process\.id\s*=\s*"(\d+)"', block)
                a = re.search(r'application\.name\s*=\s*"([^"]*)"', block)
                if (a and a.group(1).lower() in ignore) or (m and self._is_ours(int(m.group(1)))):
                    continue
                found.append(a.group(1) if a else "")
            return found, "pactl"
        return None, "unavailable"

    def other_speech(self) -> tuple[bool | None, str]:
        """Another process (espeak, Jarvis, Vocalinux ...) is playing speech, or holds the speech lock.
        None (unknown) when pw-dump cannot be read: the policy then queues."""
        from personal_assistant.coexist import streams
        from personal_assistant.coexist.config import CoexistConfig

        cfg = self.coexist or CoexistConfig()
        if self.speech_lock is not None and self.speech_lock.held_by_other():
            return True, "speech.lock"
        dump = self._pw()
        if not isinstance(dump, list):
            return None, "unavailable"
        play = [s for s in streams.parse_streams(dump, self.proc) if s.direction == "playback" and s.running]
        hit = streams.matching(play, cfg.speech_patterns, self.own_pid)
        return bool(hit), "pw-dump"

    def camera_in_use(self) -> tuple[bool | None, str]:
        try:
            pids = [int(p.name) for p in self.proc.iterdir() if p.name.isdigit()]
        except OSError:
            return None, "unavailable"
        for pid in pids:
            if self._is_ours(pid):
                continue
            fd_dir = self.proc / str(pid) / "fd"
            try:
                for fd in fd_dir.iterdir():
                    try:
                        if os.readlink(fd).startswith("/dev/video"):
                            return True, "proc-scan"
                    except OSError:
                        continue
            except OSError:
                continue  # not our process or gone: cannot read, skip
        return False, "proc-scan"

    def headphones(self) -> tuple[bool | None, str]:
        objs: Any = self._pw()
        if not isinstance(objs, list):
            return None, "unavailable"
        name = None
        for o in objs:
            if o.get("type") == "PipeWire:Interface:Metadata":
                for m in o.get("metadata", []):
                    if m.get("key") == "default.audio.sink" and isinstance(m.get("value"), dict):
                        name = m["value"].get("name")
        if name is None:  # else any object without a node.name would match
            return None, "no default sink"
        node = next(
            (o for o in objs if (o.get("info") or {}).get("props", {}).get("node.name") == name), None
        )
        if node is None:
            return None, "no default sink"
        props = node["info"]["props"]
        if str(props.get("device.form-factor", "")).lower() in {
            "headphone",
            "headset",
            "hands-free",
            "handsfree",
        }:
            return True, "form-factor"
        dev = next((o for o in objs if o.get("id") == props.get("device.id")), None)
        if dev:
            for r in (dev.get("info") or {}).get("params", {}).get("Route", []):
                if (
                    r.get("direction") == "Output"
                    and r.get("available") == "yes"
                    and "headphone" in str(r.get("name", "")).lower()
                ):
                    return True, "route"
        return False, "speakers assumed"

    def snapshot(
        self, *, ignore_apps: list[str] | None = None, headphones: str = "auto", scan_camera: bool = True
    ) -> SysState:
        """Each flag is True, False or None (could not tell). Unknown is never reported as False."""
        self._pw_cache = _UNSET
        detail: dict[str, str] = {}
        dnd, detail["dnd"] = self.dnd()
        locked, detail["locked"] = self.locked()
        mic, detail["mic"] = self.mic_in_use(ignore_apps)
        cam: bool | None = False
        detail["camera"] = "skipped"
        if scan_camera:
            cam, detail["camera"] = self.camera_in_use()
        other, detail["other_speech"] = self.other_speech()
        meeting: bool | None
        if mic or cam:
            meeting = True
        elif mic is None or cam is None or not scan_camera:
            meeting = None
        else:
            meeting = False
        if headphones == "auto":
            hp, detail["headphones"] = self.headphones()
        else:
            hp, detail["headphones"] = headphones == "yes", "setting"
        self._pw_cache = _UNSET
        return SysState(
            dnd=dnd, locked=locked, meeting=meeting, headphones=bool(hp), other_speech=other, detail=detail
        )
