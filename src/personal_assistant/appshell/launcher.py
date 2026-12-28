"""`pa app`: open Jarvis as its own window.

1. If the assistant answers on its usual address (PA_PORT / config.toml), use it and start nothing.
   Otherwise start it the way `pa console up assistant` does (same supervisor: port offset, protected ports, kill
   switch), then the core apps like `pa console up all` (skip with --no-apps), and wait for its health check.
2. Open an app-style window: the first of google-chrome / chromium with `--app=`, its own profile folder under the data
   folder (so it never mixes with your normal browsing) and `--class=Jarvis` (so the desktop groups it under the Jarvis
   menu entry). No Chrome or Chromium: the default browser opens a normal tab instead.
3. Sign-in: the same one-time login link `pa open` uses, handed over through a 0600 page that is deleted a few
   seconds later, so the token never appears on a command line (`ps` shows every argv to every process of this user).
   The page has one fixed name in the app's own folder: the browser remembers the window's size and position per
   start address, so the window comes back where you left it.
4. One window: a second `pa app` finds the first (its process still runs with our profile folder) and raises it
   (wmctrl, X11/XWayland only) or says where it is. If the assistant died or was restarted meanwhile, the window's
   sign-in died with it (sessions live in memory): the second `pa app` then starts what is missing and replaces the
   window with a fresh, signed-in one (the assistant's health answer carries a per-process `boot` id).
   `pa app --stop` closes our window and stops only the services this
   command started (recorded in a 0600 state file); a service that was already running is never stopped.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import shutil
import signal
import subprocess
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from personal_assistant import ports
from personal_assistant.appshell import desktop, windowmem

BROWSERS = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser")
ASSISTANT = "assistant"
HEALTH_TIMEOUT_S = 45.0
HANDOFF_WAIT_S = 3.0
WINDOW_EXIT_WAIT_S = 5.0  # how long a closed window may take to leave before its replacement opens


def state_path() -> Path:
    return desktop.app_dir() / "state.json"


HANDOFF_NAME = "open.html"


def handoff_path() -> Path:
    """The one address every window starts from. Chrome keeps an app window's size and position under the address it
    was started with, so a name that changed on every start  meant the window never came back where
    you left it. The folder is the app's own (0700), beside the browser profile."""
    return desktop.app_dir() / HANDOFF_NAME


def _write_handoff(login_url: str) -> Path:
    """A 0600 page that sends the browser to the one-time login address; the caller deletes it a few seconds later.
    The token reaches the browser through this file, never through a command line. A leftover page or a planted
    link at the fixed name is removed first, and the new file is created exclusively (never through a link)."""
    import html

    p = handoff_path()
    desktop._private_dir(p.parent)
    with contextlib.suppress(FileNotFoundError):
        p.unlink()
    target = html.escape(login_url, quote=True)
    page = (
        f'<!doctype html><meta charset="utf-8"><title>{html.escape(desktop.APP_NAME)}</title>'
        f'<meta http-equiv="refresh" content="0;url={target}">'
        f'<p>Opening {html.escape(desktop.APP_NAME)}... <a href="{target}">continue</a></p>'
    )
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, page.encode())
    finally:
        os.close(fd)
    return p


def pick_browser(which: Callable[[str], str | None] = shutil.which) -> str | None:
    return next((b for b in BROWSERS if which(b)), None)


def browser_argv(exe: str, url: str, profile: Path) -> list[str]:
    return [
        exe,
        f"--app={url}",
        f"--user-data-dir={profile}",
        f"--class={desktop.WM_CLASS}",
        "--no-first-run",
        "--no-default-browser-check",
        *windowmem.browser_args(),  # the size and position the window had when it was last open
    ]


def read_state() -> dict[str, Any] | None:
    try:
        fd = os.open(state_path(), os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return None
    try:
        raw = json.loads(os.read(fd, 1 << 16))
    except ValueError:
        return None
    finally:
        os.close(fd)
    if not isinstance(raw, dict):
        return None
    pid = raw.get("pid")
    started = raw.get("started")
    return {
        "pid": pid if isinstance(pid, int) and not isinstance(pid, bool) and pid > 1 else None,
        "started": [s for s in started if isinstance(s, str)] if isinstance(started, list) else [],
        "base": raw.get("base") if isinstance(raw.get("base"), str) else None,
        "profile": raw.get("profile") if isinstance(raw.get("profile"), str) else None,
        "boot": raw.get("boot") if isinstance(raw.get("boot"), str) else None,
        "service": raw.get("service") is True,  # jarvis.service owns the processes (appshell/service_mode.py)
    }


def write_state(st: dict[str, Any] | None) -> None:
    p = state_path()
    if st is None:
        with contextlib.suppress(FileNotFoundError):
            p.unlink()
        return
    desktop._private_dir(p.parent)
    desktop._atomic_write(p, json.dumps(st).encode(), 0o600)


def read_cmdline(pid: int) -> list[str] | None:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return None
    return [a.decode(errors="replace") for a in raw.split(b"\0") if a]


def has_arg(argv: list[str] | None, want: str) -> bool:
    """`want` is one of the program's arguments. Chrome rewrites its own command line as one string joined with spaces."""
    if not argv:
        return False
    return want in argv or (len(argv) == 1 and f" {want} " in f"{argv[0]} ")


def default_healthy(base: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base}/api/v1/health", timeout=2) as r:  # noqa: S310 - loopback only
            return bool(r.status == 200)
    except (OSError, ValueError):
        return False


def default_boot(base: str) -> str | None:
    """The running assistant's per-process id from its health answer; None when it does not say (an older one)."""
    try:
        with urllib.request.urlopen(f"{base}/api/v1/health", timeout=2) as r:  # noqa: S310 - loopback only
            data = json.loads(r.read(1 << 16))
    except (OSError, ValueError):
        return None
    boot = data.get("boot") if isinstance(data, dict) else None
    return boot if isinstance(boot, str) and boot else None


def default_focus() -> bool:
    """Raise the window: wmctrl by window class (X11 and XWayland). GNOME on Wayland does not let one program raise
    another's native Wayland window, so this can fail there; the caller then says where the window is."""
    exe = shutil.which("wmctrl")
    if not exe:
        return False
    try:
        r = subprocess.run(  # noqa: S603
            [exe, "-x", "-a", desktop.WM_CLASS], capture_output=True, timeout=3, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0


def voice_summary() -> str:
    from personal_assistant.appshell import voicemode

    return "voice: " + voicemode.summary_from_status_file()


def _default_sup() -> Any:
    from personal_assistant.console.cli import _sup

    return _sup()


def _login_url(base: str, landing: str = "/console") -> str:
    from personal_assistant.security.auth import create_login_token

    return f"{base}/auth?t={create_login_token()}&next={landing}"


@contextlib.contextmanager
def _lock() -> Iterator[None]:
    d = desktop.app_dir()
    desktop._private_dir(d)
    fd = os.open(d / "app.lock", os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        fcntl.flock(
            fd, fcntl.LOCK_EX
        )  # two quick clicks on the menu entry: the second waits, then finds the window
        yield
    finally:
        os.close(fd)


class Launcher:
    def __init__(
        self,
        *,
        sup_factory: Callable[[], Any] = _default_sup,
        healthy: Callable[[str], bool] = default_healthy,
        boot: Callable[[str], str | None] = default_boot,
        which: Callable[[str], str | None] = shutil.which,
        popen: Callable[..., Any] = subprocess.Popen,
        kill: Callable[[int, int], None] = os.kill,
        focus: Callable[[], bool] = default_focus,
        cmdline: Callable[[int], list[str] | None] = read_cmdline,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        out: Callable[[str], None] = print,
        login_url: Callable[..., str] = _login_url,
        handoff_wait: float = HANDOFF_WAIT_S,
        svc: Any = None,
    ) -> None:
        from personal_assistant.appshell import service_mode

        self.svc = svc or service_mode
        self._sup_factory = sup_factory
        self._sup: Any = None
        self.healthy, self.which, self.popen, self.kill = healthy, which, popen, kill
        self.boot = boot
        self.focus, self.cmdline, self.sleep, self.clock, self.out = focus, cmdline, sleep, clock, out
        self.login_url, self.handoff_wait = login_url, handoff_wait
        self.health_timeout = HEALTH_TIMEOUT_S

    @property
    def sup(self) -> Any:
        if self._sup is None:
            self._sup = self._sup_factory()
        return self._sup

    # ---------------------------------------------------------------------------------------------------- window
    def window_pid(self, st: dict[str, Any] | None) -> int | None:
        """The pid of OUR window: alive and still running with our profile folder (a reused pid never matches)."""
        if not st or not st.get("pid"):
            return None
        argv = self.cmdline(st["pid"])
        want = f"--user-data-dir={desktop.profile_dir()}"
        return st["pid"] if has_arg(argv, want) else None

    def _window_usable(self, st: dict[str, Any]) -> bool:
        """The assistant answers, and it is the same process the window signed in to (when both sides say which)."""
        base = next((b for b in (ports.assistant_url(), st.get("base")) if b and self.healthy(b)), None)
        if base is None:
            return False
        was, now = st.get("boot"), self.boot(base)
        return was is None or now is None or was == now

    def _close_window(self, pid: int) -> None:
        with contextlib.suppress(ProcessLookupError, PermissionError):
            self.kill(pid, signal.SIGTERM)
        deadline = self.clock() + WINDOW_EXIT_WAIT_S
        want = f"--user-data-dir={desktop.profile_dir()}"
        # a new window started while the old browser still holds the profile would be handed to it and lost
        while has_arg(self.cmdline(pid), want) and self.clock() < deadline:
            self.sleep(0.2)

    # ----------------------------------------------------------------------------------------------------- stack
    def _ensure_service(self, st: dict[str, Any]) -> str | None:
        """jarvis.service is installed: it is the one launch path. Use its assistant; start the unit if it is down."""
        try:
            base = self.svc.assistant_base()
        except Exception as e:  # noqa: BLE001 - a broken catalogue is said plainly, nothing else is started
            self.out(
                f"Jarvis could not read its services catalogue ({type(e).__name__}). Check: pa services doctor"
            )
            return None
        if not self.healthy(base):
            if not self.svc.start():
                self.out(f"Jarvis could not start {self.svc.UNIT_NAME}. Check: pa services status")
                return None
            deadline = self.clock() + self.health_timeout
            while not self.healthy(base):
                if self.clock() >= deadline:
                    self.out(f"{self.svc.UNIT_NAME} is starting but Jarvis did not answer at {base} yet. "
                             "Check: pa services status")  # fmt: skip
                    return None
                self.sleep(0.5)
        else:
            self.svc.ensure_apps()
        st["base"], st["service"] = base, True  # the service owns every process: `pa app --stop` stops none
        write_state(st)
        return str(base)

    def _ensure_stack(self, st: dict[str, Any], apps: bool) -> str | None:
        """Start what is missing. Returns the base URL, or None (the reason was printed)."""
        if self.svc.installed():
            return self._ensure_service(st)
        base = ports.assistant_url()
        if not self.healthy(base):
            if st.get("base") and self.healthy(st["base"]):
                base = st["base"]
            else:
                before = {s.id: s.state for s in self.sup.status(ASSISTANT)}
                res = self.sup.start(ASSISTANT)
                if not res.ok:
                    self.out(f"Jarvis could not start: {res.message}")
                    return None
                if before.get(ASSISTANT) != "running" and ASSISTANT not in st["started"]:
                    st["started"].append(ASSISTANT)
                u = urllib.parse.urlsplit(self.sup.open_url(ASSISTANT))
                base = f"{u.scheme}://{u.netloc}"
                st["base"] = base
                write_state(st)
                deadline = self.clock() + self.health_timeout
                while not self.healthy(base):
                    if self.clock() >= deadline:
                        self.out(
                            f"Jarvis was started but did not answer at {base} yet. Check: pa console status "
                            f"assistant (log: pa console status). Stop it with: pa app --stop"
                        )
                        return None
                    self.sleep(0.5)
        st["base"] = base
        if apps:
            before = {s.id: s.state for s in self.sup.status("all")}
            for r in self.sup.up("all"):
                sid = r.status.id
                if r.ok and before.get(sid) != "running" and sid not in st["started"]:
                    st["started"].append(sid)
                elif not r.ok:
                    self.out(
                        f"  {r.message}"
                    )  # an app that is not installed is said once; Jarvis still opens
        write_state(st)
        return base

    # ------------------------------------------------------------------------------------------------------ open
    def _switch_on(self, background: bool) -> None:
        """Opening Jarvis turns it on, so Freefall stops. The login start does the same, but never ends a running
        Freefall. With Freefall off this does nothing: a pause the user chose stays."""
        from personal_assistant import voice_switch
        from personal_assistant.appshell import voicemode

        if not voicemode.freefall_on():
            return
        try:
            if background:
                if not voice_switch.running("freefall"):
                    voicemode._turn_on()
            else:
                self.out(voicemode.set_paused(False)["message"])
        except (OSError, voicemode.ModeError) as e:
            self.out(str(e))

    def open(self, *, background: bool = False, apps: bool = True, spoken: bool = False) -> int:
        """`spoken`: open on the last spoken conversation ("show me"). An open window cannot be sent to another page from
        here, so ours is closed and a new one takes its place."""
        self._switch_on(background)
        with _lock():
            st = read_state() or {"pid": None, "started": [], "base": None, "profile": None, "boot": None}
            pid = self.window_pid(st)
            if pid is not None and not background and self._window_usable(st):
                if not spoken and self.focus():
                    self.out("Jarvis is already open; its window was brought to the front.")
                    return 0
                # GNOME on Wayland lets no program raise a window: a new one in its place is what the user can see
                self._close_window(pid)
                pid = None
            st["pid"] = pid
            base = self._ensure_stack(st, apps)
            if base is None:
                return 1
            if pid is not None and not background:
                # the assistant stopped or was restarted under the open window: its sign-in is gone, so the window
                # can do nothing. Close it (ours only) and open a signed-in one in its place.
                self._close_window(pid)
                st["pid"] = None
                self.out("Jarvis had stopped or was restarted; opening a fresh window.")
            if background:
                self.out(
                    f"Jarvis is running in the background at {base}. Open the window from the menu or: pa app"
                )
                return 0
            return self._launch(st, base, spoken)

    def _launch(self, st: dict[str, Any], base: str, spoken: bool = False) -> int:
        handoff = _write_handoff(self.login_url(base, "/spoken") if spoken else self.login_url(base))
        try:
            exe = pick_browser(self.which)
            profile = desktop.profile_dir()
            if exe:
                desktop._private_dir(profile)
                argv = browser_argv(exe, handoff.as_uri(), profile)
            elif self.which("xdg-open"):
                argv = ["xdg-open", handoff.as_uri()]
            else:
                self.out(f"No browser could be started. Run `pa open` to sign in, then go to {base}/console")
                return 1
            try:
                proc = self.popen(
                    argv,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
            except OSError as e:
                self.out(f"The browser could not be started ({type(e).__name__}). Run `pa open` instead.")
                return 1
            st["pid"] = (
                proc.pid if exe else None
            )  # the default browser is shared: never ours to track or close
            st["profile"] = str(profile) if exe else None
            st["boot"] = self.boot(base) if exe else None
            write_state(st)
            if self.handoff_wait:
                self.sleep(self.handoff_wait)  # the browser reads the page at once; then it is deleted
        finally:
            handoff.unlink(missing_ok=True)
        self.out(
            f"Jarvis opened in its own window ({exe})."
            if exe
            else "Jarvis opened in your default browser (install Chrome or Chromium for a separate window)."
        )
        return 0

    # ------------------------------------------------------------------------------------------------------ stop
    def stop(self) -> int:
        with _lock():
            st = read_state()
            if not st:
                self.out("nothing to stop: pa app has not started anything")
                return 0
            pid = self.window_pid(st)
            if pid is not None:
                with contextlib.suppress(ProcessLookupError, PermissionError):
                    self.kill(pid, signal.SIGTERM)
                self.out("closed the Jarvis window")
            rc = 0
            for sid in reversed(st["started"]):
                r = self.sup.stop(sid)
                self.out(r.message)
                rc = rc or (0 if r.ok else 1)
            if st.get("service"):
                self.out(f"Jarvis keeps running as {self.svc.UNIT_NAME}; stop it with: pa services down")
            elif not st["started"]:
                self.out(
                    "no services to stop: pa app did not start any (those already running were left alone)"
                )
            write_state(None)
            return rc

    # ---------------------------------------------------------------------------------------------------- status
    def status_line(self) -> str:
        """One line for panels and scripts: `Jarvis: running at URL | window open | voice: ...`."""
        st = read_state()
        base = ports.assistant_url()
        if not self.healthy(base):
            if st and st.get("base") and self.healthy(st["base"]):
                base = st["base"]
            else:
                return "Jarvis: not running (start it with: pa app)"
        win = "window open" if self.window_pid(st) is not None else "window closed"
        try:
            voice = voice_summary()
        except Exception:  # noqa: BLE001 - a status line never fails on the voice part
            voice = "voice: unknown"
        return f"Jarvis: running at {base} | {win} | {voice}"
