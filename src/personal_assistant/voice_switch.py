"""One voice app at a time: Jarvis or Freefall, never both.

The same file is kept in both projects (`personal_assistant/voice_switch.py`, `freefall/voice_switch.py`). Neither
project imports the other, and each works when the other is not installed. They share only one small folder,
`$XDG_RUNTIME_DIR/voice-switch`, which the system empties at every reboot:

    wanted          the app that was turned on last; no file means jarvis (the state after a reboot)
    <app>.lock      held (flock) by each process of that app while it listens or acts

Turning an app on writes its name to `wanted`. The other app watches that file, stops and lets its lock go, and only
then does the first one start. The kernel drops a lock when its process ends, however it ends, so a crash never leaves
the switch stuck. An app takes its own lock first and looks at the other's second, so two can never both go ahead.
"""

from __future__ import annotations

import os
import signal
import stat
import sys
import time
from pathlib import Path

APPS = ("jarvis", "freefall")
SUPPORTED = sys.platform.startswith("linux")


def folder() -> Path:
    if own := os.environ.get("VOICE_SWITCH_DIR", "").strip():
        path = Path(own)
    else:
        uid = os.getuid()
        run = os.environ.get("XDG_RUNTIME_DIR", "").strip() or f"/run/user/{uid}"
        path = Path(run) / "voice-switch" if os.path.isdir(run) else Path(f"/tmp/voice-switch-{uid}")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = path.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid():
        raise PermissionError(f"{path} is not a folder of this user")
    return path


def wanted() -> str:
    """The app that is turned on."""
    if not SUPPORTED:
        return APPS[0]
    try:
        name = (folder() / "wanted").read_text(encoding="ascii", errors="replace").strip()
    except FileNotFoundError:
        return APPS[0]
    return name if name in APPS else APPS[0]


def _want(app: str) -> None:
    d = folder()
    tmp = d / f".wanted.{os.getpid()}"
    tmp.write_text(app + "\n", encoding="ascii")
    os.replace(tmp, d / "wanted")


def _open(app: str) -> int:
    return os.open(folder() / f"{app}.lock", os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)


def running(app: str) -> bool:
    """True while a process of `app` holds its lock."""
    if not SUPPORTED:
        return False
    import fcntl

    fd = _open(app)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False


def _kill(app: str) -> None:
    """End the processes that hold the lock of `app` (hung, or stopped with Ctrl+Z)."""
    path = folder() / f"{app}.lock"
    inode = str(path.stat().st_ino)
    for line in Path("/proc/locks").read_text().splitlines():
        f = line.split()
        if len(f) < 6 or f[1] != "FLOCK" or f[5].rsplit(":", 1)[-1] != inode:
            continue
        pid = int(f[4])
        try:
            files = {os.path.realpath(p) for p in Path(f"/proc/{pid}/fd").iterdir()}
            if pid > 1 and pid != os.getpid() and os.path.realpath(path) in files:
                os.kill(pid, signal.SIGKILL)
        except OSError:
            continue


def turn_on(app: str, wait_s: float = 10.0, force: bool = False) -> bool:
    """Turn `app` on and the other one off. True once the other has let go. `force`: end it if it has not by then.
    On False nothing has changed: the switch is back where it was."""
    if not SUPPORTED:
        return True
    other = APPS[1 - APPS.index(app)]
    before = wanted()
    _want(app)
    for last in (False, True):
        end = time.monotonic() + (2.0 if last else wait_s)
        while running(other):
            if time.monotonic() >= end:
                break
            time.sleep(0.05)
        else:
            return True
        if last or not force:
            break
        _kill(other)
    _want(before)
    return False


class Hold:
    """This process's share of the lock of `app`: take it before the microphone opens or anything acts."""

    def __init__(self, app: str) -> None:
        self.app = app
        self.other = APPS[1 - APPS.index(app)]
        self._fd: int | None = None

    def take(self) -> bool:
        """False while the other app is turned on or still running; try again later."""
        if not SUPPORTED:
            return True
        if self._fd is None:
            import fcntl

            fd = _open(self.app)
            try:
                fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:  # somebody is looking at it just now
                os.close(fd)
                return False
            self._fd = fd
        if wanted() == self.app and not running(self.other):
            return True
        self.release()
        return False

    def release(self) -> None:
        fd, self._fd = self._fd, None
        if fd is not None:
            os.close(fd)
