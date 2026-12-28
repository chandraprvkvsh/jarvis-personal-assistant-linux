"""Bounded service log: reads a service's stdout/stderr from a pipe and writes it to `<id>.log`, never letting that file
grow past a cap. When the next chunk would pass the cap, the log becomes `<id>.log.1` (one generation, the older one is
replaced) and a new log starts. Run as its own process (stdlib only), so it outlives a CLI that started the service, and
it exits when the last writer of the pipe has gone.

    python logpump.py <log path> <cap bytes>        (the service output arrives on stdin)

The log is opened with O_NOFOLLOW and must be a regular file; mode 0600. If the disk refuses a write (or the log cannot
be opened) the pump keeps draining and drops the data: the service must never block or die because its log cannot be
written. Dropped bytes are counted, the open is retried with a bounded backoff, and when the log works again a one-line
marker says how much was lost. If rotation fails (`<id>.log.1` cannot be replaced, e.g. it is a directory) the log is
truncated in place with a marker, so the cap still holds.
"""

from __future__ import annotations

import os
import stat
import sys
import time

CHUNK = 65536
RETRY_MIN = 0.5  # seconds before the first retry of a failed open; doubles up to RETRY_MAX
RETRY_MAX = 30.0


def check_log_path(path: str) -> str | None:
    """None when `path` may be used as a log (missing, or a regular file that is not a symlink); else a one-line reason."""
    try:
        st = os.lstat(path)
    except FileNotFoundError:
        return None
    except OSError as e:
        return f"log file cannot be inspected: {e.strerror or type(e).__name__}"
    if stat.S_ISLNK(st.st_mode):
        return f"log path {path} is a symbolic link; refused (remove it to continue)"
    if not stat.S_ISREG(st.st_mode):
        return f"log path {path} is not a regular file; refused (remove it to continue)"
    return None


def open_log(path: str) -> int:
    """Open for append without following a symlink; refuse anything but a regular file; then set mode 0600."""
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise OSError("log path is not a regular file")
        os.fchmod(fd, 0o600)
    except BaseException:
        os.close(fd)
        raise
    return fd


def rotate(path: str) -> None:
    """Move the log to `<path>.1` (replacing it). os.replace never follows a symlink at either name."""
    os.replace(path, path + ".1")


def rotate_failed_marker(path: str, err: OSError) -> bytes:
    why = err.strerror or type(err).__name__
    return f"[console log] could not rotate to {os.path.basename(path)}.1 ({why}); older output dropped to keep the cap\n".encode()


def _dropped_marker(n: int) -> bytes:
    return f"[console log] {n} bytes dropped while the log could not be written\n".encode()


def pump(path: str, cap: int, src: int = 0) -> None:
    fd, size, dropped = -1, 0, 0
    delay, next_try = RETRY_MIN, 0.0

    def reopen() -> None:
        nonlocal fd, size, delay, next_try
        now = time.monotonic()
        if now < next_try:
            return
        try:
            fd = open_log(path)
            size = os.fstat(fd).st_size
            delay = RETRY_MIN
        except OSError:
            fd = -1
            next_try = now + delay
            delay = min(max(delay * 2, 0.05), RETRY_MAX)

    def roll() -> None:
        """Start a fresh log: rotate to `.1`, or (rotation refused) truncate in place so the cap holds."""
        nonlocal fd, size
        os.close(fd)
        fd = -1
        try:
            rotate(path)
            fd, size = open_log(path), 0
        except OSError as e:
            fd = open_log(path)
            os.ftruncate(fd, 0)
            size = os.write(fd, rotate_failed_marker(path, e))

    reopen()
    while True:
        try:
            data = os.read(src, CHUNK)
        except InterruptedError:
            continue
        except OSError:
            break
        if not data:
            break
        if fd < 0:
            reopen()
        if fd < 0:
            dropped += len(data)
            continue
        try:
            note = _dropped_marker(dropped) if dropped else b""
            if size + len(note) + len(data) > cap:
                roll()
            if note:
                size += os.write(fd, note)
                dropped = 0
            n = os.write(fd, data)  # a short write only loses output; never blocks the service
            size += n
            dropped += len(data) - n
        except OSError:
            dropped += len(data)
            if fd >= 0:
                try:
                    size = os.fstat(fd).st_size
                except OSError:
                    os.close(fd)
                    fd = -1
    if fd >= 0:
        os.close(fd)


if __name__ == "__main__":
    if len(sys.argv) != 3 or not sys.argv[2].isdigit() or int(sys.argv[2]) < CHUNK * 2:
        sys.exit(2)
    pump(sys.argv[1], int(sys.argv[2]))
