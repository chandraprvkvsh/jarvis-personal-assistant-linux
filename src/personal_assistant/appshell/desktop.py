"""Desktop integration files for `pa app`: the menu entry, the icon, and the opt-in login entry.

Freedesktop standards only (what GNOME, KDE and most Linux desktops read):
- menu entry  $XDG_DATA_HOME/applications/jarvis.desktop             (Desktop Entry spec 1.5)
- icon        $XDG_DATA_HOME/icons/hicolor/scalable/apps/jarvis.svg  (Icon Theme spec) and, for panels and trays
              without an SVG loader and a sharper 16 px, .../hicolor/<N>x<N>/apps/jarvis.png for N = 16 ... 512
- login start $XDG_CONFIG_HOME/autostart/jarvis-autostart.desktop    (Desktop Application Autostart spec; opt-in only)

Rules: every write stays inside the user's home (an XDG_* folder pointing elsewhere is refused before anything is
written), a symlink or a file pa app did not write is never replaced, and each written file is recorded with its
SHA-256 in a 0600 manifest in the data folder. `pa app uninstall` removes a file only when it is still exactly what was
written. Nothing here runs a cache refresh, enables a service or changes desktop settings: commands are printed instead.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import stat
from collections.abc import Callable
from importlib import resources
from pathlib import Path
from typing import Any

from personal_assistant import isolation, paths

APP_NAME = "Jarvis"
WM_CLASS = "Jarvis"  # the window class `pa app` gives the browser (--class); the menu entry's StartupWMClass matches it
ICON_NAME = "jarvis"
# the usual hicolor sizes; rendered by web/static/icons/render-icons.sh
ICON_PNG_SIZES = (16, 24, 32, 48, 64, 128, 256, 512)
DESKTOP_FILE = "jarvis.desktop"
AUTOSTART_FILE = "jarvis-autostart.desktop"
MANAGED_KEY = "X-Jarvis-Managed-By"

Out = Callable[[str], None]


class DesktopError(Exception):
    pass


# ------------------------------------------------------------------------------------------------------------ paths
def app_dir() -> Path:
    return paths.data_dir() / "app"


def manifest_path() -> Path:
    return app_dir() / "manifest.json"


def profile_dir() -> Path:
    """The window's own browser profile (its session cookie lives here, nothing else of yours)."""
    return app_dir() / "browser-profile"


def home() -> Path:
    h = os.environ.get("HOME") or str(Path.home())
    return Path(h).resolve()


def _xdg(var: str, default: str) -> Path:
    v = os.environ.get(var, "")
    return Path(v) if v and os.path.isabs(v) else home() / default  # the spec ignores a relative value


def data_home() -> Path:
    return _xdg("XDG_DATA_HOME", ".local/share")


def config_home() -> Path:
    return _xdg("XDG_CONFIG_HOME", ".config")


def desktop_path() -> Path:
    return data_home() / "applications" / DESKTOP_FILE


def icon_path() -> Path:
    return data_home() / "icons" / "hicolor" / "scalable" / "apps" / f"{ICON_NAME}.svg"


def icon_png_path(size: int) -> Path:
    return data_home() / "icons" / "hicolor" / f"{size}x{size}" / "apps" / f"{ICON_NAME}.png"


def autostart_path() -> Path:
    return config_home() / "autostart" / AUTOSTART_FILE


def check_inside_home(p: Path) -> None:
    h = home()
    try:
        Path(os.path.realpath(p)).relative_to(h)
    except ValueError:
        raise DesktopError(f"{p} is outside your home ({h}); nothing was written") from None


# ------------------------------------------------------------------------------------------------------ the files
def icon_svg() -> str:
    return resources.files("personal_assistant.appshell").joinpath("jarvis.svg").read_text(encoding="utf-8")


def icon_png(size: int) -> bytes:
    """The same mark the pages serve as favicon (web/static/icons), so there is one icon everywhere."""
    if size not in ICON_PNG_SIZES:
        raise DesktopError(f"no {size} px icon")
    return (
        resources.files("personal_assistant.web")
        .joinpath("static", "icons", f"jarvis-mark-{size}.png")
        .read_bytes()
    )


_SAFE_ARG = re.compile(r"^[A-Za-z0-9_./+=-]+$")


def exec_line(argv: list[str]) -> str:
    """The Exec value. Only plain arguments are accepted (no quoting rules to get wrong): an absolute program path and
    words made of letters, digits and _ . / + = -. A path with a space or a shell character is refused."""
    if not argv or not os.path.isabs(argv[0]):
        raise DesktopError("the program in Exec must be an absolute path")
    for a in argv:
        if not _SAFE_ARG.match(a):
            raise DesktopError(
                f"{a!r} cannot go into a .desktop Exec line (only letters, digits and _ . / + = -); "
                "install into a folder without spaces or special characters"
            )
    return " ".join(argv)


def pa_argv() -> list[str]:
    """How the desktop runs `pa`: PA_LAUNCHER (e.g. the install's `jpa` wrapper) when set, else this install's `pa`
    with its isolation variables pinned (`/usr/bin/env XDG_...=... pa`), so a menu or login start never falls back to
    the default folders and port 8780 of another install."""
    try:
        return isolation.pa_argv()
    except isolation.IsolationError as e:
        raise DesktopError(str(e)) from None


# right-click actions on the Jarvis icon: they work without a window and without a voice
_ACTIONS = (("pause", "Pause Jarvis (microphone off)"), ("resume", "Resume Jarvis"))


def render_desktop(argv: list[str], *, autostart: bool = False) -> str:
    lines = [
        "[Desktop Entry]",
        "Type=Application",
        "Version=1.5",
        f"Name={APP_NAME}",
        "GenericName=Personal assistant",
        "Comment="
        + (
            "Starts Jarvis in the background when you log in (no window)"
            if autostart
            else "Your private assistant: talk or type, see your day, start your apps"
        ),
        f"Exec={exec_line(argv)}",
        f"Icon={ICON_NAME}",
        "Terminal=false",
        "Categories=Utility;",
        "Keywords=assistant;voice;console;",
        f"StartupNotify={'false' if autostart else 'true'}",
        f"StartupWMClass={WM_CLASS}",
        f"{MANAGED_KEY}=pa app",
    ]
    if autostart:
        lines += ["NoDisplay=true", "X-GNOME-Autostart-enabled=true"]
    elif argv[-1] == "app":
        lines.append("Actions=" + "".join(f"{k};" for k, _ in _ACTIONS))
        for k, name in _ACTIONS:
            lines += ["", f"[Desktop Action {k}]", f"Name={name}", f"Exec={exec_line([*argv[:-1], k])}"]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------------ validator
_KEYS = {
    "Type", "Version", "Name", "GenericName", "NoDisplay", "Comment", "Icon", "Hidden", "OnlyShowIn", "NotShowIn",
    "DBusActivatable", "TryExec", "Exec", "Path", "Terminal", "Actions", "MimeType", "Categories", "Implements",
    "Keywords", "StartupNotify", "StartupWMClass", "URL", "PrefersNonDefaultGPU", "SingleMainWindow",
}  # fmt: skip
_BOOL = {
    "NoDisplay",
    "Hidden",
    "DBusActivatable",
    "Terminal",
    "StartupNotify",
    "PrefersNonDefaultGPU",
    "SingleMainWindow",
}
_LIST = {"OnlyShowIn", "NotShowIn", "Actions", "MimeType", "Categories", "Implements", "Keywords"}
_KEY_RE = re.compile(r"^([A-Za-z0-9-]+)(\[[^\]]+\])?$")
_FIELD = re.compile(r"%(.)")


def validate_desktop(text: str) -> list[str]:
    """The Desktop Entry spec rules these files rely on (used when desktop-file-validate is not installed)."""
    errs: list[str] = []
    group: str | None = None
    seen: dict[str, dict[str, str]] = {}
    for n, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            group = line[1:-1]
            if not seen and group != "Desktop Entry":
                errs.append(f"line {n}: the first group must be [Desktop Entry]")
            if group in seen:
                errs.append(f"line {n}: group [{group}] appears twice")
            seen.setdefault(group, {})
            continue
        if group is None:
            errs.append(f"line {n}: key before the [Desktop Entry] group")
            continue
        if "=" not in line:
            errs.append(f"line {n}: not a key=value line")
            continue
        k, v = (s.strip() for s in raw.split("=", 1))
        m = _KEY_RE.match(k)
        if not m:
            errs.append(f"line {n}: bad key {k!r}")
            continue
        if k in seen[group]:
            errs.append(f"line {n}: key {k} appears twice")
        seen[group][k] = v
        base = m.group(1)
        if group == "Desktop Entry" and base not in _KEYS and not base.startswith("X-"):
            errs.append(f"line {n}: unknown key {base}")
        if base in _BOOL and v not in ("true", "false"):
            errs.append(f"line {n}: {base} must be true or false")
        if base in _LIST and v and not v.endswith(";"):
            errs.append(f"line {n}: {base} must end with ;")
        if base == "Exec":
            for f in _FIELD.findall(v):
                if f not in "fFuUick%":
                    errs.append(f"line {n}: Exec has an unknown field code %{f}")
    entry = seen.get("Desktop Entry")
    if entry is None:
        return errs or ["no [Desktop Entry] group"]
    for req in ("Type", "Name"):
        if req not in entry:
            errs.append(f"missing required key {req}")
    if entry.get("Type") == "Application" and "Exec" not in entry and entry.get("DBusActivatable") != "true":
        errs.append("Type=Application needs Exec")
    return errs


# ------------------------------------------------------------------------------------------------------- manifest
def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _private_dir(d: Path) -> None:
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    st = os.lstat(d)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
        raise DesktopError(f"{d} is a symlink or not a folder")
    os.chmod(d, 0o700)


def load_manifest() -> dict[str, str]:
    p = manifest_path()
    try:
        fd = os.open(p, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return {}
    try:
        raw = json.loads(os.read(fd, 1 << 16))
    except ValueError:
        return {}
    finally:
        os.close(fd)
    files = raw.get("files") if isinstance(raw, dict) else None
    if not isinstance(files, dict):
        return {}
    return {k: v for k, v in files.items() if isinstance(k, str) and isinstance(v, str)}


def save_manifest(files: dict[str, str]) -> None:
    p = manifest_path()
    if not files:
        with contextlib.suppress(FileNotFoundError):
            p.unlink()
        return
    _private_dir(p.parent)
    _atomic_write(p, json.dumps({"files": files}, indent=1, sort_keys=True).encode(), 0o600)


def _atomic_write(p: Path, data: bytes, mode: int) -> None:
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    with contextlib.suppress(FileNotFoundError):
        tmp.unlink()
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), mode)
    try:
        os.fchmod(fd, mode)
        os.write(fd, data)
    finally:
        os.close(fd)
    os.replace(tmp, p)


def _current(p: Path) -> bytes | None:
    try:
        st = os.lstat(p)
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise DesktopError(f"{p} is a symlink or not a regular file; leaving it alone")
    return p.read_bytes()


def write_file(p: Path, data: bytes, mode: int = 0o644) -> str:
    """Write one file the app owns. Returns 'wrote' or 'same'. Raises DesktopError instead of replacing a foreign file."""
    check_inside_home(p)
    man = load_manifest()
    cur = _current(p)
    if cur is not None:
        if cur == data:
            man[str(p)] = _sha(data)
            save_manifest(man)
            return "same"
        if str(p) not in man:
            raise DesktopError(f"{p} exists and was not written by pa app; leaving it alone")
        if man[str(p)] != _sha(cur):
            raise DesktopError(f"{p} has changed since pa app wrote it; leaving it alone")
    p.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(p, data, mode)
    man[str(p)] = _sha(data)
    save_manifest(man)
    return "wrote"


def check_writable(p: Path, data: bytes) -> None:
    """Raise DesktopError when write_file(p, data) would refuse, without writing anything."""
    check_inside_home(p)
    cur = _current(p)
    if cur is None or cur == data:
        return
    man = load_manifest()
    if str(p) not in man:
        raise DesktopError(f"{p} exists and was not written by pa app; leaving it alone")
    if man[str(p)] != _sha(cur):
        raise DesktopError(f"{p} has changed since pa app wrote it; leaving it alone")


def remove_file(p: Path) -> tuple[bool, str]:
    """(removed, message). Only a regular file whose content still matches the manifest is removed."""
    man = load_manifest()
    key = str(p)
    try:
        cur = _current(p)
    except DesktopError as e:
        return False, str(e)
    if cur is None:
        man.pop(key, None)
        save_manifest(man)
        return True, f"none   {p} (already gone)"
    if key not in man:
        return False, f"{p} was not written by pa app; leaving it alone"
    if man[key] != _sha(cur):
        man.pop(key)
        save_manifest(man)
        return (
            False,
            f"kept   {p}: it has changed since pa app wrote it (yours now; delete it yourself if you want)",
        )
    p.unlink()
    man.pop(key)
    save_manifest(man)
    return True, f"removed {p}"


# ------------------------------------------------------------------------------------------------------ commands
def install_desktop(out: Out, err: Out) -> int:
    try:
        entry = render_desktop([*pa_argv(), "app"])
        files: list[tuple[Path, bytes]] = [
            (desktop_path(), entry.encode()),
            (icon_path(), icon_svg().encode()),
            *((icon_png_path(n), icon_png(n)) for n in ICON_PNG_SIZES),
        ]
        for p, data in files:  # every target is checked before the first write: all of it or none
            check_writable(p, data)
        done = [(write_file(p, data), p) for p, data in files]
    except (DesktopError, OSError) as e:
        err(f"error: {e}")
        return 1
    for how, p in done:
        out(f"{how:<6} {p}")
    out("Menu entry:")
    out(entry.rstrip("\n"))
    out("Not run for you (run them if Jarvis does not show in the menu, or shows no icon):")
    out(f"  gtk-update-icon-cache -f -t {data_home() / 'icons' / 'hicolor'}")
    out(f"  update-desktop-database {data_home() / 'applications'}")
    out("Login start is off. Turn it on with: pa app autostart on")
    return 0


def autostart(on: bool, out: Out, err: Out, *, svc: Any = None) -> int:
    """Login start. With jarvis.service installed it is the ONE login path: enable/disable the unit and remove the app's
    own entry (appshell/service_mode.py). Otherwise the app's own autostart entry."""
    from personal_assistant.appshell import service_mode

    svc = svc or service_mode
    p = autostart_path()
    if svc.installed():
        if p.exists() or p.is_symlink():
            ok, msg = remove_file(p)
            if not ok:
                err(f"error: {msg}")
                return 1
            out(f"removed the app's own login entry ({p}): {svc.UNIT_NAME} is the one login start")
        ok, msg = svc.set_enabled(on)
        (out if ok else err)(msg if ok else f"error: {msg}")
        return 0 if ok else 1
    try:
        check_inside_home(p)
        if on:
            body = render_desktop([*pa_argv(), "app", "--background"], autostart=True)
            how = write_file(p, body.encode())
            out(f"{how:<6} {p}:")
            out(body.rstrip("\n"))
            out("At your next login Jarvis starts in the background (no window). Open it from the menu.")
            out("Turn it off with: pa app autostart off")
            return 0
    except DesktopError as e:
        err(f"error: {e}")
        return 1
    ok, msg = remove_file(p)
    (out if ok else err)(msg if ok else f"error: {msg}")
    return 0 if ok else 1


def uninstall(purge_profile: bool, out: Out, err: Out, *, window_open: bool = False) -> int:
    rc = 0
    man = load_manifest()
    for key in sorted(man):
        p = Path(key)
        if p not in (desktop_path(), icon_path(), autostart_path()) and not key.endswith(
            (DESKTOP_FILE, AUTOSTART_FILE, f"{ICON_NAME}.svg", f"/apps/{ICON_NAME}.png")
        ):
            continue  # never a path this app does not create
        ok, msg = remove_file(p)
        out(msg)
    save_manifest({})
    prof = profile_dir()
    if purge_profile:
        if window_open:
            err("error: close the Jarvis window first (pa app --stop), then run this again")
            return 1
        try:
            st = os.lstat(prof)
        except FileNotFoundError:
            out(f"none   {prof} (no browser profile)")
        else:
            if stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode):
                shutil.rmtree(prof)
                out(f"removed {prof} (the window's browser profile and its sign-in)")
            else:
                err(f"error: {prof} is not a plain folder; leaving it alone")
                rc = 1
    elif prof.exists():
        out(f"kept   {prof} (the window's browser profile; remove it with: pa app uninstall --purge-profile)")
    out("Your data, settings and services are not touched.")
    return rc
