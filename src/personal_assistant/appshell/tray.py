"""`pa app tray`: an OPTIONAL tray icon (StatusNotifier / AppIndicator) with Open Jarvis and the three voice modes.

Off unless you run it. Stock GNOME has no tray: it shows only with the "AppIndicator and KStatusNotifierItem Support"
extension (Ubuntu ships it on). It needs the system's PyGObject and an AppIndicator typelib (Ubuntu:
`sudo apt install python3-gi gir1.2-ayatanaappindicator3-0.1`), which a venv does not see unless it was made with
--system-site-packages. Everything here works through the same code as `pa app` and `pa app voice`.
"""

from __future__ import annotations

import importlib
import subprocess
import sys
import threading
from collections.abc import Callable
from typing import Any

from personal_assistant.appshell.voicemode import LABEL

REFRESH_S = 5
HELP = (
    "The tray needs PyGObject and an AppIndicator library, which are not importable here. On Ubuntu: "
    "sudo apt install python3-gi gir1.2-ayatanaappindicator3-0.1 (and a venv made with --system-site-packages). "
    "Stock GNOME shows tray icons only with the AppIndicator extension. Without a tray, use the voice switch in the "
    "Jarvis window header, or `pa app status` in a panel or script."
)


def load(importer: Callable[[str], Any] = importlib.import_module) -> tuple[Any, Any, Any] | None:
    """(Gtk, AppIndicator, GLib) or None. Ayatana (current Ubuntu/Debian) first, then the older AppIndicator3."""
    try:
        gi = importer("gi")
        gi.require_version("Gtk", "3.0")
    except (ImportError, ValueError, AttributeError):
        return None
    for name in ("AyatanaAppIndicator3", "AppIndicator3"):
        try:
            gi.require_version(name, "0.1")
            # each one is a submodule: "gi.repository" alone has no attribute Gtk until it is imported
            gtk, indicator, glib = (importer(f"gi.repository.{m}") for m in ("Gtk", name, "GLib"))
            return gtk, indicator, glib
        except (ImportError, ValueError, AttributeError):
            continue
    return None


def _open_app(*extra: str) -> None:
    subprocess.Popen(  # noqa: S603 - our own CLI, fixed arguments
        [sys.executable, "-m", "personal_assistant.cli", "app", *extra],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def _set_mode(mode: str) -> None:
    from personal_assistant.appshell import voicemode

    try:
        voicemode.set_mode(mode)
    except voicemode.ModeError as e:
        print(f"voice: {e}")
    except Exception as e:  # noqa: BLE001 - e.g. a locked settings database: a menu click must never raise into GTK
        print(
            f"voice: the change to {LABEL.get(mode, mode)} may not have been saved ({type(e).__name__}). Try again."
        )


def _summary() -> str:
    from personal_assistant.appshell import voicemode

    return voicemode.summary_from_status_file()


def run(
    *,
    loader: Callable[[], tuple[Any, Any, Any] | None] = load,
    open_app: Callable[[], None] = _open_app,
    set_mode: Callable[[str], None] = _set_mode,
    summary: Callable[[], str] = _summary,
) -> int:
    mods = loader()
    if mods is None:
        print(HELP)
        return 3
    Gtk, AppIndicator, GLib = mods
    ind = AppIndicator.Indicator.new("jarvis", "jarvis", AppIndicator.IndicatorCategory.APPLICATION_STATUS)
    ind.set_title("Jarvis")
    menu = Gtk.Menu()

    def item(label: str, cb: Callable[[Any], None]) -> Any:
        it = Gtk.MenuItem(label=label)
        it.connect("activate", cb)
        menu.append(it)
        return it

    item("Open Jarvis", lambda _w: open_app())
    menu.append(Gtk.SeparatorMenuItem())

    changing = threading.Lock()

    def chooser(m: str) -> Callable[[Any], None]:
        def change() -> None:
            with changing:  # clicks are done in turn, so the last one wins
                set_mode(m)
            GLib.idle_add(lambda: refresh() and False)

        # a change may wait seconds for the voice service: in GTK's own thread the menu, and the panel with it, froze
        return lambda _w: threading.Thread(target=change, daemon=True).start()

    for mode in ("wake", "ptt", "muted"):
        item(LABEL[mode], chooser(mode))
    menu.append(Gtk.SeparatorMenuItem())
    item("Close tray icon", lambda _w: Gtk.main_quit())
    menu.show_all()
    ind.set_menu(menu)
    ind.set_status(AppIndicator.IndicatorStatus.ACTIVE)

    def refresh() -> bool:
        try:
            text = summary()
        except Exception:  # noqa: BLE001 - the label is informational
            text = "voice unknown"
        ind.set_label(f"Jarvis: {text}", "Jarvis: push-to-talk (listening)")
        return True  # keep the timer

    refresh()
    GLib.timeout_add_seconds(REFRESH_S, refresh)
    Gtk.main()
    return 0
