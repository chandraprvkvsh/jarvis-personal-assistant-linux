"""`pa app [--background] [--no-apps] [--stop]` and `pa app status|voice|autostart|install-desktop|uninstall|tray`."""

from __future__ import annotations

import argparse
import sys


def _err(msg: str) -> None:
    print(msg, file=sys.stderr)


def _run(a: argparse.Namespace) -> int:
    from personal_assistant.console import ConsoleConfigError, ConsoleError

    cmd = getattr(a, "app_cmd", None)
    try:
        if cmd is None:
            from personal_assistant.appshell.launcher import Launcher

            if a.stop:
                return Launcher().stop()
            return Launcher().open(background=a.background, apps=not a.no_apps, spoken=a.spoken)
        if cmd == "status":
            from personal_assistant.appshell.launcher import Launcher

            line = Launcher().status_line()
            print(line)
            return 0 if line.startswith("Jarvis: running") else 3
    except (ConsoleError, ConsoleConfigError) as e:
        _err(f"error: {' '.join(str(e).split())}")
        return 2
    from personal_assistant.appshell import desktop

    if cmd == "install-desktop":
        return desktop.install_desktop(print, _err)
    if cmd == "autostart":
        return desktop.autostart(a.state == "on", print, _err)
    if cmd == "uninstall":
        from personal_assistant.appshell.launcher import Launcher, read_state

        return desktop.uninstall(
            a.purge_profile, print, _err, window_open=Launcher().window_pid(read_state()) is not None
        )
    if cmd == "voice":
        return _voice(a.mode)
    if cmd == "tray":
        from personal_assistant.appshell import tray

        return tray.run()
    return 2


def _voice(mode: str | None) -> int:
    from personal_assistant.appshell import voicemode

    if mode is None:
        st = voicemode.read()
        _print_voice(st)
        return 0
    if mode == "next":
        mode = voicemode.next_mode(voicemode.cycle_from(voicemode.read()))
    try:
        st = voicemode.set_mode(mode)
    except voicemode.ModeError as e:
        _err(f"error: {e}")
        return 1
    print(st["message"])
    _print_voice(st)
    return 0


def _pause(on: bool, toggle: bool = False) -> int:
    from personal_assistant.appshell import voicemode

    if toggle:
        on = not voicemode.is_paused()
    try:
        print(voicemode.set_paused(on, progress=lambda line: print(line, flush=True))["message"])
    except voicemode.ModeError as e:
        _err(f"error: {e}")
        return 1
    return 0


def _print_voice(st: dict[str, object]) -> None:
    from personal_assistant.appshell.voicemode import LABEL

    mode = st.get("mode")
    print(f"voice: {LABEL[str(mode)] if mode in LABEL else 'not running'}")
    for n in st.get("notes") or []:  # type: ignore[attr-defined]
        print(f"  {n['text']}")
    if st.get("start_command"):
        print(f"  command: {st['start_command']}")


def register(sub: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    p = sub.add_parser(
        "app",
        help="open Jarvis in its own window (starts what is missing); --stop stops what it started",
        description="Open Jarvis as a desktop app. Starts the assistant (and the core apps) only when they are not "
        "running, then opens one app-style window. `pa app --stop` closes it and stops only what `pa app` started.",
    )
    p.add_argument(
        "--background", action="store_true", help="start what is missing, open no window (login start)"
    )
    p.add_argument(
        "--no-apps", action="store_true", help="start only the assistant, not planner/vitalis/work"
    )
    p.add_argument("--spoken", action="store_true", help="open on the last spoken answer")
    p.add_argument("--stop", action="store_true", help="close the window and stop only what pa app started")
    s = p.add_subparsers(dest="app_cmd", required=False)
    s.add_parser("status", help="one line for panels and scripts (exit 0 running, 3 not running)")
    v = s.add_parser("voice", help="show or set the voice mode: wake | ptt | muted | next (for a hotkey)")
    v.add_argument("mode", nargs="?", choices=["wake", "ptt", "muted", "next"], default=None)
    a = s.add_parser(
        "autostart", help="opt-in login start: writes or removes ~/.config/autostart/jarvis-autostart.desktop"
    )
    a.add_argument("state", choices=["on", "off"])
    s.add_parser(
        "install-desktop", help="write the Jarvis menu entry and icon under ~/.local/share (no cache refresh)"
    )
    u = s.add_parser("uninstall", help="remove only the files pa app wrote (menu entry, icon, login entry)")
    u.add_argument(
        "--purge-profile", action="store_true", help="also delete the window's own browser profile"
    )
    s.add_parser(
        "tray", help="optional tray icon (needs python3-gi and AppIndicator; off unless you run this)"
    )
    p.set_defaults(func=_run)
    # one word each, for a key the user binds to `pa pause --toggle`
    z = sub.add_parser("pause", help="pause Jarvis: release the microphone and stay silent until `pa resume`")
    z.add_argument("--toggle", action="store_true", help="pause, or resume when already paused (for one key)")
    z.set_defaults(func=lambda a: _pause(True, a.toggle))
    r = sub.add_parser("resume", help="resume Jarvis after `pa pause`")
    r.set_defaults(func=lambda a: _pause(False))
