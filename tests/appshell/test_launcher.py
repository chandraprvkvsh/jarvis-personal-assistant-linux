# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""A1: `pa app` starts what is missing, opens ONE app-style window with a private browser profile, signs in through a
one-time handoff page (never a token on a command line), and `pa app --stop` stops only what it started.
Fakes only: no browser, no process, no port is ever started here."""

from __future__ import annotations

import signal

import pytest

from personal_assistant.appshell import desktop, launcher
from personal_assistant.console.supervisor import Result, Status


class FakeSup:
    def __init__(self, running=(), fail=()):
        self.running = set(running)
        self.fail = set(fail)
        self.calls: list[tuple[str, str]] = []

    def status(self, sid="all"):
        ids = ["planner", "vitalis", "work", "assistant"] if sid == "all" else [sid]
        return [Status(i, "running" if i in self.running else "stopped", "") for i in ids]

    def start(self, sid, kill_switch=None):
        self.calls.append(("start", sid))
        if sid in self.fail:
            return Result(False, Status(sid, "refused", "nope"), f"{sid}: refused: nope")
        self.running.add(sid)
        return Result(True, Status(sid, "running", ""), f"{sid}: started")

    def up(self, sid, kill_switch=None):
        assert sid == "all"
        return [self.start(i) for i in ("planner", "vitalis", "work")]

    def stop(self, sid):
        self.calls.append(("stop", sid))
        self.running.discard(sid)
        return Result(True, Status(sid, "stopped", ""), f"{sid}: stopped")

    def open_url(self, sid):
        assert sid == "assistant"
        return "http://127.0.0.1:28780/"


class Proc:
    def __init__(self, pid):
        self.pid = pid


def make(home, *, sup=None, healthy=None, which=None, cmdline=None):
    sup = sup or FakeSup()
    rec: dict = {"popen": [], "kill": [], "focus": 0, "out": []}

    def popen(argv, **kw):
        rec["popen"].append(argv)
        return Proc(4242)

    def kill(pid, sig):
        rec["kill"].append((pid, sig))

    def focus():
        rec["focus"] += 1
        return True

    L = launcher.Launcher(
        sup_factory=lambda: sup,
        healthy=healthy or (lambda base: "assistant" in sup.running),
        boot=lambda base: (
            None
        ),  # no network in tests; the boot id has its own tests (test_app_window_recovery)
        which=which or (lambda name: f"/usr/bin/{name}" if name in ("google-chrome", "xdg-open") else None),
        popen=popen,
        kill=kill,
        focus=focus,
        cmdline=cmdline or (lambda pid: None),
        sleep=lambda s: None,
        out=rec["out"].append,
        handoff_wait=0,
    )
    return L, sup, rec


def test_browser_order_and_argv(home):
    which = {"chromium": "/usr/bin/chromium", "google-chrome": "/usr/bin/google-chrome"}
    assert launcher.pick_browser(which.get) == "google-chrome"
    assert launcher.pick_browser({"chromium": "/x"}.get) == "chromium"
    assert launcher.pick_browser({}.get) is None
    argv = launcher.browser_argv("google-chrome", "file:///x.html", desktop.profile_dir())
    assert argv[0] == "google-chrome" and "--app=file:///x.html" in argv
    assert f"--user-data-dir={desktop.profile_dir()}" in argv
    assert f"--class={desktop.WM_CLASS}" in argv and "--no-first-run" in argv
    assert str(desktop.profile_dir()).startswith(str(home))


def test_uses_running_assistant_and_starts_nothing(home):
    sup = FakeSup(running={"assistant"})
    L, sup, rec = make(home, sup=sup, healthy=lambda base: True)
    assert L.open(apps=False) == 0
    assert sup.calls == []
    (argv,) = rec["popen"]
    assert argv[0] == "google-chrome"
    app_arg = next(a for a in argv if a.startswith("--app="))
    assert app_arg.startswith("--app=file://")
    assert not any("t=" in a or "/auth" in a for a in argv)  # the one-time token never sits on a command line
    st = launcher.read_state()
    assert st["pid"] == 4242 and st["started"] == []


def test_handoff_page_carries_the_login_and_is_deleted(home, monkeypatch):
    seen = {}
    L, sup, rec = make(home, healthy=lambda base: True)

    real_write = launcher._write_handoff

    def spy(url):
        p = real_write(url)
        seen["path"], seen["body"] = p, p.read_text()
        return p

    monkeypatch.setattr(launcher, "_write_handoff", spy)
    assert L.open(apps=False) == 0
    assert "/auth?t=" in seen["body"] and "next=/console" in seen["body"]
    assert not seen["path"].exists()


def test_starts_assistant_and_core_apps_records_what_it_started(home):
    sup = FakeSup(running={"planner"})
    L, sup, rec = make(home, sup=sup)
    assert L.open() == 0
    assert ("start", "assistant") in sup.calls
    st = launcher.read_state()
    assert st["started"] == ["assistant", "vitalis", "work"]  # planner was already running: not ours
    assert st["base"] == "http://127.0.0.1:28780"
    assert L.stop() == 0
    stops = [c for c in sup.calls if c[0] == "stop"]
    assert stops == [("stop", "work"), ("stop", "vitalis"), ("stop", "assistant")]
    assert "planner" in sup.running
    assert rec["kill"] == []  # the window process was not confirmed alive (cmdline None): never signalled
    assert launcher.read_state() is None


def test_stop_closes_our_window_only(home):
    profile = desktop.profile_dir()
    alive = {"v": False}

    def cmdline(pid):
        return ["google-chrome", f"--user-data-dir={profile}"] if alive["v"] and pid == 4242 else None

    L, sup, rec = make(home, sup=FakeSup(running={"assistant"}), healthy=lambda b: True, cmdline=cmdline)
    L.open(apps=False)
    alive["v"] = True
    assert L.stop() == 0
    assert rec["kill"] == [(4242, signal.SIGTERM)]
    assert sup.calls == []  # it started nothing, so it stops nothing


def test_stop_never_signals_a_reused_pid(home):
    L, sup, rec = make(
        home,
        sup=FakeSup(running={"assistant"}),
        healthy=lambda b: True,
        cmdline=lambda pid: ["bash"],
    )
    L.open(apps=False)
    L.stop()
    assert rec["kill"] == []


def test_second_open_focuses_the_first(home):
    profile = desktop.profile_dir()
    L, sup, rec = make(
        home,
        sup=FakeSup(running={"assistant"}),
        healthy=lambda b: True,
        cmdline=lambda pid: ["chrome", "--app=file:///x", f"--user-data-dir={profile}"],
    )
    assert L.open(apps=False) == 0
    assert L.open(apps=False) == 0
    assert len(rec["popen"]) == 1 and rec["focus"] == 1
    assert any("already open" in line for line in rec["out"])


def test_a_window_that_cannot_be_raised_is_replaced(home):
    """GNOME on Wayland refuses to raise it: clicking the Jarvis icon did nothing the user could see."""
    alive = {4242}
    argv = ["chrome", f"--user-data-dir={desktop.profile_dir()}"]
    L, sup, rec = make(
        home,
        sup=FakeSup(running={"assistant"}),
        healthy=lambda b: True,
        cmdline=lambda pid: argv if pid in alive else None,
    )
    L.focus = lambda: False
    L.kill = lambda pid, sig: (rec["kill"].append((pid, sig)), alive.discard(pid))
    assert L.open(apps=False) == 0 and L.open(apps=False) == 0
    assert rec["kill"] == [(4242, signal.SIGTERM)] and len(rec["popen"]) == 2


@pytest.mark.parametrize("folder", ["/home/x/app/browser-profile", "/home/x/my files/browser-profile"])
def test_chrome_rewrites_its_command_line_with_spaces(folder):
    """Seen on a laptop: /proc/<pid>/cmdline of Chrome is one string joined with spaces, so the window was never
    recognised: every click opened another one and `pa app --stop` closed none."""
    want = f"--user-data-dir={folder}"
    joined = f"/opt/google/chrome/chrome --app=file:///x/open.html {want} --class=Jarvis --no-first-run"
    assert launcher.has_arg([joined], want)
    assert launcher.has_arg(["chrome", want], want) and launcher.has_arg([f"chrome {want}"], want)
    assert not launcher.has_arg([joined.replace("browser-profile", "browser-profile-2")], want)
    assert not launcher.has_arg(["bash"], want) and not launcher.has_arg(None, want)
    assert not launcher.has_arg(["grep", f"x {want}"], want)  # words inside one argument of another program


def test_stale_state_opens_a_new_window(home):
    L, sup, rec = make(home, sup=FakeSup(running={"assistant"}), healthy=lambda b: True)
    L.open(apps=False)
    L.open(apps=False)  # cmdline None: the first window is gone
    assert len(rec["popen"]) == 2 and rec["focus"] == 0


def test_falls_back_to_default_browser(home):
    L, sup, rec = make(
        home,
        sup=FakeSup(running={"assistant"}),
        healthy=lambda b: True,
        which=lambda n: "/usr/bin/xdg-open" if n == "xdg-open" else None,
    )
    assert L.open(apps=False) == 0
    (argv,) = rec["popen"]
    assert argv[0] == "xdg-open" and argv[1].startswith("file://") and len(argv) == 2
    assert launcher.read_state()["pid"] is None  # a shared browser is not ours to track or close


def test_background_opens_no_window(home):
    L, sup, rec = make(home)
    assert L.open(background=True) == 0
    assert rec["popen"] == [] and ("start", "assistant") in sup.calls
    assert launcher.read_state()["started"][0] == "assistant"


def test_start_refused_opens_nothing(home):
    L, sup, rec = make(home, sup=FakeSup(fail={"assistant"}), healthy=lambda b: False)
    assert L.open() != 0
    assert rec["popen"] == []
    assert any("refused" in line for line in rec["out"])


def test_health_timeout_is_reported(home):
    L, sup, rec = make(home, healthy=lambda b: False)
    L.health_timeout = 0
    assert L.open() != 0 and rec["popen"] == []
    assert any("did not answer" in line for line in rec["out"])
    assert launcher.read_state()["started"] == ["assistant"]  # still recorded, so --stop can stop it


def test_stop_with_nothing_started(home):
    L, sup, rec = make(home)
    assert L.stop() == 0
    assert sup.calls == [] and any("nothing" in line for line in rec["out"])


def test_status_line(home, monkeypatch):
    L, sup, rec = make(home, healthy=lambda b: False)
    line = L.status_line()
    assert "\n" not in line and line.startswith("Jarvis: not running")
    L2, _, _ = make(home, sup=FakeSup(running={"assistant"}), healthy=lambda b: True)
    monkeypatch.setattr(launcher, "voice_summary", lambda: "voice: wake phrase (listening)")
    line = L2.status_line()
    assert line.startswith("Jarvis: running") and "window closed" in line and "voice: wake phrase" in line


def test_state_files_are_private(home):
    L, sup, rec = make(home, sup=FakeSup(running={"assistant"}), healthy=lambda b: True)
    L.open(apps=False)
    import os

    p = launcher.state_path()
    assert oct(os.stat(p).st_mode & 0o777) == "0o600"
    assert oct(os.stat(p.parent).st_mode & 0o777) == "0o700"


def test_show_me_opens_the_spoken_conversation_in_place_of_the_open_window(home):
    alive = {4242}
    argv = ["chrome", f"--user-data-dir={desktop.profile_dir()}"]
    L, _sup, rec = make(
        home,
        sup=FakeSup(running={"assistant"}),
        healthy=lambda b: True,
        cmdline=lambda pid: argv if pid in alive else None,
    )
    L.kill = lambda pid, sig: (rec["kill"].append((pid, sig)), alive.discard(pid))
    urls = []
    L.login_url = lambda base, landing="/console": urls.append(landing) or f"{base}/auth?t=x&next={landing}"
    assert L.open(apps=False) == 0 and L.open(apps=False, spoken=True) == 0
    assert urls == ["/console", "/spoken"] and rec["focus"] == 0
    assert rec["kill"] == [(4242, signal.SIGTERM)] and len(rec["popen"]) == 2
