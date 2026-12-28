"""The window's size and position survive a relaunch.

Chrome files an app window's placement under the address it was started with (`--app=`). The sign-in handoff page had a
new random name on every start, so every start was a "new app" and opened at the default size. The page now has one
fixed name inside the app's own private folder; it is still 0600, still deleted after a few seconds, and the one-time
token still never sits on a command line."""

from __future__ import annotations

import os
import stat

from personal_assistant.appshell import desktop, launcher

from .test_launcher import make


def _app_arg(argv: list[str]) -> str:
    return next(a for a in argv if a.startswith("--app="))


def test_every_launch_uses_the_same_window_address(home):
    L, _sup, rec = make(home, healthy=lambda base: True)
    assert L.open(apps=False) == 0
    launcher.write_state(None)  # the window was closed
    assert L.open(apps=False) == 0
    first, second = (_app_arg(a) for a in rec["popen"])
    assert first == second == f"--app={launcher.handoff_path().as_uri()}"
    assert (
        launcher.handoff_path().parent == desktop.app_dir()
    )  # beside the profile, not a per-launch run folder


def test_handoff_page_is_private_and_removed(home, monkeypatch):
    seen = {}
    real = launcher._write_handoff

    def spy(url):
        p = real(url)
        st = os.lstat(p)
        seen.update(
            mode=stat.S_IMODE(st.st_mode), dir=stat.S_IMODE(os.lstat(p.parent).st_mode), body=p.read_text()
        )
        return p

    monkeypatch.setattr(launcher, "_write_handoff", spy)
    L, _sup, _rec = make(home, healthy=lambda base: True)
    assert L.open(apps=False) == 0
    assert seen["mode"] == 0o600 and seen["dir"] == 0o700
    assert "/auth?t=" in seen["body"] and "next=/console" in seen["body"]
    assert not launcher.handoff_path().exists()


def test_a_planted_link_at_the_fixed_name_is_replaced_not_followed(home, tmp_path):
    victim = tmp_path / "victim.txt"
    victim.write_text("keep")
    desktop._private_dir(desktop.app_dir())
    os.symlink(victim, launcher.handoff_path())
    p = launcher._write_handoff("http://127.0.0.1:28780/auth?t=abc&next=/console")
    assert victim.read_text() == "keep"
    assert not p.is_symlink() and "t=abc" in p.read_text()
    p.unlink()


def test_a_leftover_page_from_an_interrupted_start_is_overwritten(home):
    desktop._private_dir(desktop.app_dir())
    launcher.handoff_path().write_text("old token page")
    p = launcher._write_handoff("http://127.0.0.1:28780/auth?t=new&next=/console")
    assert "old token page" not in p.read_text() and "t=new" in p.read_text()
    p.unlink()


def test_login_address_is_escaped_in_the_page(home):
    p = launcher._write_handoff('http://127.0.0.1:28780/auth?t=a"><script>x</script>&next=/console')
    assert "<script>" not in p.read_text()
    p.unlink()


# ------------------------------------------------------------------------- size and position kept in one profile file
def test_no_file_means_no_size_switches(home):
    from personal_assistant.appshell import windowmem

    assert windowmem.load() is None and windowmem.browser_args() == []
    argv = launcher.browser_argv("google-chrome", "file:///x.html", desktop.profile_dir())
    assert not any(a.startswith("--window-") for a in argv)


def test_saved_place_comes_back_as_browser_switches(home):
    from personal_assistant.appshell import windowmem

    assert windowmem.save({"w": 1240, "h": 860, "x": 180, "y": 30, "junk": "x"}) == {
        "w": 1240,
        "h": 860,
        "x": 180,
        "y": 30,
    }
    p = windowmem.path()
    assert p == desktop.app_dir() / "window.json" and stat.S_IMODE(os.lstat(p).st_mode) == 0o600
    argv = launcher.browser_argv("google-chrome", "file:///x.html", desktop.profile_dir())
    assert "--window-size=1240,860" in argv and "--window-position=180,30" in argv
    L, _sup, rec = make(home, healthy=lambda base: True)
    assert L.open(apps=False) == 0
    assert "--window-size=1240,860" in rec["popen"][0]


def test_size_without_a_position_is_kept(home):  # Wayland reports no position
    from personal_assistant.appshell import windowmem

    assert windowmem.save({"w": 1000.4, "h": 700, "x": -5, "y": 10}) == {"w": 1000, "h": 700}
    assert windowmem.browser_args() == ["--window-size=1000,700"]


def test_bad_reports_are_refused_and_keep_the_old_place(home):
    from personal_assistant.appshell import windowmem

    windowmem.save({"w": 1100, "h": 800, "x": 1, "y": 2})
    for bad in (None, [], "1x1", {}, {"w": 100, "h": 100}, {"w": "1200", "h": 800}, {"w": True, "h": 800},
                {"w": 99999, "h": 800}, {"w": float("nan"), "h": 800}, {"w": 1200, "h": "800; rm -rf"}):  # fmt: skip
        assert windowmem.save(bad) is None
    assert windowmem.load() == {"w": 1100, "h": 800, "x": 1, "y": 2}


def test_a_damaged_or_linked_file_is_ignored(home, tmp_path):
    from personal_assistant.appshell import windowmem

    desktop._private_dir(desktop.app_dir())
    windowmem.path().write_text('{"w": "--evil", "h": 800}')
    assert windowmem.browser_args() == []
    windowmem.path().write_text("not json")
    assert windowmem.browser_args() == []
    windowmem.path().unlink()
    other = tmp_path / "other.json"
    other.write_text('{"w": 1200, "h": 800}')
    os.symlink(other, windowmem.path())
    assert windowmem.browser_args() == []
