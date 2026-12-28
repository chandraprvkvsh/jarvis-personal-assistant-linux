# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""A4: the optional tray icon. It is only ever built when `gi` and an AppIndicator typelib import; tested with a fake gi."""

from __future__ import annotations

import threading
import time
import types

from personal_assistant.appshell import tray


def fake_gi():
    made: dict = {"items": [], "main": 0, "status": None, "label": None}

    class Item:
        def __init__(self, label=""):
            self.label = label
            self.cb = None
            made["items"].append(self)

        def connect(self, sig, cb):
            assert sig == "activate"
            self.cb = cb

        def show(self):
            pass

        def set_label(self, text):
            self.label = text

    class FakeMenu:
        def __init__(self):
            self.children = []

        def append(self, it):
            self.children.append(it)

        def show_all(self):
            pass

    class Gtk:
        MenuItem = Item
        SeparatorMenuItem = Item
        Menu = FakeMenu

        @staticmethod
        def main():
            made["main"] += 1

        @staticmethod
        def main_quit():
            pass

    class Ind:
        def __init__(self, *a):
            self.args = a

        @classmethod
        def new(cls, *a):
            return cls(*a)

        def set_status(self, s):
            made["status"] = s

        def set_menu(self, m):
            made["menu"] = m

        def set_label(self, text, guide):
            made["label"] = text

        def set_title(self, t):
            pass

    AppIndicator = types.SimpleNamespace(
        Indicator=Ind,
        IndicatorCategory=types.SimpleNamespace(APPLICATION_STATUS=1),
        IndicatorStatus=types.SimpleNamespace(ACTIVE=1),
    )

    def glib_timeout(sec, fn):
        made["timer"] = fn
        return 1

    def idle_add(fn):
        made.setdefault("idle", []).append(fn)
        return 1

    GLib = types.SimpleNamespace(timeout_add_seconds=glib_timeout, idle_add=idle_add)
    return (Gtk, AppIndicator, GLib), made


def settle(done, limit=5.0):
    end = time.monotonic() + limit
    while not done() and time.monotonic() < end:
        time.sleep(0.005)
    assert done()


def test_a_slow_voice_service_does_not_freeze_the_menu():
    mods, made = fake_gi()
    release, threads = threading.Event(), []

    def slow(mode):
        threads.append(threading.current_thread())
        assert release.wait(5)

    tray.run(loader=lambda: mods, open_app=lambda: None, set_mode=slow, summary=lambda: "muted")
    click = next(i for i in made["items"] if i.label == "Muted")
    click.cb(click)  # returns at once, although the change is still running
    settle(lambda: threads)
    assert threads[0] is not threading.current_thread() and "idle" not in made
    release.set()
    settle(lambda: made.get("idle"))
    assert made["idle"][0]() is False  # GTK refreshes the label once, in its own thread


def test_missing_gi_is_a_plain_message(capsys):
    def importer(name):
        raise ImportError(name)

    assert tray.load(importer) is None
    assert tray.run(loader=lambda: None) == 3
    out = capsys.readouterr().out
    assert "AppIndicator" in out and "pa app status" in out


def test_menu_and_actions_with_fake_gi():
    mods, made = fake_gi()
    calls = []
    rc = tray.run(
        loader=lambda: mods,
        open_app=lambda: calls.append("open"),
        set_mode=lambda m: calls.append(m),
        summary=lambda: "wake phrase (idle)",
    )
    assert rc == 0 and made["main"] == 1 and made["status"] == 1
    labels = [i.label for i in made["items"]]
    assert (
        "Open Jarvis" in labels and "Wake phrase" in labels and "Push-to-talk" in labels and "Muted" in labels
    )
    for it in made["items"]:
        if it.label in ("Open Jarvis", "Muted") and it.cb:
            it.cb(it)
    settle(lambda: made.get("idle"))  # a mode change runs beside GTK's own thread
    assert calls == ["open", "muted"]
    assert made["label"] == "Jarvis: wake phrase (idle)"
    assert made["timer"]() is True  # keeps refreshing


def test_load_prefers_ayatana():
    tried = []

    class Gi:
        @staticmethod
        def require_version(name, v):
            tried.append(name)
            if name == "AppIndicator3":
                raise ValueError("absent")

    def importer(name):
        if name == "gi":
            return Gi
        # as the real PyGObject: the package has no such attributes until each submodule is imported
        real = {"gi.repository": types.SimpleNamespace(), "gi.repository.Gtk": "G", "gi.repository.GLib": "L"}
        real["gi.repository.AyatanaAppIndicator3"] = "A"
        if name in real:
            return real[name]
        raise ImportError(name)

    assert tray.load(importer) == ("G", "A", "L")
    assert "AyatanaAppIndicator3" in tried


def test_a_failed_save_from_the_menu_is_a_plain_message(monkeypatch, capsys):
    import sqlite3

    from personal_assistant.appshell import voicemode

    def locked(mode):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(voicemode, "set_mode", locked)
    tray._set_mode("ptt")
    out = capsys.readouterr().out
    assert "Push-to-talk" in out and "may not have been saved" in out
