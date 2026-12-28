# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""app QA D2: after the assistant died (kill -9, crash) or was restarted while the window stayed open, clicking
Jarvis in the menu only said "already open" and raised a window that could do nothing: nothing was restarted, and the
window's sign-in had died with the old process (sessions live in memory). Now the second click starts what is missing
and replaces the dead window with a fresh, signed-in one. A healthy, same-process assistant still only raises it.
Fakes only: no browser, no process, no port."""

from __future__ import annotations

import signal

from tests.appshell.test_launcher import FakeSup, Proc

from personal_assistant.appshell import desktop, launcher


def make(home, *, sup, boot, alive):
    """`boot` is a one-item list holding the running assistant's boot id; `alive` the set of live window pids."""
    rec: dict = {"popen": [], "kill": [], "focus": 0, "out": []}
    pids = iter(range(5000, 5100))

    def popen(argv, **kw):
        rec["popen"].append(argv)
        pid = next(pids)
        alive.add(pid)
        return Proc(pid)

    def kill(pid, sig):
        rec["kill"].append((pid, sig))
        alive.discard(pid)

    def focus():
        rec["focus"] += 1
        return True

    L = launcher.Launcher(
        sup_factory=lambda: sup,
        healthy=lambda base: "assistant" in sup.running,
        boot=lambda base: boot[0] if "assistant" in sup.running else None,
        which=lambda name: f"/usr/bin/{name}" if name == "google-chrome" else None,
        popen=popen,
        kill=kill,
        focus=focus,
        cmdline=lambda pid: ["chrome", f"--user-data-dir={desktop.profile_dir()}"] if pid in alive else None,
        sleep=lambda s: None,
        out=rec["out"].append,
        handoff_wait=0,
    )
    return L, rec


def test_second_click_only_raises_while_the_same_assistant_runs(home):
    sup, alive = FakeSup(running={"assistant"}), set()
    L, rec = make(home, sup=sup, boot=["b1"], alive=alive)
    assert L.open(apps=False) == 0
    assert launcher.read_state()["boot"] == "b1"
    assert L.open(apps=False) == 0
    assert len(rec["popen"]) == 1 and rec["focus"] == 1 and rec["kill"] == []
    assert "already open" in rec["out"][-1]


def test_second_click_after_the_assistant_died_restarts_it_and_replaces_the_window(home):
    sup, alive = FakeSup(), set()
    L, rec = make(home, sup=sup, boot=["b1"], alive=alive)
    assert L.open(apps=False) == 0
    first = launcher.read_state()["pid"]
    sup.running.discard("assistant")  # kill -9: the window is still there, nothing answers
    sup.calls.clear()
    assert L.open(apps=False) == 0
    assert ("start", "assistant") in sup.calls
    assert rec["kill"] == [(first, signal.SIGTERM)]  # only our own window, politely
    assert len(rec["popen"]) == 2 and rec["focus"] == 0
    st = launcher.read_state()
    assert st["pid"] != first and st["pid"] in alive
    assert any("fresh window" in o for o in rec["out"])
    assert L.stop() == 0  # what the first start recorded is still ours to stop
    assert ("stop", "assistant") in sup.calls


def test_second_click_after_a_restart_by_something_else_replaces_the_signed_out_window(home):
    sup, alive, boot = FakeSup(running={"assistant"}), set(), ["b1"]
    L, rec = make(home, sup=sup, boot=boot, alive=alive)
    assert L.open(apps=False) == 0
    first = launcher.read_state()["pid"]
    boot[0] = "b2"  # systemd (or the user) restarted the assistant: it answers, but every sign-in is gone
    assert L.open(apps=False) == 0
    assert sup.calls == []  # it runs: nothing to start
    assert rec["kill"] == [(first, signal.SIGTERM)] and len(rec["popen"]) == 2
    assert launcher.read_state()["boot"] == "b2"


def test_an_assistant_without_a_boot_id_is_treated_as_the_same_one(home):
    sup, alive, boot = FakeSup(running={"assistant"}), set(), [None]
    L, rec = make(home, sup=sup, boot=boot, alive=alive)
    assert L.open(apps=False) == 0 and L.open(apps=False) == 0
    assert len(rec["popen"]) == 1 and rec["focus"] == 1


def test_background_start_never_touches_an_open_window(home):
    sup, alive = FakeSup(), set()
    L, rec = make(home, sup=sup, boot=["b1"], alive=alive)
    assert L.open(apps=False) == 0
    sup.running.discard("assistant")
    assert L.open(background=True, apps=False) == 0
    assert rec["kill"] == [] and len(rec["popen"]) == 1


def test_health_carries_a_boot_id_that_is_stable_in_one_process():
    from fastapi.testclient import TestClient

    from personal_assistant.app import create_app
    from personal_assistant.contracts.fakes import fake_services

    c = TestClient(create_app(fake_services(), fake=True), base_url="http://127.0.0.1:8780")
    a, b = c.get("/api/v1/health").json(), c.get("/api/v1/health").json()
    assert a["ok"] is True and isinstance(a["boot"], str) and len(a["boot"]) >= 16 and a["boot"] == b["boot"]
