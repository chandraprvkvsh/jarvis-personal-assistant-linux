"""One voice app at a time: the shared switch itself, with real processes. The other app is a stand-in that uses the
same file, as the other project does."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

from personal_assistant import voice_switch as vs

OTHER = """
import importlib.util, sys, time
spec = importlib.util.spec_from_file_location("vs", sys.argv[1]); vs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vs)
app, polite = sys.argv[2], sys.argv[3] == "polite"
assert vs.turn_on(app, 5)
h = vs.Hold(app)
while not h.take(): time.sleep(0.02)
print("on", flush=True)
while not polite or vs.wanted() == app: time.sleep(0.02)
"""


@pytest.fixture
def other():
    procs = []

    def start(app: str = "freefall", polite: bool = True) -> subprocess.Popen[str]:
        p = subprocess.Popen(
            [sys.executable, "-c", OTHER, vs.__file__, app, "polite" if polite else "deaf"],
            stdout=subprocess.PIPE, text=True,
        )  # fmt: skip
        procs.append(p)
        assert p.stdout is not None and p.stdout.readline() == "on\n"
        return p

    yield start
    for p in procs:
        p.kill()
        p.wait()


def test_the_tests_never_use_the_real_switch() -> None:
    assert "VOICE_SWITCH_DIR" in os.environ
    assert not str(vs.folder()).startswith("/run/user")


def test_after_a_reboot_jarvis_is_on() -> None:
    assert vs.wanted() == "jarvis"
    h = vs.Hold("jarvis")
    assert h.take() and vs.running("jarvis") and not vs.running("freefall")
    h.release()
    assert not vs.running("jarvis")


def test_freefall_on_means_jarvis_cannot_listen_until_it_is_turned_on(other) -> None:
    p = other()
    h = vs.Hold("jarvis")
    assert not h.take() and vs.wanted() == "freefall"
    assert vs.turn_on("jarvis", 5)
    assert p.wait(5) == 0 and h.take()


def test_freefall_waits_until_jarvis_has_let_go() -> None:
    h = vs.Hold("jarvis")
    assert h.take()
    assert not vs.turn_on("freefall", 0.3), "Jarvis still listens"
    assert vs.wanted() == "jarvis", "a failed switch changes nothing"
    h.release()
    assert vs.turn_on("freefall", 0.3)


def test_a_crash_frees_the_switch_and_nothing_starts_listening_by_itself(other) -> None:
    p = other()
    p.send_signal(signal.SIGKILL)
    p.wait()
    assert not vs.running("freefall")
    assert not vs.Hold("jarvis").take(), "the microphone stays off until Jarvis is turned on"
    assert vs.turn_on("jarvis", 1)


@pytest.mark.parametrize("stopped", [False, True])
def test_a_hung_freefall_is_ended_when_jarvis_is_turned_on(other, stopped) -> None:
    p = other(polite=False)
    if stopped:
        p.send_signal(signal.SIGSTOP)  # Ctrl+Z
    assert not vs.turn_on("jarvis", 0.3)
    assert vs.turn_on("jarvis", 0.3, force=True)
    assert p.wait(5) == -signal.SIGKILL


def test_both_turned_on_at_once_never_overlap(tmp_path: Path) -> None:
    code = """
import importlib.util, os, random, sys, time
spec = importlib.util.spec_from_file_location("vs", sys.argv[1]); vs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vs)
app, mark = sys.argv[2], sys.argv[3]
h, end, n = vs.Hold(app), time.time() + 3, 0
while time.time() < end:
    if random.random() < 0.3: vs._want(app)
    if h.take():
        fd = os.open(mark, os.O_CREAT | os.O_EXCL)
        time.sleep(random.random() / 500); os.close(fd); os.unlink(mark); h.release(); n += 1
    time.sleep(random.random() / 500)
print(n)
"""
    ps = [
        subprocess.Popen([sys.executable, "-c", code, vs.__file__, a, str(tmp_path / "listening")],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for a in vs.APPS
    ]  # fmt: skip
    for p in ps:
        out, err = p.communicate(timeout=20)
        assert p.returncode == 0, err
        assert int(out) > 5


def test_a_folder_of_somebody_else_is_refused(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    monkeypatch.setenv("VOICE_SWITCH_DIR", str(tmp_path / "link"))
    with pytest.raises(PermissionError):
        vs.wanted()


def test_a_damaged_file_reads_as_jarvis() -> None:
    (vs.folder() / "wanted").write_bytes(b"\xff\xfe;rm -rf")
    assert vs.wanted() == "jarvis"


def test_the_two_copies_are_the_same() -> None:
    """Jarvis and Freefall each keep a copy. Changed it? Copy it to the other project and update both tests."""
    import hashlib
    from pathlib import Path

    assert hashlib.sha256(Path(vs.__file__).read_bytes()).hexdigest() == SHARED_SHA256


SHARED_SHA256 = "bcf69d524126c69c8214d4857dd735b9771b54c74961633995965b44e4ce1d75"
