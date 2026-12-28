# mypy: disallow-untyped-defs=False, disallow-incomplete-defs=False, disallow-untyped-calls=False, disallow-untyped-decorators=False, check-untyped-defs=False
"""Item 2: the wake-phrase check warns about another tool's wake word ONLY when that tool is actually installed
or running on this machine (its program on PATH, its systemd user unit, its config folder, or a live process), never
from a static list. The product is called Jarvis, so "hey jarvis" is fine unless jarvis-computer-use-agent is really here."""

from __future__ import annotations

from pathlib import Path

from personal_assistant.coexist import doctor as dr
from personal_assistant.coexist.config import CoexistConfig
from personal_assistant.voice.native import wake


def machine(tmp_path: Path):
    home = tmp_path / "home"
    (home / ".config").mkdir(parents=True)
    proc = tmp_path / "proc"
    proc.mkdir()
    return home, proc


def probe_kw(home, proc, which=lambda n: None):
    return {"home": home, "which": which, "proc_root": proc}


def test_nothing_installed_means_no_other_tool_words(tmp_path):
    home, proc = machine(tmp_path)
    assert wake.active_other_wake_words(("linux", "jarvis"), **probe_kw(home, proc)) == []


def test_hey_jarvis_is_ok_when_jarvis_computer_use_agent_is_absent(tmp_path):
    home, proc = machine(tmp_path)
    c = dr.check_wake("hey jarvis", CoexistConfig(), vocab=[], probe=probe_kw(home, proc))
    assert c.status == "ok", c.detail
    assert "other tool" not in c.detail and "jarvis-computer-use-agent" not in c.detail


def test_installed_binary_unit_config_or_process_each_count(tmp_path):
    home, proc = machine(tmp_path)
    # 1 program on PATH
    got = wake.active_other_wake_words(
        ("jarvis",), **probe_kw(home, proc, which=lambda n: "/usr/bin/jarvis" if n == "jarvis" else None)
    )
    assert [w for w, _ in got] == ["jarvis"] and "program" in got[0][1]
    # 2 systemd user unit
    unit = home / ".config" / "systemd" / "user"
    unit.mkdir(parents=True)
    (unit / "vocalinux.service").write_text("[Service]\n")
    got = wake.active_other_wake_words(("linux",), **probe_kw(home, proc))
    assert [w for w, _ in got] == ["linux"] and "unit" in got[0][1]
    (unit / "vocalinux.service").unlink()
    # 3 config folder
    (home / ".config" / "jarvis-computer-use-agent").mkdir()
    got = wake.active_other_wake_words(("jarvis",), **probe_kw(home, proc))
    assert [w for w, _ in got] == ["jarvis"] and "config" in got[0][1]
    (home / ".config" / "jarvis-computer-use-agent").rmdir()
    # 4 a running process
    p = proc / "4242"
    p.mkdir()
    (p / "cmdline").write_bytes(b"/usr/bin/python3\x00/opt/vocalinux/main.py\x00")
    got = wake.active_other_wake_words(("linux",), **probe_kw(home, proc))
    assert [w for w, _ in got] == ["linux"] and "running" in got[0][1]


def test_a_process_merely_mentioning_the_name_in_an_argument_does_not_count(tmp_path):
    home, proc = machine(tmp_path)
    p = proc / "77"
    p.mkdir()
    (p / "cmdline").write_bytes(b"grep\x00jarvis\x00notes.txt\x00")
    assert wake.active_other_wake_words(("jarvis",), **probe_kw(home, proc)) == []


def test_warns_when_the_other_tool_is_installed_and_says_why(tmp_path):
    home, proc = machine(tmp_path)
    (home / ".config" / "jarvis-computer-use-agent").mkdir()
    c = dr.check_wake("hey jarvis", CoexistConfig(), vocab=[], probe=probe_kw(home, proc))
    assert c.status == "warn" and "jarvis-computer-use-agent" in c.detail and "installed here" in c.detail


def test_an_owner_added_word_with_no_known_tool_always_counts(tmp_path):
    home, proc = machine(tmp_path)
    got = wake.active_other_wake_words(("computer",), **probe_kw(home, proc))
    assert [w for w, _ in got] == ["computer"]
    c = dr.check_wake(
        "hey computer", CoexistConfig(other_wake_words=("computer",)), vocab=[], probe=probe_kw(home, proc)
    )
    assert c.status == "warn"
