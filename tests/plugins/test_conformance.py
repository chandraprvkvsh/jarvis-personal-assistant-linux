"""The conformance kit itself: it passes the reference plug-ins, fails broken ones for the right reason, never hangs on a
special file, and never touches the user's plug-in folder, state or database."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest
from tests.plugins.conformance import assert_conformant, check, clean_copy
from tests.plugins.conftest import FIX, HELLO

from personal_assistant.plugins import cli as pcli


def test_hello_protocol_1_conforms(tmp_path: Path) -> None:
    rep = assert_conformant(clean_copy(HELLO, tmp_path / "hello"))
    names = {c.name for c in rep.checks}
    assert {"folder", "manifest", "hello", "protocol errors", "source today", "tool greet"} <= names
    assert any(c.name == "tool greet (hostile text)" for c in rep.checks)
    assert any(
        c.name == "tool shout" and "not called" in c.detail for c in rep.checks
    )  # writes are never run


def test_modern_protocol_11_conforms(tmp_path: Path) -> None:
    rep = check(clean_copy(FIX / "modern", tmp_path / "modern"), timeout_s=1.0)
    # its `fail` tool answers ok:false: fine; the slow tool fits its own 4 s limit and earns a WARN only if near it
    assert rep.ok, "\n".join(rep.lines())
    assert any(c.name == "tool slow" and c.level == "PASS" for c in rep.checks)


def test_hostile_plugin_fails_on_time_limits(tmp_path: Path) -> None:
    t0 = time.monotonic()
    rep = check(clean_copy(FIX / "evil", tmp_path / "evil"), timeout_s=0.5)
    assert not rep.ok and time.monotonic() - t0 < 20
    assert any(
        c.level == "FAIL" and c.name.startswith("tool hang") and "timeout" in c.detail for c in rep.checks
    )


def test_bytecode_and_links_fail(tmp_path: Path) -> None:
    d = clean_copy(HELLO, tmp_path / "hello")
    (d / "__pycache__").mkdir()
    (d / "__pycache__" / "main.cpython-314.pyc").write_bytes(b"\x00")
    rep = check(d)
    assert not rep.ok and any(c.name == "no bytecode" for c in rep.failures())
    d2 = clean_copy(HELLO, tmp_path / "two" / "hello")
    os.symlink("/etc/hostname", d2 / "linked.txt")
    rep = check(d2)
    assert not rep.ok and any("link" in c.detail for c in rep.failures())


def test_fifo_in_folder_does_not_hang(tmp_path: Path) -> None:
    d = clean_copy(HELLO, tmp_path / "hello")
    os.mkfifo(d / "pipe")
    t0 = time.monotonic()
    rep = check(d)
    assert not rep.ok and time.monotonic() - t0 < 10
    assert any("special file" in c.detail for c in rep.failures())


def test_bad_manifest_fails_with_the_reason(tmp_path: Path) -> None:
    d = clean_copy(HELLO, tmp_path / "hello")
    (d / "plugin.toml").write_text((d / "plugin.toml").read_text().replace("protocol = 1", "protocol = 7"))
    rep = check(d)
    assert [c.name for c in rep.failures()] == ["manifest"] and "protocol" in rep.failures()[0].detail


def test_never_touches_the_owner_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    owner_root = tmp_path / "owner-plugins"
    owner_root.mkdir(mode=0o700)
    monkeypatch.setenv("PA_PLUGINS_DIR", str(owner_root))
    src = clean_copy(HELLO, tmp_path / "hello")
    before = sorted(p.name for p in src.iterdir())
    assert_conformant(src)
    assert sorted(p.name for p in src.iterdir()) == before  # the source folder is untouched
    assert list(owner_root.iterdir()) == []  # nothing installed, trusted or enabled in the user's folder


def test_cli_conformance_prints_a_report(tmp_path: Path) -> None:
    lines: list[str] = []
    assert pcli.conformance(str(clean_copy(HELLO, tmp_path / "hello")), out=lines.append) == 0
    assert lines[0].startswith("Conformance of hello: PASS")
    lines.clear()
    assert pcli.conformance(str(tmp_path / "missing"), out=lines.append) == 1
    assert "FAIL" in lines[0]
