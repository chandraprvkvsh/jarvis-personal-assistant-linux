from __future__ import annotations

import plistlib
from pathlib import Path

import pytest

from personal_assistant import cli as pacli
from personal_assistant.packaging.service import ServiceError
from personal_assistant.voice.native import service


def test_systemd_unit_content() -> None:
    plan = service.make_plan("linux", Path("/home/u"), "/opt/pa/bin/pa")
    text = plan.content
    for line in (
        "ExecStart=/opt/pa/bin/pa voice",
        "CPUQuota=50%",
        "MemoryMax=500M",
        "NoNewPrivileges=yes",
        "After=personal-assistant.service pipewire.service",
        "WantedBy=graphical-session.target",
        "Environment=OMP_NUM_THREADS=2",
    ):
        assert line in text
    assert plan.target == Path("/home/u/.config/systemd/user/jarvis-console-voice.service")
    service.validate(plan)


def test_plist_parses() -> None:
    plan = service.make_plan("darwin", Path("/Users/u"), "/opt/pa/bin/pa", uid=501)
    d = plistlib.loads(plan.content.encode())
    assert d["Label"] == "local.personal-assistant.voice"
    assert d["ProgramArguments"] == ["/opt/pa/bin/pa", "voice"]
    assert d["EnvironmentVariables"]["OMP_NUM_THREADS"] == "2"
    assert plan.enable_commands == (("launchctl", "bootstrap", "gui/501", str(plan.target)),)
    service.validate(plan)


def test_unsafe_path_refused() -> None:
    with pytest.raises(ServiceError):
        service.make_plan("linux", Path("/home/u"), "/bin/pa\nExecStartPre=/bin/evil")


def test_preview_writes_nothing_and_write_never_enables(tmp_path: Path) -> None:
    plan = service.make_plan("linux", tmp_path, "/opt/pa/bin/pa")
    out = service.install(plan, write=False, enable=False, runner=lambda a: pytest.fail("ran"))
    assert not plan.target.exists() and "preview only" in " ".join(out)
    out = service.install(plan, write=True, enable=False, runner=lambda a: pytest.fail("ran"))
    assert plan.target.read_text().startswith("[Unit]")
    assert any(service.ENABLE_HINT in line for line in out)
    with pytest.raises(ServiceError, match="never enables"):
        service.install(plan, write=True, enable=True, runner=lambda a: pytest.fail("ran"))
    with pytest.raises(ServiceError):
        service.install(plan, write=False, enable=True)


def test_cli_parses_all_subcommands() -> None:
    p = pacli.build_parser()
    assert p.parse_args(["voice", "--mode", "handsfree", "--headphones", "yes"]).mode == "handsfree"
    for argv, cmd in (
        (["voice", "devices"], "devices"),
        (["voice", "stop"], "stop"),
        (["voice", "status"], "status"),
        (["voice", "mute", "on"], "mute"),
        (["voice", "install-service"], "install-service"),
    ):
        assert p.parse_args(argv).voice_cmd == cmd
    assert p.parse_args(["ptt", "toggle"]).action == "toggle"
    with pytest.raises(SystemExit):
        p.parse_args(["ptt", "sideways"])


def test_cli_install_service_preview_prints_unit(capsys: pytest.CaptureFixture[str]) -> None:
    assert pacli.main(["voice", "install-service", "--exec-start", "/opt/pa/bin/pa"]) == 0
    assert "CPUQuota=50%" in capsys.readouterr().out


def test_cli_ptt_when_daemon_not_running(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert pacli.main(["ptt", "toggle", "--socket", str(tmp_path / "none.sock")]) == 1
    assert "not running" in capsys.readouterr().out


def test_conversation_id_is_per_day() -> None:
    import datetime

    from personal_assistant.voice.native.wsclient import conversation_id

    a = conversation_id(datetime.datetime(2026, 12, 10, 23, 59))
    b = conversation_id(datetime.datetime(2026, 12, 11, 0, 1))
    assert a == "voice-2026-12-10" and b == "voice-2026-12-11"


def test_systemd_unit_hardening_lines() -> None:
    text = service.render_systemd("/opt/pa/bin/pa")
    for line in ("StartLimitIntervalSec=300", "StartLimitBurst=5", "LimitCORE=0", "PrivateTmp=yes"):
        assert line in text


# ---- the new unit name, the current venv, HOME/XDG, --dry-run, never enabled


def test_unit_name_and_enable_hint() -> None:
    assert service.UNIT_NAME == "jarvis-console-voice.service"
    assert service.ENABLE_HINT == (
        "systemctl --user daemon-reload && systemctl --user enable --now jarvis-console-voice.service"
    )


def test_target_honours_xdg_config_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "h"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    plan = service.make_plan("linux", exec_start="/opt/pa/bin/pa")
    assert plan.target == tmp_path / "cfg" / "systemd" / "user" / "jarvis-console-voice.service"
    monkeypatch.delenv("XDG_CONFIG_HOME")
    plan = service.make_plan("linux", exec_start="/opt/pa/bin/pa")
    assert plan.target == tmp_path / "h" / ".config" / "systemd" / "user" / "jarvis-console-voice.service"


def test_default_exec_start_is_the_current_venv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    venv_bin = tmp_path / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    pa = venv_bin / "pa"
    pa.write_text("#!/bin/sh\n")
    pa.chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(venv_bin / "python"))
    plan = service.make_plan("linux")
    assert f"ExecStart={pa} voice" in plan.content


def test_old_unit_is_reported_not_touched(tmp_path: Path) -> None:
    plan = service.make_plan("linux", tmp_path, "/opt/pa/bin/pa")
    old = plan.target.parent / "personal-assistant-voice.service"
    old.parent.mkdir(parents=True)
    old.write_text("[Unit]\nold\n")
    out = service.install(plan, write=True, enable=False)
    assert old.read_text() == "[Unit]\nold\n"
    assert any("personal-assistant-voice.service" in line and "disable" in line for line in out)


def test_cli_dry_run_prints_unit_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    assert pacli.main(["voice", "install-service", "--dry-run", "--exec-start", "/opt/pa/bin/pa"]) == 0
    out = capsys.readouterr().out
    assert "ExecStart=/opt/pa/bin/pa voice" in out and "jarvis-console-voice.service" in out
    assert service.ENABLE_HINT in out
    assert not any(tmp_path.rglob("*.service"))
    assert pacli.main(["voice", "install-service", "--dry-run", "--write"]) == 1
