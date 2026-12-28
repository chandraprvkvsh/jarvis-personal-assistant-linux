from __future__ import annotations

import plistlib
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from personal_assistant import cli
from personal_assistant.notify import (
    NotifySend,
    NullNotifier,
    OsaScriptNotifier,
    clean,
    make_notifier,
    notify_send_argv,
    osascript_argv,
)
from personal_assistant.packaging import service as svc


def recorder(sink: list[Any]) -> Any:
    def run(argv: Any) -> int:
        sink.append(tuple(argv))
        return 0

    return run


def test_default_exec_start_uses_running_pa_when_installer_venv_absent(
    tmp_path: Path, monkeypatch: Any
) -> None:
    fake = tmp_path / "checkout" / ".venv" / "bin"
    fake.mkdir(parents=True)
    (fake / "pa").write_text("#!/bin/sh\n")
    (fake / "pa").chmod(0o755)
    monkeypatch.setattr(sys, "executable", str(fake / "python"))
    home = tmp_path / "home"
    assert svc.default_exec_start("linux", home) == str(fake / "pa")
    assert f"ExecStart={fake / 'pa'} serve" in svc.make_plan("linux", home).content
    # the installer's venv wins when it exists
    inst = home / ".local" / "share" / "personal-assistant" / "venv" / "bin"
    inst.mkdir(parents=True)
    (inst / "pa").write_text("")
    assert svc.default_exec_start("linux", home) == "%h/.local/share/personal-assistant/venv/bin/pa"


def test_default_exec_start_falls_back_when_no_running_pa(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setattr(svc, "_running_pa", lambda: None)
    assert svc.default_exec_start("linux", tmp_path) == "%h/.local/share/personal-assistant/venv/bin/pa"


def test_systemd_unit_renders_with_limits(monkeypatch: Any) -> None:
    monkeypatch.setattr(svc, "_running_pa", lambda: None)
    plan = svc.make_plan("linux", Path("/home/u"))
    text = plan.content
    assert plan.target == Path("/home/u/.config/systemd/user/personal-assistant.service")
    assert "ExecStart=%h/.local/share/personal-assistant/venv/bin/pa serve" in text
    for must in ("Restart=on-failure", "Nice=10", "CPUQuota=200%", "NoNewPrivileges=yes", "OMP_NUM_THREADS=2",
                 "OPENBLAS_NUM_THREADS=2", "MKL_NUM_THREADS=2", "HF_HUB_DISABLE_TELEMETRY=1", "StartLimitIntervalSec=300", "StartLimitBurst=5", "LimitCORE=0", "PrivateTmp=yes"):  # fmt: skip
        assert must in text
    assert "ProtectHome" not in text.replace("ProtectSystem/ProtectHome are not enabled", "")
    assert plan.enable_commands[1] == ("systemctl", "--user", "enable", "--now", "personal-assistant")
    # the unit parses as ini-style: sections and key=value
    import configparser

    cp = configparser.RawConfigParser(strict=False)
    cp.optionxform = str  # type: ignore[assignment,method-assign]
    cp.read_string(text)
    assert set(cp.sections()) == {"Unit", "Service", "Install"}


def test_launchd_plist_parses(monkeypatch: Any) -> None:
    monkeypatch.setattr(svc, "_running_pa", lambda: None)
    plan = svc.make_plan("darwin", Path("/Users/u & co"), uid=501)
    data: Any = plistlib.loads(plan.content.encode())
    assert data["Label"] == "local.personal-assistant"
    assert data["ProgramArguments"] == [
        "/Users/u & co/Library/Application Support/personal-assistant/venv/bin/pa",
        "serve",
    ]
    assert data["RunAtLoad"] is True and data["KeepAlive"] == {"SuccessfulExit": False} and data["Nice"] == 5
    assert data["EnvironmentVariables"]["OMP_NUM_THREADS"] == "2"
    assert data["StandardOutPath"].endswith("Library/Logs/personal-assistant/stdout.log")
    assert plan.target == Path("/Users/u & co/Library/LaunchAgents/local.personal-assistant.plist")
    assert plan.enable_commands == (("launchctl", "bootstrap", "gui/501", str(plan.target)),)


def test_preview_by_default_writes_nothing(tmp_path: Path) -> None:
    plan = svc.make_plan("linux", tmp_path)
    calls: list[Any] = []
    out = svc.install(plan, write=False, enable=False, runner=recorder(calls))
    assert not plan.target.exists() and calls == []
    assert any("preview only" in line for line in out) and any(
        "would run on --enable" in line for line in out
    )


def test_enable_requires_write(tmp_path: Path) -> None:
    with pytest.raises(svc.ServiceError):
        svc.install(svc.make_plan("linux", tmp_path), write=False, enable=True)


def test_write_and_enable_with_fake_runner(tmp_path: Path) -> None:
    plan = svc.make_plan("linux", tmp_path)
    ran: list[tuple[str, ...]] = []
    svc.install(plan, write=True, enable=True, runner=recorder(ran))
    assert plan.target.read_text() == plan.content and (plan.target.stat().st_mode & 0o777) == 0o644
    assert ran == [tuple(c) for c in plan.enable_commands]
    with pytest.raises(svc.ServiceError):
        svc.install(plan, write=True, enable=True, runner=lambda c: 1)


def test_write_refuses_symlink_target(tmp_path: Path) -> None:
    plan = svc.make_plan("linux", tmp_path)
    plan.target.parent.mkdir(parents=True)
    (tmp_path / "elsewhere").write_text("x")
    plan.target.symlink_to(tmp_path / "elsewhere")
    with pytest.raises(svc.ServiceError):
        svc.install(plan, write=True, enable=False)
    assert (tmp_path / "elsewhere").read_text() == "x"


def test_unsafe_exec_path_rejected() -> None:
    for bad in ("", "/a\n[Service]\nExecStart=/bin/sh", "/path with space/pa"):
        with pytest.raises(svc.ServiceError):
            svc.make_plan("linux", Path("/h"), exec_start=bad)


def test_cli_install_service_previews_and_never_writes(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    assert cli.main(["install-service"]) == 0
    assert "preview only" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == []
    assert cli.main(["install-service", "--enable"]) == 1


def test_notify_send_argv_is_fixed_and_safe() -> None:
    argv = notify_send_argv("-t evil; rm -rf /", "line1\x1b[31m\nbody $(id)", "low")
    assert argv[:3] == ["notify-send", "--app-name=Jarvis", "--urgency=low"]
    assert argv[3] == "--" and argv[4] == "-t evil; rm -rf /" and "\x1b" not in argv[5] and "$(id)" in argv[5]
    assert len(clean("x" * 1000, 400)) == 400


def test_osascript_argv_keeps_text_out_of_script() -> None:
    argv = osascript_argv('Title" & do shell script "id', 'body "quoted"')
    scripts = [argv[i + 1] for i, a in enumerate(argv) if a == "-e"]
    assert scripts == [
        "on run argv",
        "display notification (item 2 of argv) with title (item 1 of argv)",
        "end run",
    ]
    assert argv[-3] == "--" and argv[-2].startswith("Title") and argv[-1] == 'body "quoted"'


def test_notifiers_use_runner_and_report_failure() -> None:
    class R:
        def __init__(self, code: int) -> None:
            self.code = code
            self.calls: list[list[str]] = []

        def __call__(self, argv: list[str], **kw: Any) -> Any:
            assert kw.get("shell") is None
            self.calls.append(argv)
            return type("CP", (), {"returncode": self.code})()

    ok, bad = R(0), R(1)
    assert NotifySend(ok).notify("t", "b") and ok.calls[0][0] == "notify-send"
    assert not NotifySend(bad).notify("t", "b")
    assert OsaScriptNotifier(ok).notify("t", "b") and not OsaScriptNotifier(bad).notify("t", "b")

    def boom(*a: Any, **k: Any) -> Any:
        raise FileNotFoundError

    assert NotifySend(boom).notify("t", "b") is False
    assert NullNotifier().notify("t", "b") is False
    assert make_notifier("win32").notify("t", "b") is False

    def slow(argv: list[str], **k: Any) -> Any:
        raise subprocess.TimeoutExpired(argv, 10)

    # it may be on screen already: "cannot tell", not "failed"
    assert NotifySend(slow).notify("t", "b") is None and OsaScriptNotifier(slow).notify("t", "b") is None
