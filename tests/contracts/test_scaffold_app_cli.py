"""App factory, bind rules, CLI stubs, and a platform-mock smoke test."""

from __future__ import annotations

import platform
import sys

import pytest
from fastapi.testclient import TestClient

from personal_assistant import app as app_mod
from personal_assistant import cli


def test_bind_only_loopback() -> None:
    assert app_mod.HOST == "127.0.0.1" and app_mod.PORT == 8780
    assert app_mod.check_bind("127.0.0.1") == "127.0.0.1"
    for bad in ("0.0.0.0", "::", "", "localhost", "192.168.1.5"):
        with pytest.raises(app_mod.BindError):
            app_mod.check_bind(bad)
    with pytest.raises(app_mod.BindError):
        app_mod.serve(fake=True, host="0.0.0.0")
    with pytest.raises(app_mod.BindError):
        app_mod.serve(fake=True, port=9999)


def test_fake_app_serves_shell() -> None:
    client = TestClient(app_mod.create_app(fake=True), base_url="http://127.0.0.1:8780")
    r = client.get("/")
    assert r.status_code == 200 and "<html" in r.text  # the UI page replaced the scaffold shell
    assert client.get("/api/v1/health").json()["fake"] is True


def test_untrusted_host_rejected() -> None:
    client = TestClient(app_mod.create_app(fake=True), base_url="http://evil.example")
    assert client.get("/").status_code == 400


def test_cli_commands_are_wired(capsys: pytest.CaptureFixture[str]) -> None:
    """The scaffold stubs were replaced by real commands (owner A); behaviour is tested in tests/core."""
    parser = cli.build_parser()
    for argv in (["serve"], ["doctor", "--llm"], ["open"], ["ingest", "x", "--scan"], ["kill", "on"]):
        args = parser.parse_args(argv)
        assert args.func.__name__ != "_not_implemented"


PLATFORMS = [("linux", "x86_64"), ("darwin", "arm64"), ("darwin", "x86_64")]


@pytest.mark.parametrize(("plat", "machine"), PLATFORMS)
def test_platform_mock_smoke(plat: str, machine: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Contracts and fakes import and run with sys.platform/platform.machine mocked (no native deps)."""
    monkeypatch.setattr(sys, "platform", plat)
    monkeypatch.setattr(platform, "machine", lambda: machine)
    from personal_assistant.contracts import fakes
    from personal_assistant.contracts.tools import ToolSpec

    assert fakes.fake_services() is not None
    assert ToolSpec.model_fields["platforms"].default == frozenset({"linux", "darwin"})
    assert cli.build_parser().parse_args(["models", "list"]).action == "list"  # B implemented `models`
