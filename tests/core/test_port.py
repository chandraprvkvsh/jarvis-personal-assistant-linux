"""Item 2: the assistant's own port is configurable (PA_PORT / [ports] assistant), validated, loopback only,
and every local client uses the same value. The default stays 8780."""

import asyncio
import types

import httpx
import pytest

from personal_assistant import app as app_mod
from personal_assistant import cli, paths, ports
from personal_assistant.agent import doctor, doctor_system
from personal_assistant.security import auth


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.delenv("PA_PORT", raising=False)
    return tmp_path


def write_cfg(text: str) -> None:
    d = paths.config_dir()
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.toml").write_text(text)


def test_default_is_unchanged():
    assert ports.assistant_port() == 8780 == app_mod.PORT
    assert ports.assistant_url() == "http://127.0.0.1:8780"
    assert set(ports.ASSISTANT_ORIGINS) == {"http://127.0.0.1:8780", "http://localhost:8780"}
    assert ports.assistant_port_problem() is None
    assert "assistant" not in ports.DEFAULT_PORTS  # not a sibling: the adapters' allow-list must not grow


def test_env_and_config_and_env_wins(monkeypatch):
    write_cfg("[ports]\nassistant = 9101\n")
    assert ports.assistant_port() == 9101
    monkeypatch.setenv("PA_PORT", "9202")
    assert ports.assistant_port() == 9202


@pytest.mark.parametrize("bad", ["80", "1023", "65536", "70000", "0", "-1", "abc", "8780.5", "true"])
def test_invalid_values_fall_back_and_are_reported(monkeypatch, bad):
    monkeypatch.setenv("PA_PORT", bad)
    assert ports.assistant_port() == 8780
    assert "PA_PORT" in (ports.assistant_port_problem() or "")


def test_bounds_are_inclusive(monkeypatch):
    for ok in ("1024", "65535"):
        monkeypatch.setenv("PA_PORT", ok)
        assert ports.assistant_port() == int(ok) and ports.assistant_port_problem() is None


def test_invalid_config_value_is_reported():
    write_cfg("[ports]\nassistant = 22\n")
    assert ports.assistant_port() == 8780
    assert "config.toml" in (ports.assistant_port_problem() or "")


def test_the_host_is_always_loopback(monkeypatch):
    monkeypatch.setenv("PA_PORT", "9300")
    assert ports.assistant_url() == "http://127.0.0.1:9300"
    with pytest.raises(app_mod.BindError):
        app_mod.serve(fake=True, host="0.0.0.0", port=9300)  # noqa: S104 - the refusal is the test


def test_origin_allow_lists_follow_the_port(monkeypatch):
    from personal_assistant.api import voice_approvals
    from personal_assistant.voice import ws
    from personal_assistant.web import security

    monkeypatch.setenv("PA_PORT", "9400")
    assert auth.origin_ok("http://127.0.0.1:9400") and auth.origin_ok("http://localhost:9400")
    assert not auth.origin_ok("http://127.0.0.1:8780")
    assert "http://127.0.0.1:9400" in security.ORIGINS and "http://127.0.0.1:8780" not in security.ORIGINS
    assert "http://localhost:9400" in ws.ALLOWED_ORIGINS and "http://localhost:8780" not in ws.ALLOWED_ORIGINS
    assert "http://127.0.0.1:9400" in voice_approvals.ALLOWED_ORIGINS
    assert not auth.origin_ok("http://127.0.0.1.evil.test:9400")


def test_serve_binds_the_configured_port_only(monkeypatch):
    monkeypatch.setenv("PA_PORT", "9500")
    seen = {}
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.update(kw))
    app_mod.serve(fake=True)
    assert seen["host"] == "127.0.0.1" and seen["port"] == 9500
    with pytest.raises(app_mod.BindError):
        app_mod.serve(fake=True, port=8780)  # not the configured one


def test_serve_default_is_8780(monkeypatch):
    seen = {}
    import uvicorn

    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: seen.update(kw))
    app_mod.serve(fake=True)
    assert seen["port"] == 8780


def test_open_uses_the_configured_port(monkeypatch, capsys):
    import webbrowser

    monkeypatch.setenv("PA_PORT", "9600")
    opened = []
    monkeypatch.setattr(webbrowser, "open", lambda u: opened.append(u) or True)
    assert cli._open(types.SimpleNamespace()) == 0
    assert opened and opened[0].startswith("http://127.0.0.1:9600/auth?t=")


def test_status_web_row_probes_the_configured_port(monkeypatch):
    monkeypatch.setenv("PA_PORT", "9700")
    urls = []

    def get(url, **kw):
        urls.append(url)
        return httpx.Response(200, request=httpx.Request("GET", url))

    r = doctor_system.web_service(get=get, unit=lambda: None)
    assert urls == ["http://127.0.0.1:9700/api/v1/health"]
    assert r["status"] == "ok" and "9700" in r["detail"]

    def down(url, **kw):
        raise httpx.ConnectError("x")

    r2 = doctor_system.web_service(get=down, unit=lambda: None)
    assert r2["status"] == "warn" and "127.0.0.1:9700" in r2["detail"]


def test_doctor_bind_row_shows_the_port_and_warns_on_a_bad_one(monkeypatch):
    def bind_row():
        res = asyncio.run(doctor.run_doctor(sources=False))
        return next(r for r in res if r["name"] == "Bind address")

    monkeypatch.setenv("PA_PORT", "9800")
    row = bind_row()
    assert row["status"] == "ok" and "127.0.0.1:9800" in row["detail"]
    monkeypatch.setenv("PA_PORT", "80")
    row = bind_row()
    assert row["status"] == "warn" and "PA_PORT" in row["detail"] and "8780" in row["detail"]


def test_approve_cli_and_voice_daemon_use_the_configured_origin(monkeypatch):
    from personal_assistant.notify import approve_cli

    monkeypatch.setenv("PA_PORT", "9900")
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((str(request.url), request.headers.get("origin")))
        return httpx.Response(404)

    approve_cli._http(False, transport=httpx.MockTransport(handler))
    assert seen and seen[0][0].startswith("http://127.0.0.1:9900/") and seen[0][1] == "http://127.0.0.1:9900"

    from personal_assistant.voice.native import cli as vcli

    p = cli.build_parser()
    args = p.parse_args(["voice"])
    assert args.url is None  # resolved at run time to ports.assistant_url()
    assert vcli.ports.assistant_url() == "http://127.0.0.1:9900"
