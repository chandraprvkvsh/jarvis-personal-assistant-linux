"""with jarvis.service installed the console (page, `pa console`, the console.* tools) shows and controls the
apps jarvis.service runs, instead of its own supervisor's view of the old default ports.

Found on a fresh `install-linux.sh --all` install: "what is running right now?" answered "planner refused; vitalis
refused; work refused; ... assistant refused" while every app was up under jarvis.service."""

from __future__ import annotations

import pytest

from personal_assistant.appshell import service_mode
from personal_assistant.console import Supervisor, service_bridge


def _row(name, state="running", port=None, detail="", hint="", last_error=""):
    return {"name": name, "title": name, "kind": "process", "state": state, "color": "green", "detail": detail,
            "last_error": last_error, "hint": hint, "port": port, "url": None, "pid": 1, "restarts": 0,
            "start_at_login": True}  # fmt: skip


@pytest.fixture
def svc(tmp_path, monkeypatch):
    cfg = tmp_path / "cfg"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg))
    for k in ("PA_PORT", "PA_CONSOLE_PORT_OFFSET", "JARVIS_SERVICES_FILE"):
        monkeypatch.delenv(k, raising=False)
    unit = service_mode.unit_path()
    unit.parent.mkdir(parents=True)
    unit.write_text("[Service]\nExecStart=/x/pa services run\n")
    (cfg / "jarvis").mkdir()
    (cfg / "jarvis" / "services.toml").write_text(
        "[service.voice]\nenabled = false\n[service.wellbeing]\nenabled = false\n[service.daybook]\nstart_at_login = true\n"
    )
    calls: list[dict] = []
    state = {
        "rows": [
            _row("planner", port=28601), _row("vitalis", port=28602), _row("work", port=28603),
            _row("business-hub", port=28603), _row("daybook", "restarting", 28604, detail="exited with code 1", hint="see the log"),
            _row("searxng", "failed", 28888, last_error="docker is not running"), _row("wellbeing", "stopped", 28310),
            _row("reminders"), _row("assistant", port=28610), _row("voice", "stopped"),
        ],
        "alive": True,
    }  # fmt: skip

    def fake_request(req, *, timeout=30.0):
        calls.append(req)
        if not state["alive"]:
            return None
        if req["op"] != "status":
            for r in state["rows"]:
                if r["name"] in req["names"]:
                    r["state"] = "running" if req["op"] in ("up", "restart") else "stopped"
        return {"ok": True, "op": req["op"], "names": req.get("names", []), "services": state["rows"]}

    monkeypatch.setattr(service_bridge.daemon, "request", fake_request)
    service_bridge._CACHE.clear()
    yield calls, state
    service_bridge._CACHE.clear()


def _by_id(sts):
    return {s.id: s for s in sts}


def test_status_all_is_what_jarvis_service_runs(svc, tmp_path):
    sup = Supervisor(root=tmp_path / "console")
    got = _by_id(sup.status("all"))
    for sid, port in (("planner", 28601), ("vitalis", 28602), ("work", 28603), ("business_hub", 28603),
                      ("focus_shield", 28603), ("assistant", 28610)):  # fmt: skip
        assert (got[sid].state, got[sid].port) == ("running", port), sid
        assert "jarvis.service" in got[sid].detail
    assert got["daybook"].state == "starting" and "exited with code 1" in got["daybook"].detail
    assert got["searxng"].state == "stopped" and "docker is not running" in got["searxng"].detail
    assert got["wellbeing"].state == "disabled" and "services.toml" in got["wellbeing"].detail
    assert not any(s.state == "refused" for s in got.values())
    assert got["tracefence"].state == "not installed"  # tools stay the console's own


def test_start_stop_and_open_go_to_the_manager(svc, tmp_path):
    calls, _state = svc
    sup = Supervisor(root=tmp_path / "console", kill_switch=lambda: False)
    r = sup.start("daybook")
    assert r.ok and r.status.state == "running" and {"op": "up", "names": ["daybook"]} in calls
    r = sup.stop("daybook")  # Jarvis does not need it to run: stopped through the manager
    assert r.ok and r.status.state == "stopped" and {"op": "down", "names": ["daybook"]} in calls
    assert sup.open_url("planner") == "http://127.0.0.1:28601/"
    r = sup.stop("assistant")
    assert not r.ok and "pa services" in r.message


def test_kill_switch_refuses_a_start(svc, tmp_path):
    calls, _ = svc
    sup = Supervisor(root=tmp_path / "console", kill_switch=lambda: True)
    r = sup.start("daybook")
    assert not r.ok and r.status.state == "refused" and "kill switch" in r.message
    assert not any(c["op"] == "up" for c in calls)


def test_up_and_down_all(svc, tmp_path):
    calls, state = svc
    sup = Supervisor(root=tmp_path / "console", kill_switch=lambda: False)
    res = sup.up("all")
    ups = [c for c in calls if c["op"] == "up"]
    assert ups and "daybook" in ups[-1]["names"] and "assistant" not in ups[-1]["names"]
    assert (
        "wellbeing" not in ups[-1]["names"] and "voice" not in ups[-1]["names"]
    )  # disabled in the catalogue
    assert all(r.ok for r in res)
    sup.down("all")
    downs = [c for c in calls if c["op"] == "down"]
    assert downs and "assistant" not in downs[-1]["names"] and "daybook" in downs[-1]["names"]
    # the manager stops what depends on a service, so the apps Jarvis itself needs are never in a stop request
    assert not {"planner", "vitalis"} & set(downs[-1]["names"])


def test_stopping_an_app_jarvis_needs_is_refused_because_it_would_stop_jarvis(svc, tmp_path):
    """Seen in the installed app's window: Stop on Vitalis (Jarvis settings, Services) made the manager stop Vitalis
    and everything that depends on it, which is the assistant itself. The window died and stayed dead ("stopped by
    request" is not restarted): only a terminal could bring Jarvis back."""
    calls, _state = svc
    sup = Supervisor(root=tmp_path / "console", kill_switch=lambda: False)
    for sid in ("planner", "vitalis"):
        r = sup.stop(sid)
        assert not r.ok and r.status.state == "running", sid
        assert "would stop Jarvis" in r.message and "pa services restart" in r.message, r.message
    assert not any(c["op"] == "down" for c in calls)
    res = sup.down("all")
    refused = [r for r in res if not r.ok]
    assert {r.status.id for r in refused} >= {"planner", "vitalis"}
    assert all("would stop Jarvis" in r.message for r in refused)


def test_manager_not_running_is_said_plainly(svc, tmp_path, monkeypatch):
    _calls, state = svc
    state["alive"] = False
    monkeypatch.setattr(
        service_bridge,
        "_fallback_rows",
        lambda cat: [
            _row(
                "planner",
                "stopped",
                28601,
                hint="start Jarvis's services: systemctl --user start jarvis.service",
            )
        ],
    )
    sup = Supervisor(root=tmp_path / "console", kill_switch=lambda: False)
    st = _by_id(sup.status("all"))["planner"]
    assert st.state == "stopped" and "systemctl --user start jarvis.service" in st.detail
    r = sup.start("planner")
    assert not r.ok and "systemctl --user start jarvis.service" in r.message


def test_without_the_unit_the_console_is_unchanged(svc, tmp_path):
    service_mode.unit_path().unlink()
    service_bridge._CACHE.clear()
    assert service_bridge.status_for("planner") is None and not service_bridge.covers("planner")
    assert not service_bridge.active()
    calls, _ = svc
    assert calls == []


def test_console_status_tool_summary(svc, tmp_path, monkeypatch):
    import asyncio

    from personal_assistant.tools import console as tool
    from personal_assistant.tools.base import ToolRegistry

    monkeypatch.setattr(tool, "_sup", lambda: Supervisor(root=tmp_path / "console"))
    reg = ToolRegistry()
    tool.build_console(reg)
    t = reg.get("console.status")
    res = asyncio.run(t._run(tool.Target(service="all"), None))
    assert "planner running" in res.summary and "refused" not in res.summary


def test_a_broken_override_shows_what_the_running_manager_reports(svc, tmp_path):
    """Seen live: with a damaged ~/.config/jarvis/services.toml "what is running?" said every app was stopped while
    jarvis.service kept all of them running."""
    cfg = service_mode.unit_path().parents[2] / "jarvis"
    (cfg / "services.toml").write_text("[service.assistant\nport = ")
    service_bridge._CACHE.clear()
    sts = _by_id(Supervisor(root=tmp_path / "console").status("all"))
    assert sts["planner"].state == "running" and sts["assistant"].state == "running"
    assert "services.toml" in sts["planner"].detail and "pa services doctor" in sts["planner"].detail
    assert sts["planner"].port == 28601 and sts["planner"].url == "http://127.0.0.1:28601/"
    # fixed again: the note goes away
    (cfg / "services.toml").write_text("[service.voice]\nenabled = false\n")
    service_bridge._CACHE.clear()
    assert (
        "cannot be read" not in _by_id(Supervisor(root=tmp_path / "console").status("all"))["planner"].detail
    )


def test_the_reminder_clock_is_the_units_one_never_a_second_daemon(svc, tmp_path, monkeypatch):
    """`pa console up planner` also starts the planner's companion, the reminder clock. With jarvis.service installed
    the unit already runs it: a second `momentum daemon` from the console would fire every reminder twice."""
    calls, _state = svc
    sup = Supervisor(root=tmp_path / "console", kill_switch=lambda: False)
    spawned: list[str] = []
    monkeypatch.setattr(sup, "_spawn", lambda *a, **k: spawned.append("spawn"), raising=False)
    import subprocess

    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: spawned.append("popen"))
    assert service_bridge.covers("reminders")
    res = sup.up("planner")
    assert spawned == [] and all(r.ok for r in res), [r.message for r in res]
    assert {"op": "up", "names": ["reminders"]} in calls
    st = _by_id(sup.status("all"))["reminders"]
    assert st.state == "running" and "jarvis.service" in st.detail
    sup.up("all")
    sup.down("all")
    assert spawned == []
