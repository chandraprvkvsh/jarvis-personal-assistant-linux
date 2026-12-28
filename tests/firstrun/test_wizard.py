# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
from __future__ import annotations

import json
import logging
import os
import stat
import subprocess
import sys

import pytest

from personal_assistant import paths
from personal_assistant.firstrun import files
from personal_assistant.firstrun.wizard import STEP_IDS, run_wizard
from personal_assistant.memory.store import SettingsStore

from .helpers import CANARY, HTTPS_URL, make_ui

FULL = {
    "Create the database": "y",
    "Model endpoint URL": HTTPS_URL,
    "Environment variable": "MY_KEY",
    "Model name": "model-test",
    "tiny test message": "y",
    "Write these settings": "y",
    "region code": "US",
    "health and relationship notes": "",
    "Voice name": "",
    "Wake phrase": "",
    "hands-free": "y",
    "voice settings": "y",
    "Planner and Work": "y",
    "Vitalis": "n",
}


def test_step_order():
    assert STEP_IDS == [
        "environment",
        "model",
        "share",
        "region",
        "login",
        "advice",
        "services",
        "voice",
        "autostart",
        "summary",
    ]


def test_full_run_then_second_run_asks_nothing(deps, capsys):
    deps.env["MY_KEY"] = CANARY
    deps.voice_installed = lambda: True
    ui, p, out = make_ui(FULL)
    rep = run_wizard(ui, deps)
    assert rep.exit_code == 0, out.getvalue()
    assert all(r.status in {"done", "already", "skipped"} for r in rep.results.values())
    snap = {
        f: f.read_bytes()
        for f in (paths.sibling_config_dir() / "llm.env", paths.config_dir() / "config.toml")
    }
    ui2, p2, out2 = make_ui({})  # a second run must not ask a single question
    rep2 = run_wizard(ui2, deps)
    assert p2.asked == [], p2.asked
    assert rep2.exit_code == 0
    assert {f: f.read_bytes() for f in snap} == snap


def test_secret_canary_never_in_output_logs_or_state(deps, caplog, capfd):
    caplog.set_level(logging.DEBUG)
    deps.env["MY_KEY"] = CANARY
    ui, p, out = make_ui(FULL | {"Environment variable": ""} | {"API key (hidden": CANARY})
    run_wizard(ui, deps)
    run_wizard(make_ui({})[0], deps)
    seen = out.getvalue() + caplog.text + capfd.readouterr().out + capfd.readouterr().err
    assert CANARY not in seen
    assert CANARY not in files.state_path().read_text()
    for f in paths.config_dir().rglob("*"):
        if (
            f.is_file() and f.name != "llm.env"
        ):  # llm.env is the one secret store (same folder under XDG_CONFIG_HOME)
            assert CANARY not in f.read_text(errors="ignore")
    db = paths.db_path().read_bytes() if paths.db_path().exists() else b""
    assert CANARY.encode() not in db


def test_non_tty_refuses_interactive_steps_and_writes_nothing(deps):
    ui, p, out = make_ui({}, interactive=False)
    rep = run_wizard(ui, deps)
    assert rep.exit_code == 2
    text = out.getvalue()
    assert "needs a terminal" in text and "pa setup --check" in text
    for sid in ("model", "region", "advice"):
        assert rep.results[sid].status == "refused"
    assert p.asked == []
    assert not (paths.sibling_config_dir() / "llm.env").exists()
    assert not (paths.config_dir() / "config.toml").exists()
    assert not paths.db_path().exists()  # the database is only created after a yes
    assert rep.results["login"].status == "done"  # print-only steps still help


def test_ctrl_c_is_resumable(deps):
    deps.env["MY_KEY"] = CANARY
    ui, p, out = make_ui(FULL | {"region code": KeyboardInterrupt()})
    rep = run_wizard(ui, deps)
    assert rep.exit_code == 130
    assert "pa setup" in out.getvalue() and "resume" in out.getvalue().lower()
    assert (paths.sibling_config_dir() / "llm.env").exists()  # step 2 survived
    assert stat.S_IMODE(files.state_path().stat().st_mode) == 0o600
    answers = dict(FULL)
    for k in (
        "Model endpoint URL",
        "Environment variable",
        "Model name",
        "tiny test message",
        "Write these settings",
    ):
        answers.pop(k)  # the model step must not be asked again
    ui2, p2, out2 = make_ui(answers)
    rep2 = run_wizard(ui2, deps)
    assert rep2.exit_code == 0, out2.getvalue()
    assert not any("Model endpoint" in x for _, x in p2.asked)
    assert rep2.results["region"].status == "done"


def test_eof_is_handled_like_ctrl_c(deps):
    from personal_assistant.firstrun.ui import Aborted

    ui, p, out = make_ui({"Create the database": Aborted()})
    assert run_wizard(ui, deps).exit_code == 130


def test_database_created_only_after_confirm(deps):
    ui, p, out = make_ui({"Create the database": "n"})
    run_wizard(ui, deps, only="environment")
    assert not paths.db_path().exists()
    ui, p, out = make_ui({"Create the database": ""})  # Enter = yes
    run_wizard(ui, deps, only="environment")
    assert paths.db_path().exists()


def test_login_step_prints_command_but_no_token(deps):
    ui, p, out = make_ui({})
    run_wizard(ui, deps, only="login")
    t = out.getvalue()
    assert "pa console window" in t and "pa open" in t
    assert not (paths.state_dir() / "login_token").exists()  # the wizard never mints a token


def test_services_lists_core_and_optional(deps):
    ui, p, out = make_ui({})
    run_wizard(ui, deps, only="services")
    t = out.getvalue()
    for core in ("planner", "vitalis", "work"):
        assert core in t
    assert "pa console up all" in t and "optional" in t.lower()


def test_voice_not_installed_degrades(deps):
    ui, p, out = make_ui({})
    rep = run_wizard(ui, deps, only="voice")
    assert rep.results["voice"].status == "skipped"
    assert "install.sh" in out.getvalue() and p.asked == []


def test_voice_settings_default_jarvis_and_never_opens_a_microphone(deps):
    deps.voice_installed = lambda: True
    before = "sounddevice" in sys.modules
    ui, p, out = make_ui({"Voice name": "", "Wake phrase": "", "hands-free": "y", "voice settings": "y"})
    run_wizard(ui, deps, only="voice")
    v = SettingsStore(deps.db_factory()).get_sync().voice
    # hold-to-talk is the default; the wake phrase is kept for later but hands-free stays OFF without a wake model
    assert (v.voice, v.wake_phrase, v.mode) == ("af_heart", "hey jarvis", "ptt")
    t = out.getvalue()
    assert "pa voice devices" in t and "pa doctor --voice" in t and "does not open the microphone" in t
    assert (
        "Hands-free wake needs a model you train; until then use the hotkey or the console mic button." in t
    )
    assert not [q for _, q in p.asked if "turn hands-free on" in q.lower()], (
        "no hands-free question without a wake model"
    )
    assert ("sounddevice" in sys.modules) == before


def test_voice_hands_free_is_offered_only_with_a_wake_model(deps, tmp_path):
    from personal_assistant.voice.native import config_cli

    deps.voice_installed = lambda: True
    model = tmp_path / "hey_jarvis.onnx"
    model.write_bytes(b"x")
    con = deps.db_factory()
    config_cli._save_native(con, {"wake_model": str(model)})
    con.commit()
    ui, p, out = make_ui({"Voice name": "", "Wake phrase": "", "hands-free": "y", "voice settings": "y"})
    run_wizard(ui, deps, only="voice")
    v = SettingsStore(deps.db_factory()).get_sync().voice
    assert (v.wake_phrase, v.mode) == ("hey jarvis", "handsfree")
    assert [q for _, q in p.asked if "turn hands-free on" in q.lower()]
    ui, p, out = make_ui(
        {"Voice name": "", "Wake phrase": "", "hands-free": "", "voice settings": "y"},
    )
    run_wizard(ui, deps, only="voice", again=True)
    assert SettingsStore(deps.db_factory()).get_sync().voice.mode == "ptt", "default answer is No"


def test_voice_rejects_unknown_voice_and_bad_phrase(deps):
    deps.voice_installed = lambda: True
    ui, p, out = make_ui(
        {
            "Voice name": ["am_michael", "af_bella"],
            "Wake phrase": ["hey", "ok jarvis"],
            "hands-free": "n",
            "voice settings": "y",
        }
    )
    run_wizard(ui, deps, only="voice")
    v = SettingsStore(deps.db_factory()).get_sync().voice
    assert (v.voice, v.wake_phrase, v.mode) == ("af_bella", "ok jarvis", "ptt")


def test_voice_wake_phrase_can_be_left_unset(deps):
    deps.voice_installed = lambda: True
    ui, p, out = make_ui({"Voice name": "", "Wake phrase": "-", "voice settings": "y"})
    run_wizard(ui, deps, only="voice")
    v = SettingsStore(deps.db_factory()).get_sync().voice
    assert (v.wake_phrase, v.mode) == (None, "ptt")


def test_autostart_prints_and_never_runs_systemctl(deps, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the wizard must never run a command")

    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(subprocess, "Popen", boom)
    monkeypatch.setattr(os, "system", boom)
    ui, p, out = make_ui({})
    rep = run_wizard(ui, deps, only="autostart")
    t = out.getvalue()
    assert "systemctl --user enable --now personal-assistant.service" in t
    assert "jarvis-console-voice.service" in t
    assert "loginctl enable-linger" in t
    assert rep.results["autostart"].status == "done"


def test_summary_lists_ready_and_not_ready_and_three_phrases(deps):
    ui, p, out = make_ui({})
    run_wizard(ui, deps, only="summary")
    t = out.getvalue()
    assert "NOT READY" in t and "model" in t.lower()
    for phrase in ("Jarvis, what's on today?", "Jarvis, log that", "Jarvis, remind me"):
        assert phrase in t


def test_state_file_is_private_and_atomic(deps):
    files.save_state({"steps": {"login": "done"}})
    p = files.state_path()
    assert stat.S_IMODE(p.stat().st_mode) == 0o600
    assert json.loads(p.read_text())["steps"] == {"login": "done"}
    p.write_text("{not json")
    assert files.load_state()["steps"] == {}  # a damaged file is a fresh start, not a crash


def test_unknown_step_name_is_an_error(deps):
    ui, p, out = make_ui({})
    with pytest.raises(ValueError):
        run_wizard(ui, deps, only="nope")
