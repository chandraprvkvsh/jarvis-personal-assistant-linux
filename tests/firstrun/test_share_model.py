# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
"""D2 (a): a fresh install configured the model for the assistant only; the Planner (and Work, Vitalis) never got one,
so captures came back "saved, not structured" and reminders could not be made. The wizard now asks, once, whether to
share the same model host with them (Vitalis asked separately: health), writes their own llm.env files (0600, folders
0700) and `pa console up` keeps them in step. Never without that consent, never printing the key."""

from __future__ import annotations

import os
import stat
from pathlib import Path

from personal_assistant import paths
from personal_assistant.console.registry import Registry, Service
from personal_assistant.console.supervisor import Supervisor
from personal_assistant.firstrun import files, share_model
from personal_assistant.firstrun.wizard import STEP_IDS, run_wizard

from .helpers import CANARY, HTTPS_URL, make_ui


def cfg_root() -> Path:
    return Path(os.environ["XDG_CONFIG_HOME"])


def target(folder: str) -> Path:
    return cfg_root() / folder / "llm.env"


def model_saved():
    files.write_llm_env(HTTPS_URL, CANARY, "model-test")


def test_share_step_is_right_after_the_model_step():
    assert STEP_IDS.index("share") == STEP_IDS.index("model") + 1


def test_no_model_means_nothing_to_share(deps):
    ui, _p, out = make_ui({})
    rep = run_wizard(ui, deps, only="share")
    assert rep.results["share"].status == "skipped"
    assert not target("momentum").exists() and share_model.load_consent() == set()


def test_consent_writes_private_files_for_planner_and_work_only(deps):
    model_saved()
    ui, p, out = make_ui({"Planner and Work": "y", "Vitalis": "n"})
    rep = run_wizard(ui, deps, only="share")
    assert rep.results["share"].status == "done"
    for folder in ("momentum", "business-hub", "focus-shield"):
        f = target(folder)
        assert stat.S_IMODE(f.stat().st_mode) == 0o600, folder
        assert stat.S_IMODE(f.parent.stat().st_mode) == 0o700, folder
        text = f.read_text()
        assert (
            f"LLM_BASE_URL={HTTPS_URL}" in text
            and f"LLM_API_KEY={CANARY}" in text
            and "LLM_MODEL=model-test" in text
        )
    assert not target("vitalis").exists()
    assert share_model.load_consent() == {"planner", "work"}
    assert CANARY not in out.getvalue()
    # the question names the host and what leaves the computer (explicit consent)
    asked = " ".join(q for _k, q in p.asked)
    host = HTTPS_URL.split("/")[2]  # the helpers use a local-only name (public https is opt-in)
    assert host in out.getvalue() or host in asked


def test_saying_no_writes_nothing(deps):
    model_saved()
    ui, _p, _out = make_ui({"Planner and Work": "n", "Vitalis": "n"})
    rep = run_wizard(ui, deps, only="share")
    assert rep.results["share"].status == "skipped"
    assert not target("momentum").exists() and share_model.load_consent() == set()


def test_a_hand_made_sibling_file_is_never_overwritten(deps):
    model_saved()
    t = target("momentum")
    t.parent.mkdir(parents=True, mode=0o700)
    t.write_text("LLM_BASE_URL=http://127.0.0.1:9/v1\nLLM_MODEL=mine\n")
    t.chmod(0o600)
    ui, _p, out = make_ui({"Planner and Work": "y", "Vitalis": "n"})
    run_wizard(ui, deps, only="share")
    assert "LLM_MODEL=mine" in t.read_text()
    assert "own model settings" in out.getvalue()


def test_a_symlinked_target_is_refused(deps, tmp_path):
    model_saved()
    elsewhere = tmp_path / "elsewhere.env"
    elsewhere.write_text("")
    t = target("momentum")
    t.parent.mkdir(parents=True, mode=0o700)
    t.symlink_to(elsewhere)
    res = share_model.write_for("planner", cfg_root())
    assert res == "refused" and elsewhere.read_text() == ""


def _sup(tmp_path, svc_id="planner"):
    svc = Service(svc_id, "x", "core", ("true", "{port}"), None, 29700)
    return Supervisor(Registry({svc_id: svc}), root=tmp_path / "console", kill_switch=lambda: False), svc


def test_console_start_syncs_only_with_consent_and_follows_a_new_key(deps, tmp_path, monkeypatch):
    model_saved()
    sup, svc = _sup(tmp_path)
    env = sup._env(svc, 29700)
    root = Path(env.get("XDG_CONFIG_HOME") or Path(env["HOME"]) / ".config")
    assert share_model.sync_for_service("planner", root) == "no-consent"
    assert not (root / "momentum" / "llm.env").exists()
    share_model.save_consent({"planner"})
    assert share_model.sync_for_service("planner", root) == "shared"
    assert f"LLM_API_KEY={CANARY}" in (root / "momentum" / "llm.env").read_text()
    files.write_llm_env(HTTPS_URL, "new-key-123", "model-test")  # owner rotated the key: the copy follows
    assert share_model.sync_for_service("planner", root) == "shared"
    assert "LLM_API_KEY=new-key-123" in (root / "momentum" / "llm.env").read_text()
    # a different HOST needs a new consent (a local-only name, a public https host is refused since)
    files.write_llm_env("https://other.lan/v1", "k", "m")
    assert share_model.sync_for_service("planner", root) == "host-changed"
    assert "LLM_API_KEY=new-key-123" in (root / "momentum" / "llm.env").read_text()


def test_spawn_calls_the_sync_for_the_child_config_root(deps, tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(
        share_model, "sync_for_service", lambda sid, root: seen.append((sid, root)) or "shared"
    )
    sup, svc = _sup(tmp_path)
    sup._share_model(svc, {"HOME": str(tmp_path / "h"), "XDG_CONFIG_HOME": str(tmp_path / "cfgx")})
    assert seen == [("planner", tmp_path / "cfgx")]
    sup._share_model(svc, {"HOME": str(tmp_path / "h")})
    assert seen[-1] == ("planner", tmp_path / "h" / ".config")


def test_the_consent_file_holds_no_key_and_is_private(deps):
    model_saved()
    share_model.save_consent({"planner", "vitalis"})
    p = share_model.consent_path()
    assert stat.S_IMODE(p.stat().st_mode) == 0o600
    assert CANARY not in p.read_text() and HTTPS_URL.split("/")[2] not in p.read_text()
    assert p.is_relative_to(paths.config_dir())
