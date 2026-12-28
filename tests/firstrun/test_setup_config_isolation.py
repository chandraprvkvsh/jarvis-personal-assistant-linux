# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
"""Real-install defect D1: `pa setup` wrote the user's live ~/.config/personal-assistant/llm.env although the
install ran with its own XDG_CONFIG_HOME. With HOME and every XDG folder in different places, no setup step and no
service/unit writer may create or change anything under HOME: every write lands under the XDG folders."""

from __future__ import annotations

import ast
import os
from pathlib import Path

from personal_assistant import paths
from personal_assistant.firstrun import files, steps
from personal_assistant.firstrun.wizard import run_wizard
from personal_assistant.packaging import service as pa_service
from personal_assistant.voice.native import service as voice_service

from .helpers import CANARY, HTTPS_URL, make_ui

SRC = Path(paths.__file__).resolve().parent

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


def _tree(root: Path) -> dict[str, int]:
    return {str(p): p.lstat().st_mtime_ns for p in root.rglob("*")}


def test_full_setup_writes_nothing_under_home(deps, sandbox):
    home = Path(os.environ["HOME"])
    before = _tree(home)
    deps.env["MY_KEY"] = CANARY
    deps.voice_installed = lambda: True
    ui, _p, out = make_ui(FULL)
    assert run_wizard(ui, deps).exit_code == 0, out.getvalue()
    assert _tree(home) == before, sorted(set(_tree(home)) - set(before))
    assert files.llm_env_path().is_relative_to(Path(os.environ["XDG_CONFIG_HOME"]))
    assert files.llm_env_path().is_file()


def test_unit_dirs_follow_xdg_config_home(sandbox):
    xdg = Path(os.environ["XDG_CONFIG_HOME"])
    assert steps.unit_dir() == xdg / "systemd" / "user"
    assert paths.user_config_home() == xdg
    assert pa_service.make_plan(platform="linux").target.is_relative_to(xdg)
    assert voice_service.make_plan(platform="linux").target.is_relative_to(xdg)


def test_service_write_stays_in_the_sandboxed_config(sandbox):
    home = Path(os.environ["HOME"])
    before = _tree(home)
    plan = pa_service.make_plan(platform="linux", exec_start="/opt/pa/bin/pa")
    pa_service.install(plan, write=True, enable=False, runner=lambda argv: 0)
    assert plan.target.is_file() and _tree(home) == before


# Source scan: a hard-coded "~/.config" in a writer is how D1 happened. The only places allowed to spell ".config" are
# the one XDG-aware helper and read-only detection/deny lists (each listed with its reason).
ALLOWED = {
    "paths.py": "user_config_home(): the XDG_CONFIG_HOME-aware helper itself",
    "appshell/desktop.py": "_xdg('XDG_CONFIG_HOME', '.config'): XDG-aware, absolute values only",
    "adapters/tracefence.py": "deny list of paths a model tool may never read",
    "voice/native/wake.py": "read-only detection of another tool's config (wake-phrase collision)",
    "console/supervisor.py": "child env: XDG_CONFIG_HOME from the child's own env first, read only",
    "services/smoke.py": "the services smoke test's own sandbox HOME (XDG_CONFIG_HOME=<sandbox>/home/.config)",
    "services/catalogue.py": "config_base(): XDG-aware, absolute values only; standard library only because the "
    "installer reads the catalogue before the venv exists; test_config_base_is_the_same_rule_as_paths",
}


def test_no_other_module_hard_codes_dot_config():
    bad = []
    for f in SRC.rglob("*.py"):
        rel = f.relative_to(SRC).as_posix()
        if rel in ALLOWED:
            continue
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Constant) and node.value == ".config":
                bad.append(f"{rel}:{node.lineno}")
    assert bad == [], f"use paths.user_config_home() instead: {bad}"
