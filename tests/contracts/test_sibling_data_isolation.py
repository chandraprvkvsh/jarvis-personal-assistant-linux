"""Sibling data paths follow the configured data root (privacy).

The voice-loop test ran a sandboxed server with XDG_DATA_HOME pointing at a scratch folder and still read the user's
real planner DB: `paths.sibling_data_dir` used `~/.local/share/<app>` whatever XDG_DATA_HOME said. Every sibling path
now derives, at call time, from a per-app override (PA_PLANNER_DATA ...), else XDG_DATA_HOME, else $HOME/.local/share,
and a path under the account's real home is announced once (outside tests) when the process is sandboxed."""

from __future__ import annotations

import logging
import os
import pwd
from pathlib import Path

import pytest

from personal_assistant import paths
from personal_assistant.adapters import base

REAL_HOME = Path(pwd.getpwuid(os.getuid()).pw_dir).resolve()
APPS = ("momentum", "vitalis", "business_hub", "focus_shield", "wellbeing")


def _cfg_paths() -> list[Path]:
    out: list[Path] = []
    for name in APPS:
        c = base.SourceCfg.default(name)
        out += [p for p in (c.db, c.token_file, c.write_token_file) if p is not None]
    return out


@pytest.fixture
def clean_env(monkeypatch):
    for k in list(os.environ):
        if k.startswith("XDG_") or (k.startswith("PA_") and k.endswith("_DATA")):
            monkeypatch.delenv(k, raising=False)
    return monkeypatch


def test_home_in_tmp_no_path_under_the_real_home(tmp_path, clean_env):
    clean_env.setenv("HOME", str(tmp_path))
    for p in _cfg_paths():
        assert not p.resolve().is_relative_to(REAL_HOME) or tmp_path.resolve().is_relative_to(REAL_HOME)
        assert p.is_relative_to(tmp_path), p


def test_xdg_data_home_is_honoured(tmp_path, clean_env):
    clean_env.setenv("HOME", str(tmp_path / "h"))
    clean_env.setenv("XDG_DATA_HOME", str(tmp_path / "x"))
    assert paths.sibling_data_dir("momentum") == tmp_path / "x" / "momentum"
    for p in _cfg_paths():
        assert p.is_relative_to(tmp_path / "x"), p


def test_relative_xdg_data_home_is_ignored(tmp_path, clean_env):
    clean_env.setenv("HOME", str(tmp_path))
    clean_env.setenv("XDG_DATA_HOME", "relative/dir")  # the XDG spec: relative values are invalid
    assert paths.sibling_data_dir("vitalis") == tmp_path / ".local" / "share" / "vitalis"


@pytest.mark.parametrize(
    ("env", "folder"),
    [
        ("PA_PLANNER_DATA", "momentum"),
        ("PA_VITALIS_DATA", "vitalis"),
        ("PA_WORK_DATA", "business-hub"),
        ("PA_FOCUS_DATA", "focus-shield"),
        ("PA_WELLBEING_DATA", "project-wellbeing"),
        ("PA_MOMENTUM_DATA", "momentum"),
        ("PA_BUSINESS_HUB_DATA", "business-hub"),
    ],
)
def test_per_app_override(tmp_path, clean_env, env, folder):
    clean_env.setenv("HOME", str(tmp_path / "h"))
    clean_env.setenv(env, str(tmp_path / "o"))
    assert paths.sibling_data_dir(folder) == tmp_path / "o"


def test_resolution_is_at_call_time(tmp_path, clean_env):
    clean_env.setenv("HOME", str(tmp_path / "a"))
    first = paths.sibling_data_dir("momentum")
    clean_env.setenv("HOME", str(tmp_path / "b"))
    assert paths.sibling_data_dir("momentum") != first


def test_real_home_notice_once_outside_tests(tmp_path, clean_env, caplog):
    caplog.set_level(logging.WARNING, logger="personal_assistant.paths")
    real = tmp_path / "realhome"
    clean_env.setattr(paths, "_real_home", lambda: real)
    clean_env.setenv("HOME", str(real))
    clean_env.setenv("XDG_STATE_HOME", str(tmp_path / "sandbox-state"))  # sandboxed state: the leak shape
    clean_env.setattr(paths, "_in_tests", lambda: False)
    paths._NOTICED.clear()
    paths.sibling_data_dir("momentum")
    paths.sibling_data_dir("momentum")
    lines = [r.getMessage() for r in caplog.records if "real home" in r.getMessage()]
    assert len(lines) == 1 and "momentum" in lines[0] and "PA_PLANNER_DATA" in lines[0]


def test_no_notice_for_a_normal_install(tmp_path, clean_env, caplog):
    caplog.set_level(logging.WARNING, logger="personal_assistant.paths")
    real = tmp_path / "realhome"
    clean_env.setattr(paths, "_real_home", lambda: real)
    clean_env.setenv("HOME", str(real))
    clean_env.setattr(paths, "_in_tests", lambda: False)
    paths._NOTICED.clear()
    paths.sibling_data_dir("momentum")
    assert not [r for r in caplog.records if "real home" in r.getMessage()]
