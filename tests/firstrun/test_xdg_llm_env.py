"""Defect: sibling_config_dir ignored XDG_CONFIG_HOME, so `pa setup` wrote the REAL ~/.config llm.env."""

from __future__ import annotations

import stat
from pathlib import Path

import pytest

from personal_assistant import config, paths
from personal_assistant.firstrun import files
from personal_assistant.security import fsperms


@pytest.fixture
def two_roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    home, xdg = tmp_path / "w13home", tmp_path / "w13xdgconf"
    home.mkdir()
    xdg.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    for k in config.LLM_KEYS:
        monkeypatch.delenv(k, raising=False)
    return home, xdg


def test_write_llm_env_lands_under_xdg_config_home(two_roots: tuple[Path, Path]) -> None:
    home, xdg = two_roots
    p = files.write_llm_env("http://127.0.0.1:9/v1", "k", "m")
    assert p == xdg / "personal-assistant" / "llm.env"
    assert stat.S_IMODE(p.stat().st_mode) == 0o600
    assert not (home / ".config").exists()
    assert list(home.iterdir()) == []


def test_loader_reads_xdg_first_and_never_opens_the_home_file(two_roots: tuple[Path, Path]) -> None:
    home, xdg = two_roots
    real = home / ".config" / "personal-assistant" / "llm.env"
    real.parent.mkdir(parents=True)
    real.write_text("LLM_BASE_URL=http://127.0.0.1:1/v1\nLLM_MODEL=home\n")
    real.chmod(0o600)
    files.write_llm_env("http://127.0.0.1:2/v1", "", "xdgmodel")
    cfg = config.load_llm_config()
    assert cfg is not None and cfg.model == "xdgmodel"
    assert real not in paths.llm_env_candidates()


def test_relative_xdg_config_home_is_ignored(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", "relative/dir")
    assert paths.sibling_config_dir() == tmp_path / ".config" / "personal-assistant"


def test_home_fallback_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    assert paths.sibling_config_dir() == tmp_path / ".config" / "personal-assistant"


def test_private_paths_follow_xdg(two_roots: tuple[Path, Path]) -> None:
    _home, xdg = two_roots
    dirs = [p for p, is_dir in fsperms.private_paths() if is_dir]
    assert xdg / "personal-assistant" in dirs
    assert dirs.count(xdg / "personal-assistant") == 1
