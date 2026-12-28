"""llm.env loader rules: regular file, 0600, no symlinks, env wins, no other llm.env is opened."""

from __future__ import annotations

import builtins
import os
from pathlib import Path

import pytest

from personal_assistant import config, paths


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    for k in ("XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_CACHE_HOME", *config.LLM_KEYS):
        monkeypatch.delenv(k, raising=False)
    return tmp_path


def _write(p: Path, text: str, mode: int = 0o600) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    p.chmod(mode)
    return p


def test_paths_are_functions_of_home(home: Path) -> None:
    assert paths.sibling_config_dir() == home / ".config" / "personal-assistant"
    assert paths.sibling_data_dir("business-hub") == home / ".local" / "share" / "business-hub"
    assert paths.db_path().name == "assistant.db"
    assert paths.models_dir().name == "models"


def test_nothing_configured(home: Path) -> None:
    assert config.load_llm_config() is None


def test_file_loaded(home: Path) -> None:
    _write(
        paths.sibling_config_dir() / "llm.env",
        'LLM_BASE_URL=http://127.0.0.1:9000/v1\nLLM_API_KEY="k"\nLLM_MODEL=m\nOTHER=1\n',
    )
    cfg = config.load_llm_config()
    assert cfg is not None and cfg.api_key == "k" and cfg.model == "m"


def test_env_wins(home: Path) -> None:
    _write(paths.sibling_config_dir() / "llm.env", "LLM_BASE_URL=http://127.0.0.1:1/v1\nLLM_MODEL=file\n")
    cfg = config.load_llm_config({"LLM_BASE_URL": "http://127.0.0.1:2/v1", "LLM_API_KEY": "e"})
    assert cfg is not None and cfg.base_url.endswith(":2/v1") and cfg.model == "file" and cfg.api_key == "e"


def test_no_expansion(home: Path) -> None:
    _write(paths.sibling_config_dir() / "llm.env", "LLM_BASE_URL=http://127.0.0.1:1/v1\nLLM_MODEL=$HOME\n")
    cfg = config.load_llm_config()
    assert cfg is not None and cfg.model == "$HOME"


@pytest.mark.parametrize("mode", [0o644, 0o640, 0o604, 0o666])
def test_loose_mode_refused(home: Path, mode: int) -> None:
    _write(paths.sibling_config_dir() / "llm.env", "LLM_BASE_URL=http://127.0.0.1:1/v1\n", mode)
    with pytest.raises(config.ConfigError):
        config.load_llm_config()


def test_symlink_refused(home: Path) -> None:
    real = _write(home / "elsewhere.env", "LLM_BASE_URL=http://127.0.0.1:1/v1\n")
    link = paths.sibling_config_dir() / "llm.env"
    link.parent.mkdir(parents=True)
    link.symlink_to(real)
    with pytest.raises(config.ConfigError):
        config.load_llm_config()


def test_directory_refused(home: Path) -> None:
    (paths.sibling_config_dir() / "llm.env").mkdir(parents=True)
    with pytest.raises(config.ConfigError):
        config.load_llm_config()


def test_plain_http_remote_refused(home: Path) -> None:
    with pytest.raises(config.ConfigError):
        config.load_llm_config({"LLM_BASE_URL": "http://example.com/v1"})
    with pytest.raises(config.ConfigError):  # public https is off by default
        config.load_llm_config({"LLM_BASE_URL": "https://example.com/v1"})
    os.environ["PA_LLM_ALLOW_PUBLIC_HTTPS"] = "1"
    try:
        assert config.load_llm_config({"LLM_BASE_URL": "https://example.com/v1"}) is not None
    finally:
        del os.environ["PA_LLM_ALLOW_PUBLIC_HTTPS"]
    assert (
        config.load_llm_config({"LLM_BASE_URL": "http://192.168.1.9:8000/v1"}) is not None
    )  # private LAN: allowed


def test_never_opens_any_other_llm_env(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    decoys = [
        _write(home / "projects" / "local-llm.env", "LLM_BASE_URL=http://127.0.0.1:7/v1\n"),
        _write(home / "projects" / "llm.env", "LLM_BASE_URL=http://127.0.0.1:7/v1\n"),
        _write(home / "llm.env", "LLM_BASE_URL=http://127.0.0.1:7/v1\n"),
        _write(Path.cwd() / ".pytest-decoy" / "llm.env", "LLM_BASE_URL=http://127.0.0.1:7/v1\n"),
    ]
    opened: list[str] = []
    real_os_open, real_open = os.open, builtins.open

    def spy_os_open(path: object, *a: object, **k: object) -> int:
        opened.append(os.fspath(path))  # type: ignore[call-overload]
        return real_os_open(path, *a, **k)  # type: ignore[arg-type]

    def spy_open(file: object, *a: object, **k: object) -> object:
        opened.append(os.fspath(file))  # type: ignore[call-overload]
        return real_open(file, *a, **k)  # type: ignore[call-overload]

    monkeypatch.setattr(os, "open", spy_os_open)
    monkeypatch.setattr(builtins, "open", spy_open)
    try:
        assert config.load_llm_config() is None  # nothing at the allowed candidates
        allowed = {str(p) for p in paths.llm_env_candidates()}
        assert set(opened) <= allowed
        assert not any(str(d) in opened for d in decoys)
    finally:
        monkeypatch.undo()
        import shutil

        shutil.rmtree(Path.cwd() / ".pytest-decoy", ignore_errors=True)
