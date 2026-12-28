"""Config loading: `export` lines, a stored key stays with its server, a rejected time zone is logged, UTF-8 config.toml."""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from personal_assistant import config, paths

FILE = "LLM_BASE_URL=http://127.0.0.1:1/v1\nLLM_API_KEY=stored\nLLM_MODEL=m\n"


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    for k in ("XDG_CONFIG_HOME", "PA_ASSISTANT_NAME", *config.LLM_KEYS):
        monkeypatch.delenv(k, raising=False)
    return tmp_path


def _store(text: str) -> None:
    p = paths.sibling_config_dir() / "llm.env"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    p.chmod(0o600)


def test_export_prefix_is_accepted(home: Path) -> None:
    _store("".join(f"export {line}\n" for line in FILE.splitlines()))
    cfg = config.load_llm_config()
    assert cfg is not None and (cfg.api_key, cfg.model) == ("stored", "m")


def test_stored_key_is_not_sent_to_another_server(home: Path, caplog: pytest.LogCaptureFixture) -> None:
    _store(FILE)
    with caplog.at_level(logging.WARNING):
        cfg = config.load_llm_config({"LLM_BASE_URL": "http://127.0.0.1:2/v1"})
    assert cfg is not None and cfg.api_key == "" and cfg.model == "m"
    assert "not used" in caplog.text and "stored" not in caplog.text


def test_stored_key_is_kept_for_the_same_server(home: Path) -> None:
    _store(FILE)
    cfg = config.load_llm_config({"LLM_BASE_URL": "http://127.0.0.1:1/v1/"})
    assert cfg is not None and cfg.api_key == "stored"


def test_unknown_time_zone_is_logged_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(config, "_profile_tz", "")
    monkeypatch.setattr(config, "_warned_tz", set())
    monkeypatch.setenv("PA_TIMEZONE", "Mars/Base")
    with caplog.at_level(logging.WARNING):
        assert str(config.user_tz()) == str(config.user_tz()) == "Asia/Kolkata"
    assert caplog.text.count("Mars/Base") == 1


def test_config_toml_is_read_as_utf8(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = paths.config_dir() / "config.toml"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes('assistant_name = "Zoë"\n'.encode())
    real = Path.read_text

    def ascii_locale(self: Path, encoding: str | None = None, errors: str | None = None) -> str:
        return real(self, encoding=encoding or "ascii", errors=errors)

    monkeypatch.setattr(Path, "read_text", ascii_locale)
    assert config.assistant_name() == "Zoë"
