"""Item 8: the model host is local-LAN only by default. https to a public host needs `llm_allow_public_https`
(config.toml) or PA_LLM_ALLOW_PUBLIC_HTTPS=1; plain http stays loopback/private-LAN only either way."""

from __future__ import annotations

from pathlib import Path

import pytest

from personal_assistant import config, paths
from personal_assistant.llm_url import LLMURLRefused, allow_public_https, check_llm_endpoint

PUBLIC_HTTPS = [
    "https://models.example.com/v1",
    "https://8.8.8.8/v1",
    "https://localhost.evil.com/v1",
    "https://tunnel.example.org/v1",
]
LOCAL_HTTPS = [
    ("https://192.168.1.20/v1", "https"),
    ("https://10.0.0.5:8443/v1", "https"),
    ("https://127.0.0.1:8443/v1", "https"),
    ("https://localhost/v1", "https"),
    ("https://[fd12:3456::7]/v1", "https"),
    ("https://qwen.local/v1", "https"),  # mDNS (RFC 6762): link-local by definition
    ("https://box.home.arpa/v1", "https"),  # RFC 8375 home network
    ("https://gpu.lan/v1", "https"),
    ("https://model.internal/v1", "https"),
]


@pytest.fixture(autouse=True)
def _default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PA_LLM_ALLOW_PUBLIC_HTTPS", raising=False)


@pytest.mark.parametrize("url", PUBLIC_HTTPS)
def test_public_https_is_refused_by_default_with_a_clear_message(url: str) -> None:
    assert allow_public_https() is False
    with pytest.raises(LLMURLRefused) as e:
        check_llm_endpoint(url)
    msg = str(e.value)
    assert "llm_allow_public_https" in msg and "local" in msg.lower()
    assert "example" not in msg and "8.8.8.8" not in msg  # never echoes the URL


@pytest.mark.parametrize(("url", "kind"), LOCAL_HTTPS)
def test_https_to_a_local_or_private_host_stays_allowed(url: str, kind: str) -> None:
    assert check_llm_endpoint(url) == kind


@pytest.mark.parametrize("url", PUBLIC_HTTPS)
def test_opt_in_by_env_allows_public_https(url: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PA_LLM_ALLOW_PUBLIC_HTTPS", "1")
    assert check_llm_endpoint(url) == "https"


def test_opt_in_by_config_toml(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    d = paths.config_dir()
    d.mkdir(parents=True)
    (d / "config.toml").write_text("llm_allow_public_https = false\n")
    assert allow_public_https() is False
    (d / "config.toml").write_text("llm_allow_public_https = true\n")
    assert allow_public_https() is True
    assert check_llm_endpoint("https://models.example.com/v1") == "https"
    (d / "config.toml").write_text('llm_allow_public_https = "yes"\n')  # only a real boolean true counts
    assert allow_public_https() is False


def test_opt_in_never_relaxes_plain_http(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PA_LLM_ALLOW_PUBLIC_HTTPS", "1")
    for bad in ("http://example.com/v1", "http://8.8.8.8/v1", "http://qwen.local/v1"):
        with pytest.raises(LLMURLRefused):
            check_llm_endpoint(bad)
    assert check_llm_endpoint("http://192.168.1.20:8000/v1") == "lan"


def test_load_llm_config_refuses_public_https_by_default() -> None:
    with pytest.raises(config.ConfigError, match="llm_allow_public_https"):
        config.load_llm_config({"LLM_BASE_URL": "https://example.com/v1"})
    assert config.load_llm_config({"LLM_BASE_URL": "http://192.168.1.9:8000/v1"}) is not None
