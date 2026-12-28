# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Jarvis's own SearXNG (127.0.0.1:28888) first; the legacy shared instance only when the own one is absent; a
setting (PA_PORT_SEARXNG or [ports] searxng) always wins. No search query is sent to find out: only GET /healthz."""

from __future__ import annotations

import pytest

from personal_assistant import ports
from personal_assistant.adapters.web_search import SearxClient


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.delenv("PA_PORT_SEARXNG", raising=False)
    ports._PROBED.pop("searxng", None)


def test_own_instance_first():
    assert ports.searxng_port(probe=lambda p: True) == (ports.SEARXNG_OWN_PORT, "found answering")
    assert ports.SEARXNG_OWN_PORT == 28888


def test_legacy_only_when_own_is_absent():
    legacy = ports.LEGACY_SEARXNG_PORT  # 8888, Project Wellbeing's; DEFAULT_PORTS["searxng"] is the own 28888
    assert legacy == 8888 and ports.DEFAULT_PORTS["searxng"] == ports.SEARXNG_OWN_PORT
    assert ports.searxng_port(probe=lambda p: p == legacy) == (legacy, "found answering")


def test_nothing_answering_defaults_to_own():
    assert ports.searxng_port(probe=lambda p: False)[0] == ports.SEARXNG_OWN_PORT
    assert ports.searxng_url() == "http://127.0.0.1:28888"  # under tests: never probed, the own instance
    assert ports.port("searxng") == ports.DEFAULT_PORTS["searxng"]  # the console/sibling table is unchanged
    assert SearxClient().base_url == "http://127.0.0.1:28888"


def test_setting_wins(monkeypatch):
    monkeypatch.setenv("PA_PORT_SEARXNG", "29077")
    assert ports.searxng_port(probe=lambda p: True) == (29077, "setting")
    assert SearxClient().base_url == "http://127.0.0.1:29077"


def test_base_url_is_read_at_call_time(monkeypatch):
    c = SearxClient()
    monkeypatch.setenv("PA_PORT_SEARXNG", "29078")
    assert c.base_url == "http://127.0.0.1:29078"
