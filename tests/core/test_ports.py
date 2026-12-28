"""Sibling ports are one table, overridable by env or config.toml; the defaults must never drift."""

import pytest

from personal_assistant import ports
from personal_assistant.adapters.base import DEFAULTS, SourceCfg, source_cfgs

EXPECTED = {
    "momentum": 8765,
    "vitalis": 8766,
    "business_hub": 8767,
    "focus_shield": 8768,
    "wellbeing": 28310,
    "searxng": 28888,  # Jarvis's own SearXNG; the shared 8888 one is only a fallback (ports.searxng_endpoint)
    "daybook": 8769,
}


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    for name in EXPECTED:
        monkeypatch.delenv(f"PA_PORT_{name.upper()}", raising=False)
    return tmp_path


def test_default_table_is_unchanged():
    assert dict(ports.DEFAULT_PORTS) == EXPECTED
    # with nothing set, Focus Shield is looked for in the Work app (8767); 8768 stays the legacy table value
    assert {n: ports.port(n) for n in EXPECTED} == {**EXPECTED, "focus_shield": 8767}
    assert {n: p for n, (_f, p) in DEFAULTS.items()} == {k: v for k, v in EXPECTED.items() if k != "searxng"}


def test_default_links_are_the_old_literals():
    assert ports.link("momentum") == "http://127.0.0.1:8765/"
    assert ports.link("vitalis") == "http://127.0.0.1:8766/"
    assert ports.link("business_hub") == "http://127.0.0.1:8767/"
    assert ports.link("focus_shield") == "http://127.0.0.1:8767/"  # the Work app
    assert ports.link("wellbeing") == "http://127.0.0.1:28310/"
    assert ports.link("momentum", "capture") == "http://127.0.0.1:8765/capture"
    assert ports.base_url("searxng") == "http://127.0.0.1:28888"
    assert ports.LEGACY_SEARXNG_PORT == 8888
    assert SourceCfg.default("momentum").url == "http://127.0.0.1:8765"


def test_env_overrides_and_bad_values_fall_back(monkeypatch):
    monkeypatch.setenv("PA_PORT_MOMENTUM", "9001")
    assert ports.port("momentum") == 9001
    assert ports.link("momentum") == "http://127.0.0.1:9001/"
    assert SourceCfg.default("momentum").url == "http://127.0.0.1:9001"
    for bad in ("0", "65536", "-1", "abc", "", "80 80"):
        monkeypatch.setenv("PA_PORT_VITALIS", bad)
        assert ports.port("vitalis") == 8766


def test_config_toml_table_and_env_wins(home, monkeypatch):
    from personal_assistant import paths

    cfg = paths.config_dir()
    cfg.mkdir(parents=True, exist_ok=True)
    (cfg / "config.toml").write_text(
        "[ports]\nvitalis = 9100\nfocus_shield = 99999\nbogus = 1\nmomentum = true\n"
    )
    assert ports.port("vitalis") == 9100
    assert (
        ports.port("focus_shield") == 8767
    )  # out of range ignored: discovery default, the Work app (12b F5)
    assert ports.port("momentum") == 8765  # not an int ignored
    monkeypatch.setenv("PA_PORT_VITALIS", "9200")
    assert ports.port("vitalis") == 9200
    assert source_cfgs()["vitalis"].url == "http://127.0.0.1:9200"


def test_unknown_name_is_an_error():
    with pytest.raises(KeyError):
        ports.port("nope")
