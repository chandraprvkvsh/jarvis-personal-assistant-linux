# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
from __future__ import annotations

import pytest

from personal_assistant.console.registry import ConsoleConfigError, ConsoleError, load_registry
from personal_assistant.security.consent import CATEGORIES


def write_cfg(home, text: str) -> None:
    d = home / "config" / "personal-assistant"
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.toml").write_text(text)


def test_defaults(sandbox):
    reg = load_registry()
    by = {s.id: s for s in reg.all()}
    assert by["planner"].argv == ("momentum", "serve", "--port", "{port}") and by["planner"].port == 8765
    assert by["vitalis"].argv == ("vitalis", "serve", "--port", "{port}") and by["vitalis"].port == 8766
    assert by["work"].argv[:2] == ("work", "serve") and by["work"].port == 8767
    assert not by["business_hub"].enabled and by["business_hub"].port == 8767
    assert not by["focus_shield"].enabled and by["focus_shield"].port == 8768
    assert by["wellbeing"].kind == "optional" and by["wellbeing"].argv == () and by["wellbeing"].port == 28310
    assert by["searxng"].argv == () and by["searxng"].port == 28888 and by["searxng"].docker
    assert {"model-harness", "tracefence", "voicelog", "jarvis-computer-use-agent", "assistant"} <= set(by)
    assert by["vitalis"].consent_category == "health" and by["wellbeing"].consent_category == "health"
    for s in reg.all():
        assert isinstance(s.argv, tuple) and all(isinstance(a, str) for a in s.argv)  # never a shell string
        assert (
            s.risk == "low"
            and s.consent_category in CATEGORIES
            and s.kind in {"core", "optional", "tool", "desk"}
        )


def test_override(sandbox):
    write_cfg(
        sandbox,
        '[console.services.planner]\nport = 9001\nargv = ["/opt/momentum", "serve", "--port", "{port}"]\n'
        "[console.services.business_hub]\nenabled = true\n"
        '[console.services.wellbeing]\nargv = ["/opt/start-wellbeing"]\nport_fixed = true\n'
        '[console.services.mytool]\ntitle = "My tool"\nargv = ["mytool", "run"]\n',
    )
    by = {s.id: s for s in load_registry().all()}
    assert by["planner"].port == 9001 and by["planner"].argv[0] == "/opt/momentum"
    assert by["business_hub"].enabled and by["wellbeing"].argv == ("/opt/start-wellbeing",)
    assert by["mytool"].kind == "tool" and by["mytool"].port is None


@pytest.mark.parametrize(
    ("toml", "needle"),
    [
        ('[console.services.planner]\nargv = "momentum serve"\n', "not a shell string"),
        ('[console.services.planner]\nargv = ["bash", "-c", "x"]\n', "shell"),
        ("[console.services.planner]\nargv = []\n", "argv"),
        ("[console.services.planner]\nport = 80\n", "1024 to 65535"),
        ('[console.services.planner]\nport = "8765"\n', "port"),
        ('[console.services.planner]\nenabled = "yes"\n', "true or false"),
        ('[console.services.planner]\nexec = "x"\n', "unknown key"),
        ('[console.services.planner]\nconsent_category = "secrets"\n', "consent_category"),
        ('[console.services.planner]\nhealth = "no-slash"\n', "health"),
        ("[console.services.newone]\nport = 9100\n", "needs both title and argv"),
        ('[console.services."../x"]\ntitle = "x"\nargv = ["x"]\n', "not a valid service id"),
        ("[console.services]\nplanner = 3\n", "must be a table"),
        ("[console]\nservices = 3\n", "must be a table"),
        ("[console.services.planner\n", "not valid TOML"),
        ('[console.services.t]\ntitle = "t"\nargv = ["t", "{port}"]\n', "no port"),
    ],
)
def test_invalid_config_one_line(sandbox, toml, needle):
    write_cfg(sandbox, toml)
    with pytest.raises(ConsoleConfigError) as e:
        load_registry()
    msg = str(e.value)
    assert "\n" not in msg and needle in msg


@pytest.mark.parametrize(
    "bad", ["../x", "a;b", "x" * 500, "a b", "$(id)", "", "A", "-rf", "a/b", "a\nb", "\x00"]
)
def test_hostile_ids_rejected(sandbox, bad):
    with pytest.raises(ConsoleError):
        load_registry().get(bad)


def test_unknown_id(sandbox):
    with pytest.raises(ConsoleError, match="unknown service"):
        load_registry().get("nope")
