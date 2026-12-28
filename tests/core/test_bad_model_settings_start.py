# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
"""model settings that cannot be used must not keep Jarvis from starting.

Seen on the installed app: with a damaged llm.env the assistant exited at start with a traceback, jarvis.service
restarted it in a loop, and the window had nothing to show: the settings page, where the user fixes the model, was
unreachable. Now it starts without a model, says why in chat, and never talks to the refused endpoint."""

from __future__ import annotations

import pytest

from personal_assistant import config, paths
from personal_assistant.agent import services
from personal_assistant.agent.services import build_runtime

from .helpers import collect

pytestmark = pytest.mark.anyio


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    for k in ("LLM_BASE_URL", "LLM_MODEL", "LLM_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(
        services, "load_llm_config", config.load_llm_config
    )  # the real loader (conftest stubs it)
    p = paths.llm_env_candidates()[-1]
    p.parent.mkdir(parents=True, exist_ok=True)

    def write(text: str, mode: int = 0o600):
        p.write_text(text)
        p.chmod(mode)
        return p

    return write


@pytest.mark.parametrize(
    ("body", "mode", "why"),
    [
        ("LLM_BASE_URL=not a url\nLLM_MODEL=m\n", 0o600, "not valid"),
        (
            "LLM_BASE_URL=http://203.0.113.9:8000/v1\nLLM_MODEL=m\n",
            0o600,
            "LLM_BASE_URL",
        ),  # plain http, public
        ("LLM_BASE_URL=http://127.0.0.1:9/v1\nLLM_MODEL=m\n", 0o644, "0600"),
    ],
)
async def test_runtime_starts_without_a_model_and_chat_says_why(home, tmp_path, body, mode, why):
    home(body, mode)
    rt = build_runtime(db_path=tmp_path / "a.db")
    assert rt.assistant.llm is None and why in rt.assistant.model_problem
    evs = await collect(rt, "tell me something about tea")
    err = [e for e in evs if e.type == "error"][0]
    assert err.code == "no_model" and why in err.message and "Jarvis settings" in err.message
    assert (
        "203.0.113.9" not in err.message and "not a url" not in err.message
    )  # the value itself is never echoed


async def test_good_settings_are_unchanged(home, tmp_path):
    home("LLM_BASE_URL=http://127.0.0.1:9/v1\nLLM_MODEL=m\nLLM_API_KEY=k\n")
    rt = build_runtime(db_path=tmp_path / "a.db")
    assert rt.assistant.llm is not None and rt.assistant.model_problem == ""
