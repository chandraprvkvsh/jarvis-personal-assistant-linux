# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, allow-untyped-decorators, no-check-untyped-defs
"""Failures heard on a laptop."""

from __future__ import annotations

import pytest

from personal_assistant.agent import router
from personal_assistant.agent.websearch_auto import intent_for
from personal_assistant.voice.speak.command_fuzz import repair_command


@pytest.mark.parametrize(
    "said",
    [
        "What should I work on first and why?",
        "I only have two hours today. What should I work on first and why?",
        "which one should I work on next and why",
        "why should I work on the pitch deck first",
    ],
)
def test_what_to_work_on_is_not_the_state_of_the_work_app(said):
    assert getattr(router.route(said), "tool", None) != "console.status"


@pytest.mark.parametrize(
    "said", ["why is work down", "why is the work app not running", "why did vitalis stop"]
)
def test_why_an_app_is_down_still_reads_its_state(said):
    assert router.route(said).tool == "console.status"


def test_atta_task_is_add_a_task():
    assert repair_command("Atta task to fix the login bug.") == "Add a task to fix the login bug."
    assert repair_command("atta is flour in Hindi") == "atta is flour in Hindi"


@pytest.mark.parametrize(
    "said",
    [
        "explain in detail how a transistor works",
        "Explain in detail how a transistor works.",
        "explain how a transistor works",
    ],
)
def test_an_explanation_is_searched_by_its_topic(said):
    assert intent_for(said).query == "how a transistor works"


def test_the_app_launcher_is_never_taken_for_the_desktop_tool(tmp_path, monkeypatch):
    """`pa switchover` installs ~/.local/bin/jarvis: with it on PATH, desktop.run became callable by the model."""
    from personal_assistant.adapters.jarvis import JarvisAdapter, find_binary
    from personal_assistant.tools.definitions import build_registry

    exe = tmp_path / "jarvis"
    exe.write_text("#!/bin/sh\n# managed-by: pa switchover (the one Jarvis launcher)\nexec pa app\n")
    exe.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert find_binary() is None and not JarvisAdapter().available()
    assert not build_registry().get("desktop.run").spec.model_callable
    exe.write_text("#!/bin/sh\nexec jarvis-computer-use-agent\n")
    assert find_binary() == str(exe)
