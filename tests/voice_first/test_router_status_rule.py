"""The console router answers "status of my services" (and Hinglish) with console.status all, in rules only."""

from __future__ import annotations

import pytest

from personal_assistant.agent import router


def _tool(text: str) -> tuple[str | None, dict | None]:
    r = router.route(text)
    return (getattr(r, "tool", None), getattr(r, "args", None)) if r is not None else (None, None)


@pytest.mark.parametrize(
    "text",
    [
        "status of my services",
        "Status of my services?",
        "what's the status of my services",
        "what is the status of the services",
        "status of my apps",
        "status of the tools",
        "status of all services",
        "status of all of my services",
        "is everything running",
        "kya sab chal raha hai",
        "what's running",
    ],
)
def test_status_of_everything(text: str) -> None:
    assert _tool(text) == ("console.status", {"service": "all"})


@pytest.mark.parametrize(
    "text",
    [
        "status of my tasks",
        "what is the status of the invoice",
        "status of my order with amazon",
        "my services are great",
    ],
)
def test_other_status_questions_are_not_all_services(text: str) -> None:
    assert _tool(text) != ("console.status", {"service": "all"})
