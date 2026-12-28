# mypy: allow-untyped-defs, allow-incomplete-defs, allow-untyped-calls, no-check-untyped-defs
"""Helpers for the first-run tests: a prompter that answers by keyword and a fake model probe. No network, no mic."""

from __future__ import annotations

import io

from personal_assistant.firstrun import deps as fdeps
from personal_assistant.firstrun.ui import UI

CANARY = "zz-CANARY-7f3a9c1e5d2b4a68"
HTTPS_URL = "https://models.lan/v1"  # local-only name: public https is opt-in


class KeywordPrompter:
    """answers: {substring of the prompt: reply | [replies] | Exception}. An unmatched prompt fails the test, so a step
    that asks something unexpected (or asks again after it was already done) is caught."""

    def __init__(self, answers=None, interactive=True):
        self.interactive = interactive
        self.answers = {k: (list(v) if isinstance(v, list) else v) for k, v in (answers or {}).items()}
        self.asked: list[tuple[str, str]] = []  # (kind, prompt)

    def _reply(self, kind, prompt):
        self.asked.append((kind, prompt))
        for key, val in self.answers.items():
            if key in prompt:
                if isinstance(val, list):
                    val = val.pop(0) if len(val) > 1 else val[0]
                if isinstance(val, BaseException):
                    raise val
                return val
        raise AssertionError(f"unexpected prompt: {prompt!r}")

    def ask(self, prompt):
        return self._reply("ask", prompt)

    def ask_secret(self, prompt):
        return self._reply("secret", prompt)

    def kinds(self):
        return [k for k, _ in self.asked]


class FakeProbe:
    def __init__(self, ok=True, models=("model-test",), detail="reachable"):
        self.ok, self.models, self.detail = ok, list(models), detail
        self.pings: list[tuple[str, str, str]] = []

    def list_models(self, url, key):
        return list(self.models)

    def ping(self, url, key, model):
        self.pings.append((url, key, model))
        return fdeps.ProbeResult(self.ok, self.detail)


def make_ui(answers=None, *, interactive=True, yes=False):
    out = io.StringIO()
    p = KeywordPrompter(answers, interactive=interactive)
    return UI(p, out, yes=yes), p, out
