"""Prompting and output. Every line written goes through one scrubber that removes registered secrets."""

from __future__ import annotations

import getpass
import sys
from typing import Protocol, TextIO


class Aborted(Exception):
    """End of input or Ctrl-C while asking: the wizard saves its progress and stops."""


class Prompter(Protocol):
    interactive: bool

    def ask(self, prompt: str) -> str: ...

    def ask_secret(self, prompt: str) -> str: ...


class TerminalPrompter:
    def __init__(self) -> None:
        self.interactive = bool(sys.stdin.isatty() and sys.stdout.isatty())

    def ask(self, prompt: str) -> str:
        try:
            return input(prompt)
        except EOFError:
            raise Aborted from None

    def ask_secret(self, prompt: str) -> str:
        try:
            return getpass.getpass(prompt)
        except EOFError:
            raise Aborted from None


class UI:
    def __init__(self, prompter: Prompter, out: TextIO | None = None, *, yes: bool = False) -> None:
        self.prompter = prompter
        self.out = out if out is not None else sys.stdout
        self.yes = (
            yes  # accepts only the harmless "go ahead?" prompts that opt in; never consent, never typed input
        )
        self._secrets: set[str] = set()

    @property
    def interactive(self) -> bool:
        return bool(self.prompter.interactive)

    def add_secret(self, value: str) -> None:
        if value:
            self._secrets.add(value)

    def scrub(self, text: str) -> str:
        for s in sorted(self._secrets, key=len, reverse=True):
            text = text.replace(s, "[hidden]")
        return text

    def say(self, text: str = "") -> None:
        self.out.write(self.scrub(text) + "\n")
        self.out.flush()

    def ask(self, prompt: str) -> str:
        return self.prompter.ask(self.scrub(prompt)).strip()

    def ask_secret(self, prompt: str) -> str:
        value = self.prompter.ask_secret(prompt).strip()
        self.add_secret(value)
        return value

    def confirm(self, prompt: str, *, default: bool, allow_yes_flag: bool = False) -> bool:
        """y/n question; Enter takes the default. `--yes` answers it only where allow_yes_flag is set."""
        if allow_yes_flag and self.yes:
            self.say(f"{prompt}yes (--yes)")
            return True
        hint = "[Y/n] " if default else "[y/N] "
        ans = self.ask(f"{prompt} {hint}").lower()
        if not ans:
            return default
        return ans in {"y", "yes"}
