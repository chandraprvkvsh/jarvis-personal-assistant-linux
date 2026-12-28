"""Calm wording: words the digest and nudges must never use (no shame, no pressure, no streaks).

Templates are checked by a lint test; text that comes from elsewhere (ritual prompts, pipeline lines) is checked here at
run time and dropped when it would put pressure on the user.
"""

from __future__ import annotations

import re

BANNED = (
    r"overdue", r"you failed", r"\bfail\w*", r"streak", r"behind", r"missed", r"\blate\b", r"slack\w*", r"lazy",
    r"catch up", r"should have", r"forgot\w*", r"guilt\w*", r"falling", r"shame\w*", r"don't break", r"keep it up",
)  # fmt: skip
_RX = re.compile("|".join(BANNED), re.I)


def is_calm(text: str) -> bool:
    return _RX.search(text) is None
