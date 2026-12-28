"""Hidden characters in text the user (or a model) gives a write tool: task titles, notes, reminder titles.

the chat path stored a direction-override (U+202E) and a NUL inside a task title; the quick actions already
stripped them (console/quick.py `clean`). A title with an override reads differently from what is stored
("gnp.exe" shown as "exe.png"), and a NUL or an escape character breaks whatever shows it later. `clean_text` is the
one rule for the chat path: the stored text and every preview or reply built from it are the cleaned form.

Removed: control characters (Cc; a newline is kept in free text, a tab becomes a space), bidi overrides, embeddings,
isolates and marks, every other format character (Cf: zero-width space, BOM, word joiner, tags), lone surrogates,
private-use and unassigned code points. Line and paragraph separators become a space. Kept: the zero-width joiner and
non-joiner where a script or an emoji sequence needs them (the character before is not a plain ASCII one), variation
selectors, and every visible character. Text with nothing to remove is returned unchanged (same object).
"""

from __future__ import annotations

import unicodedata
from typing import Any

from pydantic import BaseModel, ValidationError

__all__ = ["clean_text", "has_hidden", "clean_args", "HiddenOnly"]

BIDI = frozenset("\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069\u200e\u200f\u061c")
_JOINERS = "\u200c\u200d"
_SEPARATORS = "\u2028\u2029\x0b\x0c\x85"
_DROP_CATS = frozenset({"Cc", "Cf", "Cs", "Co", "Cn"})


def _hidden(ch: str) -> bool:
    if ch in BIDI or ch in _SEPARATORS:
        return True
    if ch == "\n":
        return False
    return unicodedata.category(ch) in _DROP_CATS


def has_hidden(text: str) -> bool:
    """True when `clean_text` would change the text (a tab, a newline and a joiner inside a script do not count)."""
    return clean_text(text) is not text


def clean_text(value: str, *, single_line: bool = False) -> str:
    """`value` without hidden characters (see the module text). One pass, no regex; unchanged text is returned as is."""
    if value.isascii() and value.isprintable():
        return value  # the common case: nothing to look at
    out: list[str] = []
    changed = False
    prev = ""
    for ch in value:
        if ch == "\n" or ch == "\r":
            if single_line or ch == "\r":
                changed = True
                if ch == "\r" and not single_line:
                    continue
                ch = " "
        elif ch == "\t" or ch in _SEPARATORS:
            changed = True
            ch = " "
        elif ch in _JOINERS:
            if not prev or prev.isascii() or prev.isspace():
                changed = True
                continue
        elif _hidden(ch):
            changed = True
            continue
        out.append(ch)
        prev = ch
    if not changed:
        return value
    # something was removed: runs of spaces it left behind are closed up, line by line
    return "\n".join(" ".join(line.split()) for line in "".join(out).split("\n")).strip()


class HiddenOnly(ValueError):
    """Cleaning left a required field empty (the text was only hidden characters)."""


def _clean_value(v: Any) -> Any:
    if isinstance(v, str):
        return clean_text(v)
    if isinstance(v, list):
        return [_clean_value(x) for x in v]
    if isinstance(v, dict):
        return {k: _clean_value(x) for k, x in v.items()}
    return v


def clean_args(args: BaseModel) -> BaseModel:
    """The same arguments with every text field cleaned, validated again (so a title that is now empty is refused).
    The object itself when nothing changed. Raises HiddenOnly when the cleaned arguments are no longer valid."""
    raw = args.model_dump()
    cleaned = _clean_value(raw)
    if cleaned == raw:
        return args
    try:
        return type(args).model_validate(cleaned)
    except ValidationError:
        raise HiddenOnly("the text has no visible characters") from None
