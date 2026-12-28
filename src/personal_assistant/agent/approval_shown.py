"""Does an approval preview show everything it approves? (injection audit F1)

A spoken yes, a typed yes and a notification button approve what the preview says, so an argument the preview leaves out
is approved unseen. `fully_shown` compares the stored ARGUMENTS with the preview text, not the text with itself. Any
doubt (a cut text, an id with no name, an unknown value) answers False: the action then needs a click on its card.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

from personal_assistant.tools.base import CUT, PREVIEW_CHARS

# The user's own words, taken down by the loop and read back item by item in the same reply (policy accepts no other
# origin for these). Their stored arguments are batch and entry ids, so the short preview cannot carry them.
OWN_READBACK = frozenset({"daybook.log", "daybook.undo"})
# A filing default that changes nothing the user would decide on. Any other value of the field must be shown.
_QUIET = {
    ("business_hub.add_task", "kind"): "follow_up",
    ("rituals.evening_answer", "category"): "general",
    ("rituals.log_decision", "category"): "general",
}
_ID_FIELD = re.compile(r"(?:^|_)ids?$")


def _flat(text: str) -> str:
    return " ".join(text.casefold().split())


def _wordings(tool: str, name: str, value: Any, args: dict[str, Any]) -> list[list[str]]:
    """The ways the preview may say this value; each is a list of parts that must ALL be there."""
    raw = str(value)
    out = [[raw], [repr(raw)[1:-1]]]
    if re.fullmatch(r"^[a-z]+(?:_[a-z]+)+", raw):
        out.append([raw.replace("_", " ")])
    if tool == "momentum.add_task" and name == "priority":
        from personal_assistant.tools.definitions import PRIORITY_WORDS

        return [[PRIORITY_WORDS.get(value, raw)]]
    if tool == "momentum.add_reminder" and args.get("repeat"):
        from personal_assistant.tools import repeating

        if name == "repeat":
            return [[repeating.words(raw)]] if repeating.valid(raw) else []
        if name == "when":
            day, _, clock = raw.partition("T")
            return [[day, clock]]
    if tool == "balance.log" and name == "minutes" and isinstance(value, int):
        from personal_assistant.tools.balance import _span

        return [[_span(value)]]
    if tool == "rituals.evening_answer" and name == "question":
        from personal_assistant.tools.rituals import EVENING_LABELS

        return [[EVENING_LABELS.get(raw, raw)]]
    return out


def _leaves(name: str, value: Any) -> Iterator[tuple[str, Any]]:
    if isinstance(value, dict):
        for k, v in value.items():
            yield name, str(k)
            yield from _leaves(name, v)
    elif isinstance(value, list | tuple):
        for v in value:
            yield from _leaves(name, v)
    elif value is not None and value != "":
        yield name, value


def _take(text: str, parts: list[str]) -> str | None:
    """`text` with each part removed once, or None when one is missing. Used up text cannot vouch for a second value
    (a due date inside the title does not show the due_date argument)."""
    for part in parts:
        p = _flat(part)
        if not p:
            return None
        head = r"(?<!\w)" if p[0].isalnum() else ""
        tail = r"(?!\w)" if p[-1].isalnum() else ""
        m = re.search(head + re.escape(p) + tail, text)
        if m is None:
            return None
        text = f"{text[: m.start()]}\0{text[m.end() :]}"
    return text


def _names_ids(tool: Any, args: dict[str, Any], preview: str) -> bool:
    """True when the preview is the resolved one (a title in place of the id). The plain one, which only repeats the
    number, is what `resolved_preview` falls back to when the lookup failed."""
    try:
        plain = tool.preview(tool.spec.args_model.model_validate(args))
    except Exception:
        return False
    # a private memory's card names only its category: that is not what would be forgotten
    return not preview.startswith((plain, "Forget a private memory"))


def fully_shown(tool: Any, args: Any, preview: str) -> bool:
    """True only when every non-empty argument of the action can be read in `preview`."""
    if not isinstance(args, dict) or tool is None or not preview:
        return False
    if len(preview) >= PREVIEW_CHARS and CUT in preview:
        return False  # a cut text, or a cut name in place of an id
    name = tool.spec.name
    text = _flat(preview)
    todo: list[tuple[str, Any]] = []
    for field, value in args.items():
        if _QUIET.get((name, field)) == value:
            continue
        if _ID_FIELD.search(field) and value not in (None, "", [], {}):
            if not _names_ids(tool, args, preview):
                return False
            continue
        todo += _leaves(field, value)
    for field, value in sorted(todo, key=lambda x: -len(str(x[1]))):  # longest first: see `_take`
        try:
            ways = _wordings(name, field, value, args)
        except Exception:
            return False
        left = next((t for w in ways if (t := _take(text, w)) is not None), None)
        if left is None:
            return False
        text = left
    return True
