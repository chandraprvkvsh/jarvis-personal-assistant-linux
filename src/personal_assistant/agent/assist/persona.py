"""Voice of the text: warm, brief, spoken style. No emoji, no corporate filler, no claims of abilities it lacks.

`capabilities` is GENERATED from the live tool registry, so "what can you do?" cannot drift from what is installed: a
phrase is only said when its tool is registered, and a tool without a phrase is described from its own spec.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from datetime import datetime
from typing import Any

# app label per tool prefix
APPS: dict[str, str] = {
    "momentum": "Planner (Momentum)",
    "business_hub": "Business Hub",
    "focus_shield": "Focus Shield",
    "vitalis": "Vitalis",
    "wellbeing": "Project Wellbeing",
    "balance": "Balance",
    "notes": "notes",
    "memory": "memory",
    "rituals": "rituals",
    "console": "the Jarvis Console",
}
# tool -> what the user hears. Only tools present in the registry are ever said.
PHRASES: dict[str, str] = {
    "momentum.tasks": "your tasks",
    "momentum.add_task": "new tasks",
    "momentum.set_task_date": "moving tasks",
    "momentum.add_reminder": "timed reminders",
    "momentum.mark_done": "marking tasks done",
    "momentum.drop_tasks": "deleting tasks",
    "momentum.goals": "goals",
    "business_hub.summary": "your pipeline",
    "business_hub.add_task": "follow-ups",
    "business_hub.log_interaction": "call notes",
    "focus_shield.status": "focus limits",
    "focus_shield.log_distraction": "distractions",
    "focus_shield.log_life": "gym and partner time",
    "vitalis.quick_log": "food, sleep and mood logs",
    "wellbeing.ask": "questions for it",
    "balance.week": "your week against your targets",
    "balance.log": "deep work",
    "notes.search": "search",
    "memory.remember": "things you ask me to remember",
    "console.start": "starting and stopping apps",
}
# things a good assistant is asked for that no tool here does; said only while no registered tool does them
CANNOT: tuple[tuple[str, str], ...] = (
    ("send", "send emails or messages"),
    ("drop", "delete tasks"),
    ("pay", "move money"),
)
_EMOJI = re.compile("[\U0001f300-\U0001faff\u2600-\u27bf\ufe0f\u200d]+")
_FILLER = re.compile(
    r"(?i)\b(?:great question|certainly|absolutely|i hope this helps|as an ai(?: language model)?|"
    r"i'?d be happy to help|feel free to (?:ask|reach out)|let me know if (?:you need|there'?s) anything else)\b[!.,]?\s*"
)
_SPACES = re.compile(r"[ \t]{2,}")


def tidy(text: str, max_words: int = 0) -> str:
    """Strip emoji and filler; cut at a sentence end within `max_words` (0 = no cut)."""
    t = _FILLER.sub("", _EMOJI.sub("", text))
    t = _SPACES.sub(" ", t).strip()
    if max_words and len(t.split()) > max_words:
        words = t.split()[:max_words]
        cut = " ".join(words)
        end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
        t = cut[: end + 1] if end > len(cut) // 2 else cut.rstrip(",;:") + "."
    return t


def words(text: str) -> int:
    return len(text.split())


def greeting(first_name: str | None, now: datetime) -> str:
    part = "Morning" if now.hour < 12 else ("Afternoon" if now.hour < 17 else "Evening")
    return f"{part}, {first_name}." if first_name else f"{part}."


def _join(items: list[str], last: str = "and") -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + f" {last} " + items[-1]


def commands(registry: Any, *, planner: bool, web: bool) -> list[tuple[str, str]]:
    """(what to say, what it does) for the main commands this install has. Fixed words, nothing of the user's."""
    have = set(registry.names())
    rows = [
        (planner, "brief me", "one plan of your day"),
        ("memory.remember" in have, "remember that ...", "saves a fact about you"),
        ("memory.import_about_me" in have, "load my about-me file", "saves the answers in that file"),
        (web, "research ...", "reads web pages and sums up what they say"),
        ("momentum.add_reminder" in have, "remind me to ... at 5 pm", "sets a reminder"),
        (True, "undo that", "takes back my last change in this chat, if it can be undone, for ten minutes"),
        (
            True,
            "guests are here",
            "by voice: private answers stay on the screen and your saved facts are locked; turn it off in Settings",
        ),
    ]
    return [(say, does) for on, say, does in rows if on]


def command_help(registry: Any, *, planner: bool, web: bool) -> tuple[str, str]:
    """(shown, spoken) for "what can you do" and "help"."""
    rows = commands(registry, planner=planner, web=web)
    shown = "You can say:\n" + "\n".join(f'- "{say}": {does}' for say, does in rows)
    said = _join([say.split(" ...")[0] for say, _ in rows], "or")
    return f"{shown}\n\n{capabilities(registry)}", f"You can say: {said}. The full list is on your screen."


def capability_groups(registry: Any) -> OrderedDict[str, list[str]]:
    have = set(registry.names())
    groups: OrderedDict[str, list[str]] = OrderedDict()
    for prefix, app in APPS.items():
        for n, phrase in PHRASES.items():
            if n.split(".", 1)[0] == prefix and n in have:
                groups.setdefault(app, []).append(phrase)
    return groups


def capabilities(registry: Any, *, short: bool = False) -> str:
    groups = capability_groups(registry)
    parts = [f"{app}: {_join(ph)}" for app, ph in groups.items()]
    names = " ".join(sorted(registry.names()))
    cannot = [say for verb, say in CANNOT if not re.search(rf"\.{verb}", names)]
    head = "I can plan your day or week, pick your next task, and make several changes at once after one yes."
    if short:
        return head + " Ask me for the full list any time."
    body = " ".join([head, "With your apps, " + "; ".join(parts) + "." if parts else ""]).strip()
    tail = " Most changes to your data wait for your yes or your approval on the screen."
    if cannot:
        tail += f" I can't {_join(cannot, 'or')}."
    return body + tail
