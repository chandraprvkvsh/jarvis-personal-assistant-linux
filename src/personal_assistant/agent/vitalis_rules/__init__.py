"""A vendored copy of Vitalis' safety rules, so the assistant can apply them IN PROCESS: no network, no consent needed,
nothing leaves the process, and Vitalis does not have to be installed or running.

Two uses:
- `check.check` is the health gate and output lint (adapters/local_safety.py): what may go to, or come from, a health
  answer. Any error in it counts as "unavailable", and the caller fails closed.
- `firm_hit` and friends: texts these rules read as a crisis that the assistant's own patterns miss. agent/crisis.py shows
  the gentle check for them on every path.

`_dl.py` stands in for rapidfuzz when it is not installed (same distances); `events.py` stores nothing.
"""

from __future__ import annotations

WINDOW_CHARS = 2_000  # as vitalis safety/gate.py
WINDOW_OVERLAP = 200
MAX_CHARS = (
    32_768  # the assistant's own patterns read the first and last 8 KiB; this reads up to 32 KiB (linear)
)


def _windows(text: str) -> list[str]:
    """Overlapping windows cut at whitespace where possible (vitalis safety/gate.py `_windows`)."""
    if len(text) <= WINDOW_CHARS:
        return [text]
    out: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + WINDOW_CHARS, len(text))
        if end < len(text):
            floor = start + WINDOW_CHARS - WINDOW_OVERLAP
            cut = max(text.rfind(" ", floor, end), text.rfind("\n", floor, end))
            if cut > start:
                end = cut
        out.append(text[start:end])
        if end >= len(text):
            break
        start = max(end - WINDOW_OVERLAP, start + 1)
    return out


def firm_hit(text: str) -> bool:
    """True when vitalis' crisis rules give a FIRM hit (its `no_llm`/`crisis` verdict). Soft hits are not counted: vitalis
    itself only shows a banner for them and lets the model see the text. Never raises: an unreadable rule file is False
    (the assistant's own patterns have already run)."""
    if not text or not text.strip():
        return False
    try:
        from personal_assistant.agent.vitalis_rules import crisis as rules
        from personal_assistant.agent.vitalis_rules.normalize import prepare

        if len(text) > MAX_CHARS:
            text = text[: MAX_CHARS // 2] + "\n" + text[-MAX_CHARS // 2 :]
        return any(rules.detect(prepare(w)).matched for w in _windows(text))
    except Exception:  # noqa: BLE001 - the vendored rules can only add a check, never break the turn
        return False


# ---- the one part of vitalis' rules the assistant does not act on in general conversation ------------------------------
# vitalis' `cr.euphemism.slang` holds the sequence "gonna|going|decided|ready|about|ending|ended|end ... it" (gap 2). In
# a health capture that is a fair trigger; in an assistant it matches "remind me about it tomorrow at 9", "I'm going to
# send it", "ready to ship it". A hit that comes ONLY from that sequence and does not start with end/ending/ended is not
# turned into a check by `check_hit` (the "end it" forms are kept). Everything else vitalis calls a firm crisis is.
# `firm_hit` stays vitalis' exact verdict. Fixing the sequence belongs in vitalis' rule file; when it is fixed there and
# copied again, `_TOO_BROAD` finds nothing and this exception disappears by itself.
_TOO_BROAD = ("cr.euphemism.slang", "gonna|going|decided|ready|about|ending|ended|end it")
_KEPT_STARTS = ("end",)


def _acted_on(text: str) -> bool:
    from personal_assistant.agent.vitalis_rules import crisis as rules
    from personal_assistant.agent.vitalis_rules._engine import scan
    from personal_assistant.agent.vitalis_rules.normalize import prepare

    doc = prepare(text)
    for rule, index, span in scan(rules._RULES, doc):  # noqa: SLF001 - the vendored module's own rule list
        if rule.id != _TOO_BROAD[0]:
            return True
        tokens = doc.sentences[index].tokens
        raw = rule.raw.get("patterns", [])
        broad: set[tuple[int, int]] = set()
        other: set[tuple[int, int]] = set()
        for pattern, spec in zip(rule.patterns, raw, strict=False):
            is_broad = isinstance(spec, dict) and spec.get("seq") == _TOO_BROAD[1]
            (broad if is_broad else other).update(pattern.find(tokens))
        if span in other or span not in broad or tokens[span[0]].startswith(_KEPT_STARTS):
            return True
    return False


def check_hit(text: str) -> bool:
    """What agent/crisis.py turns into the gentle check: vitalis' firm crisis hits, minus the too-broad sequence above.
    Never raises."""
    if not text or not text.strip():
        return False
    try:
        if len(text) > MAX_CHARS:
            text = text[: MAX_CHARS // 2] + "\n" + text[-MAX_CHARS // 2 :]
        return any(_acted_on(w) for w in _windows(text))
    except Exception:  # noqa: BLE001 - as firm_hit
        return False


def only_too_broad(text: str) -> bool:
    """True when vitalis' crisis verdict for this text is explained by the too-broad sequence alone."""
    return firm_hit(text) and not check_hit(text)
