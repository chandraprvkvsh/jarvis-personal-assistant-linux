"""The daily digest: ONE spoken summary composed by plain code from plain data. No model, no network, no clock.

`build_digest(now, sources)` is a pure function. Sections whose data is missing are skipped silently; an empty day is one
calm sentence. The text is meant to be spoken to the OWNER (or shown on their screen) and is never sent to a model:
nothing in this module imports a model client (a test enforces it).

Consent: Balance rows and ritual prompts in the health or relationship categories appear only when the user turned on
`speak_private`; the counts-only `generic_text` (guests, speakers) never contains them. The same switch covers task,
reminder and block titles that read as health or relationship: without it they are "a private task" and so on.

Safety (`proactive/guard.py`): every raw text the digest is built from and the composed text pass the chat crisis
detector; a hit makes the WHOLE digest the fixed crisis card (`guard == "crisis"`). Otherwise the composed text passes the
output gate's display-form lint; a hit makes the digest its counts-only text (`guard == "lint"`). The caller that shows or
speaks it writes the ids-only audit row (`guard.record`).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import date, datetime, tzinfo
from typing import Any

from personal_assistant.announce import text
from personal_assistant.proactive import templates
from personal_assistant.proactive.wording import is_calm
from personal_assistant.security.content_category import classify

MAX_WORDS = 120
MAX_TASKS = 3
MAX_LISTED = 3
MAX_RITUALS = 2
TITLE_WORDS = 6
PRIVATE_CATEGORIES = frozenset({"health", "relationship"})
_TIME = re.compile(r"(\d{1,2}):(\d{2})")


@dataclass(frozen=True)
class BalanceItem:
    label: str
    done: int | None
    target: int | None
    category: str
    available: bool = True


@dataclass
class DigestSources:
    """Plain data for one digest. None means "not available": that section is skipped without comment."""

    tz: tzinfo
    tasks: Sequence[dict[str, Any]] | None = None  # {title, priority}
    reminders: Sequence[dict[str, Any]] | None = None  # {title, due_utc}
    blocks: Sequence[dict[str, Any]] | None = None  # calendar / time blocks {title, start_local}
    balance: Sequence[BalanceItem] | None = None
    pipeline: Sequence[str] | None = None  # sentences from agent.pipeline_text
    rituals: Sequence[Any] | None = None  # RitualPrompt-like: kind, text, priority, category, id
    finished_yesterday: int | None = None
    carry_over: str | None = (
        None  # yesterday's evening 'still open' line, the user's own words (<= 120 chars)
    )
    held_labels: dict[str, int] | None = None  # label -> count of items held for this digest
    speak_private: bool = False  # the user allowed health / relationship items to be spoken
    skipped: dict[str, str] = field(default_factory=dict)  # section -> one-word reason (not_bound, error)


@dataclass(frozen=True)
class Digest:
    day: str
    text: str
    generic_text: str
    sections: tuple[tuple[str, str], ...] = ()
    empty: bool = False
    has_private: bool = False
    has_names: bool = False
    word_count: int = field(default=0)
    skipped: tuple[
        tuple[str, str], ...
    ] = ()  # (section, reason word): shown in the source status, never spoken
    ritual_ids: tuple[str, ...] = ()  # prompts this digest carries: marked as shown only once it is delivered
    guard: str | None = None  # "crisis" (text is the crisis card) | "lint" (counts only) | None
    guard_family: str | None = None  # pattern / rule family id of the hit, for the audit row (never text)
    guard_script: str | None = None

    @property
    def speak_text(self) -> str:
        return self.text


def _join(items: Sequence[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _listed(items: list[str]) -> str:
    shown, extra = items[:MAX_LISTED], len(items) - MAX_LISTED
    if extra > 0:
        shown = [*shown, templates.MORE.format(n=extra)]
        return ", ".join(shown[:-1]) + ", " + shown[-1] if len(shown) > 1 else shown[0]
    return _join(shown)


def _clock(h: int, m: int) -> str:
    h12 = h % 12 or 12
    return f"{h12} {'am' if h < 12 else 'pm'}" if m == 0 else f"{h12}:{m:02d} {'am' if h < 12 else 'pm'}"


def _title(row: dict[str, Any]) -> str:
    return text.speakable(str(row.get("title") or ""), TITLE_WORDS)


def _num(v: Any, default: int = 99) -> int:
    return v if isinstance(v, int) and not isinstance(v, bool) else default


def _rows(v: Sequence[Any] | None) -> list[dict[str, Any]]:
    return [r for r in v if isinstance(r, dict)] if v else []


def _tasks(s: DigestSources) -> list[str]:
    rows = sorted(_rows(s.tasks), key=lambda r: _num(r.get("priority")))
    return [t for t in (_title(r) for r in rows) if t][:MAX_TASKS]


def _reminders(s: DigestSources, today: date) -> list[str]:
    out: list[tuple[float, str]] = []
    for r in _rows(s.reminders):
        due, title = r.get("due_utc"), _title(r)
        if not title or not isinstance(due, int | float):
            continue
        local = datetime.fromtimestamp(due, s.tz)
        if local.date() == today:
            out.append((due, templates.AT.format(title=title, time=_clock(local.hour, local.minute))))
    return [line for _, line in sorted(out)]


def _blocks(s: DigestSources) -> list[str]:
    out = []
    for r in _rows(s.blocks):
        title = _title(r)
        if not title:
            continue
        m = _TIME.search(str(r.get("start_local") or ""))
        out.append(templates.AT.format(title=title, time=_clock(int(m[1]) % 24, int(m[2]))) if m else title)
    return out


# A private (health / relationship) prompt is still delivered when speak_private is off, as a generic line that names
# no one: its own generic wording when it has one, else this per-category line.
_PRIVATE_GENERIC = {
    "relationship": "You have 1 reminder for people you care about today.",
    "health": "You have 1 wellbeing reminder today.",
}


def _generic_ritual(p: Any) -> str:
    from personal_assistant.rituals.service import is_generic_text

    raw = str(getattr(p, "text", "") or "")
    if is_generic_text(raw):
        return raw
    return _PRIVATE_GENERIC.get(str(getattr(p, "category", "") or ""), "You have 1 private reminder today.")


def _rituals(s: DigestSources) -> tuple[list[str], bool, tuple[str, ...]]:
    rows = []
    for p in s.rituals or []:
        private = str(getattr(p, "category", "") or "") in PRIVATE_CATEGORIES
        shown_private = private and s.speak_private
        src = str(getattr(p, "text", "") or "") if (shown_private or not private) else _generic_ritual(p)
        raw = text.speakable(src, 14)
        if raw and is_calm(raw):
            rows.append(
                (_num(getattr(p, "priority", None)), raw, shown_private, str(getattr(p, "id", "") or ""))
            )
    rows.sort(key=lambda r: r[0])
    rows = rows[:MAX_RITUALS]
    return [r[1] for r in rows], any(r[2] for r in rows), tuple(r[3] for r in rows if r[3])


def _balance(s: DigestSources) -> tuple[str, bool]:
    ok = [
        b for b in s.balance or []
        if b.available and b.done is not None and b.target is not None
        and (s.speak_private or b.category not in PRIVATE_CATEGORIES)
    ]  # fmt: skip
    if not ok:
        return "", False
    # one observation: prefer a non-private row, and one the week is still open on
    best = min(ok, key=lambda b: (b.category in PRIVATE_CATEGORIES, (b.done or 0) >= (b.target or 0)))
    label = best.label[:1].lower() + best.label[1:]
    return f"{label} {best.done} of {best.target}", best.category in PRIVATE_CATEGORIES


def _changes(s: DigestSources) -> str:
    parts = []
    if s.finished_yesterday:
        parts.append(templates.FINISHED.format(count=text.plural(s.finished_yesterday, "task")))
    held = [text.plural(n, label) for label, n in (s.held_labels or {}).items() if n > 0]
    if held:
        parts.append(templates.HELD.format(items=_listed(held)))
    return " ".join(parts)


def _raw_texts(s: DigestSources) -> list[str]:
    """Every owner-sourced string the digest may draw on, uncut (titles are shortened when spoken)."""
    out = [str(r.get("title") or "") for rows in (s.tasks, s.reminders, s.blocks) for r in _rows(rows)]
    out += [str(getattr(p, "text", "") or "") for p in s.rituals or []]
    out += [str(x) for x in s.pipeline or [] if x]
    out += [b.label for b in s.balance or []]
    out += list((s.held_labels or {}).keys())
    if s.carry_over:
        out.append(s.carry_over)
    return [t for t in out if t.strip()]


def _without_private_titles(s: DigestSources) -> DigestSources:
    def rows(v: Sequence[dict[str, Any]] | None, what: str) -> list[dict[str, Any]] | None:
        if v is None:
            return None
        return [
            {**r, "title": f"a private {what}"} if classify(str(r.get("title") or "")) else r
            for r in _rows(v)
        ]

    return replace(
        s, tasks=rows(s.tasks, "task"), reminders=rows(s.reminders, "reminder"), blocks=rows(s.blocks, "block"),
        carry_over=None if classify(s.carry_over or "") else s.carry_over,
    )  # fmt: skip


def build_digest(now: float, sources: DigestSources) -> Digest:
    """The digest for `now`, screened (module docstring "Safety")."""
    from personal_assistant.proactive import guard

    d = _compose(now, sources)
    hit = guard.crisis_hit([*_raw_texts(sources), d.text, d.generic_text])
    if hit is not None:
        card = guard.card_text()
        return Digest(
            d.day, card, card, (("crisis", card),), False, False, False, len(card.split()), d.skipped, (),
            "crisis", hit.family, hit.script,
        )  # fmt: skip
    if not d.empty:
        lint = guard.lint_hit(d.text)
        # after the screens above, which must see the real titles
        if lint is None and not sources.speak_private:
            d = _compose(now, _without_private_titles(sources))
            lint = guard.lint_hit(d.text)
        if lint is not None:  # counts only: no title, no note, nothing the lint read
            return replace(
                d, text=d.generic_text, sections=(("counts", d.generic_text),), has_private=False, has_names=False,
                word_count=len(d.generic_text.split()), ritual_ids=(), guard="lint", guard_family=lint.family,
            )  # fmt: skip
    return d


def _compose(now: float, sources: DigestSources) -> Digest:
    s = sources
    local = datetime.fromtimestamp(now, s.tz)
    morning = local.hour < 12
    sections: list[tuple[str, str]] = []
    private = False

    tasks = _tasks(s)
    if tasks:
        body = (
            templates.TASKS_ONE.format(items=tasks[0])
            if len(tasks) == 1
            else templates.TASKS_MANY.format(n=len(tasks), items=_join(tasks))
        )
        sections.append(("tasks", body))
    rem = _reminders(s, local.date())
    if rem:
        sections.append(("reminders", templates.REMINDERS.format(items=_listed(rem))))
    blk = _blocks(s)
    if blk:
        sections.append(("calendar", templates.CALENDAR.format(items=_listed(blk))))
    rit, rit_private, rit_ids = _rituals(s)
    if rit:
        sections.append(("rituals", templates.RITUALS.format(items=_join(rit))))
        private = private or rit_private
    carry = text.speakable(s.carry_over or "", 24)
    if carry and is_calm(carry):
        sections.append(("carry_over", templates.CARRY_OVER.format(text=carry)))
    bal, bal_private = _balance(s)
    if bal:
        sections.append(("balance", templates.BALANCE.format(items=bal)))
        private = private or bal_private
    pipe = next((ln for ln in (s.pipeline or []) if ln and is_calm(ln)), "")
    if pipe:
        sections.append(("pipeline", templates.PIPELINE.format(item=text.speakable(pipe, 24))))
    chg = _changes(s)
    if chg:
        sections.append(("changes", chg))

    day = local.date().isoformat()
    if not sections:
        line = templates.EMPTY_MORNING if morning else templates.EMPTY_OTHER
        return Digest(
            day, line, line, (), True, False, False, len(line.split()), tuple(sorted(s.skipped.items()))
        )

    greeting = templates.GREETING_MORNING if morning else templates.GREETING_OTHER
    kept: list[tuple[str, str]] = []
    words = len(greeting.split())
    for (
        name,
        body,
    ) in (
        sections
    ):  # in priority order; a section that would push past the cap is skipped, a shorter later one may fit
        n = len(body.split())
        if words + n <= MAX_WORDS:
            kept.append((name, body))
            words += n
    final = " ".join([greeting, *(b for _, b in kept)])
    counts = []
    if tasks:
        counts.append(text.plural(len(tasks), "task"))
    if rem:
        counts.append(text.plural(len(rem), "reminder"))
    if blk:
        counts.append(text.plural(len(blk), "calendar block"))
    if rit:
        counts.append(text.plural(len(rit), "ritual"))
    generic = " ".join([greeting, templates.GENERIC_HAVE.format(items=_join(counts))]) if counts else greeting
    names = bool(tasks or rem or blk or rit or any(n == "carry_over" for n, _ in kept))
    return Digest(
        day, final, generic, tuple(kept), False,
        private and any(n in ("balance", "rituals") for n, _ in kept), names, len(final.split()),
        tuple(sorted(s.skipped.items())), rit_ids if any(n == "rituals" for n, _ in kept) else (),
    )  # fmt: skip
