"""The user's small "about you" profile: name, time zone, wake time, work hours, units.

Edited on the Settings page or by voice/text in the user's own words ("call me Asha", "my work day starts at 9",
"I wake up at 6:30", "use metric units"). Such a sentence becomes ONE `profile.set_about` call through the normal
dispatch: LOW (local, undoable), so an untainted turn saves it at once and a tainted one (speech right after the
assistant spoke) waits for an approval. The tool is never offered to a model.

It is filed under the `general` consent category: a model sees the one-line summary only when `general` is allowed,
and every inclusion is audited (ids and the category only).
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import BaseModel, Field

from personal_assistant.contracts.settings import AboutYou
from personal_assistant.contracts.tools import DataClass, RiskTier, ToolResult, ToolSpec, UndoKind, UndoToken

CATEGORY = "general"
FIELDS = ("name", "timezone", "wake_time", "work_start", "work_end", "units")
_LABEL = {
    "name": "name",
    "timezone": "time zone",
    "wake_time": "wake time",
    "work_start": "work day start",
    "work_end": "work day end",
    "units": "units",
}

_NAME = re.compile(
    r"^(?:please )?(?:call me|my name is|my name's|you can call me|mera naam)\s+([A-Za-z][A-Za-z .'-]{0,38}?)(?:\s+hai)?$",
    re.I,
)
_TIME = r"(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?"
_WORK_START = re.compile(
    r"^(?:my )?(?:work ?day|workday|work)\s+(?:starts|begins|start|begin)\s+(?:at\s+)?" + _TIME + r"$|"
    r"^i (?:start|begin) (?:work|my work ?day|working) at\s+" + _TIME + r"$",
    re.I,
)
_WORK_END = re.compile(
    r"^(?:my )?(?:work ?day|workday|work)\s+(?:ends|finishes|stops|end|finish)\s+(?:at\s+)?" + _TIME + r"$|"
    r"^i (?:stop|finish|end) (?:work|working|my work ?day) at\s+" + _TIME + r"$",
    re.I,
)
_WAKE = re.compile(
    r"^i (?:usually |normally )?(?:wake up|wake|get up)(?: usually)? at\s+" + _TIME + r"$", re.I
)
_UNITS = re.compile(r"^(?:use|switch to|i (?:use|prefer)) (metric|imperial)(?: units)?$", re.I)
_TZ = re.compile(r"^(?:my )?time ?zone is\s+([A-Za-z_]{2,20}(?:/[A-Za-z_+-]{2,30}){0,2})$", re.I)
# "what do you know about me" stays with memory (it lists saved notes); these ask for the profile itself
_ASK = re.compile(
    r"^(?:what(?:'s| is) my (?:profile|name|about you|work day|working hours)|what are my (?:work(?:ing)? hours|"
    r"profile settings)|what do you call me|who am i)$",
    re.I,
)


class SetAbout(BaseModel):
    field: str = Field(pattern=r"^(?:name|timezone|wake_time|work_start|work_end|units)$")
    value: str = Field(max_length=64)


@dataclass(frozen=True)
class Command:
    field: str
    value: str


def _hhmm(h: str, m: str | None, ampm: str | None, *, default_pm: bool = False) -> str | None:
    hour, minute = int(h), int(m or 0)
    a = (ampm or "").replace(".", "").lower()
    if a == "pm" and hour < 12:
        hour += 12
    elif a == "am" and hour == 12:
        hour = 0
    elif not a and default_pm and 1 <= hour <= 7:
        hour += 12  # "my work day ends at 6": evening
    if not (0 <= hour <= 23 and 0 <= minute <= 59):
        return None
    return f"{hour:02d}:{minute:02d}"


def _first(m: re.Match[str]) -> tuple[str, str | None, str | None]:
    g = m.groups()
    for i in range(0, len(g), 3):
        if g[i] is not None:
            return g[i], g[i + 1], g[i + 2]
    return "0", None, None


def parse(text: str) -> Command | None:
    """One profile change in the user's words, or None."""
    t = " ".join((text or "").strip().rstrip(".!").split())
    if not t or len(t) > 120:
        return None
    m = _NAME.match(t)
    if m:
        name = m.group(1).strip().rstrip(".")
        if name.lower() in {"later", "back", "him", "her", "them", "now", "tomorrow"}:
            return None  # "call me back", "call me later": a reminder, not a name
        return Command("name", name[:40])
    for rx, field, pm in (
        (_WORK_START, "work_start", False),
        (_WORK_END, "work_end", True),
        (_WAKE, "wake_time", False),
    ):
        m = rx.match(t)
        if m:
            v = _hhmm(*_first(m), default_pm=pm)
            return Command(field, v) if v else None
    m = _UNITS.match(t)
    if m:
        return Command("units", m.group(1).lower())
    m = _TZ.match(t)
    if m:
        z = m.group(1)
        try:
            ZoneInfo(z)
        except (ZoneInfoNotFoundError, ValueError):
            return None
        return Command("timezone", z)
    return None


def asks_profile(text: str) -> bool:
    return bool(_ASK.match(" ".join((text or "").strip().rstrip("?.!").split())))


def get(settings: Any) -> AboutYou:
    try:
        about = settings.get_sync().about
        return about if isinstance(about, AboutYou) else AboutYou()
    except Exception:
        return AboutYou()


def summary(a: AboutYou) -> str:
    """Plain words for the user (and, consent allowing, the model): only what is set."""
    bits = []
    if a.name:
        bits.append(f"name {a.name}")
    if a.timezone:
        bits.append(f"time zone {a.timezone}")
    if a.wake_time:
        bits.append(f"usually wakes at {a.wake_time}")
    if a.work_start or a.work_end:
        bits.append("work day " + (a.work_start or "?") + " to " + (a.work_end or "?"))
    if a.units:
        bits.append(f"{a.units} units")
    return "; ".join(bits)


def model_line(settings: Any, consent: Any) -> str:
    """'About the user: ...' for a prompt, or '' (nothing set, or `general` not allowed). Audited either way."""
    from personal_assistant.security import model_audit

    text = summary(get(settings))
    if not text:
        return ""
    allowed = (
        bool(consent.get(CATEGORY, False)) if isinstance(consent, dict) else bool(consent.allowed(CATEGORY))
    )
    model_audit.record(
        "profile", "about_you", CATEGORY, included=allowed, reason="" if allowed else "consent"
    )
    return f"About the owner (their own settings): {text}." if allowed else ""


def confirm_text(c: Command) -> str:
    if c.field == "name":
        return f"Okay, I'll call you {c.value}."
    return f"Saved: your {_LABEL[c.field]} is {c.value}."


# ------------------------------------------------------------------------------------------------ the tool
async def _apply(ctx: Any, field: str, value: str) -> str | None:
    store = ctx.env.settings
    if store is None:
        return None
    s = store.get_sync()
    prev = str(getattr(s.about, field, ""))
    s.about = AboutYou.model_validate({**s.about.model_dump(), field: value})
    await store.put(s)
    if field == "timezone":
        from personal_assistant.config import set_profile_tz

        set_profile_tz(value)  # the clock follows at once (undo restores the previous zone the same way)
    return prev


def build_about_tools(reg: Any) -> None:
    from personal_assistant.tools.base import FnTool

    async def run(a: SetAbout, ctx: Any) -> ToolResult:
        try:
            prev = await _apply(ctx, a.field, a.value)
        except ValueError:
            return ToolResult(ok=False, summary="That value does not fit the profile.")
        if prev is None:
            return ToolResult(ok=False, summary="Settings are not available.")
        return ToolResult(
            ok=True,
            summary=confirm_text(Command(a.field, a.value)),
            undo=UndoToken(
                tool="profile.set_about",
                payload={"field": a.field, "previous": prev},
                expires_utc=int(time.time()) + 86400,
            ),
        )

    async def undo(token: UndoToken, ctx: Any) -> ToolResult:
        field = str(token.payload.get("field", ""))
        if field not in FIELDS:
            return ToolResult(ok=False, summary="Cannot restore that.")
        if (
            "previous" not in token.payload
        ):  # "" is a real old value (the field was empty); a missing one is not
            return ToolResult(ok=False, summary="The old value was not recorded, so nothing was changed.")
        try:
            done = await _apply(ctx, field, str(token.payload["previous"]))
        except ValueError:
            return ToolResult(ok=False, summary="Cannot restore that.")
        return ToolResult(
            ok=done is not None,
            summary="Profile restored." if done is not None else "Settings are not available.",
        )

    reg.register(
        FnTool(
            ToolSpec(
                name="profile.set_about",
                description="Set one field of the owner's About-you profile (name, timezone, wake_time, work_start, work_end, units). Local, undoable.",
                args_model=SetAbout,
                tier=RiskTier.LOW,
                data_class=DataClass.GENERAL,
                source="profile",  # its own source: only settings.set_voice may use "settings" (approval guard)
                undo=UndoKind.LOCAL,
                model_callable=False,
            ),
            run,
            lambda a: f"Set your {_LABEL.get(a.field, a.field)} to {a.value}",
            undo,
        )
    )
